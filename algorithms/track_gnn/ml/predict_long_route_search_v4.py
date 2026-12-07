from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from long_route_graph_v4 import (
    FAILURES,
    GraphSample,
    LongRouteGNN,
    _sequence_metadata,
    collate,
    normalized,
    raw_edge,
    raw_global,
    raw_node,
    read_json,
    sha256_file,
)


VERSION = "6.3.5-D-frozen-gnn-v4-search-inference-v1"
RANKING_VERSION = "validation-v4-frozen-complete-ranking-v1"
MODEL_SHA256 = "87926d4044b30572c6fd2a51c14517a4b8ff8b994c3d5040deab470a21d03447"
SCHEMA_SHA256 = "1df07d316302c79a45ae72de2c6e0dd4fa8138fc28ca9142094c3240d6320c38"
NORMALIZATION_SHA256 = "cb2bfd6055f6b171dd83f5b4559f8cf6835f49b48ef5facea6d347c9e48fc932"
VOCABULARIES_SHA256 = "433293cbc474ec4676a1a0309573abc8602c652020cf50bc6e515b6138e1a1c3"
ALLOWED_MODELS = {"2.glb", "5.glb", "6.glb", "MK.glb"}


def finite_tree(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    return False


class FrozenV4Predictor:
    def __init__(self) -> None:
        graph_dir = Path("ml/data/phase6-free-duration-long-route-graph/v4")
        training_dir = Path("ml/data/phase6-free-duration-long-route-gnn-training/v4")
        paths = {
            graph_dir / "feature-schema-v4.json": SCHEMA_SHA256,
            graph_dir / "normalization-v4.json": NORMALIZATION_SHA256,
            graph_dir / "vocabularies-v4.json": VOCABULARIES_SHA256,
            training_dir / "frozen-development-gnn-v4.pt": MODEL_SHA256,
        }
        for path, expected in paths.items():
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"冻结输入哈希不一致: {path}, expected={expected}, actual={actual}")
        schema = read_json(graph_dir / "feature-schema-v4.json")
        self.normalization = read_json(graph_dir / "normalization-v4.json")
        self.vocabularies = read_json(graph_dir / "vocabularies-v4.json")["vocabularies"]
        checkpoint = torch.load(training_dir / "frozen-development-gnn-v4.pt", map_location="cpu", weights_only=False)
        config = checkpoint["configuration"]
        self.model = LongRouteGNN(
            schema["node"]["dimension"], schema["edge"]["dimension"], schema["global"]["dimension"],
            len(FAILURES), config["hidden"], config["layers"], config["use_graph"], config["use_edge"], config["dropout"],
        )
        self.model.load_state_dict(checkpoint["stateDict"], strict=True)
        self.model.eval()
        self.before = {key: value.detach().clone() for key, value in self.model.state_dict().items()}

    def sample(self, candidate: dict[str, Any]) -> GraphSample:
        sequence = candidate.get("functionalSequence")
        connections = candidate.get("connections")
        candidate_id = str(candidate.get("candidateId") or "")
        if not candidate_id or not isinstance(sequence, list) or not 1 <= len(sequence) <= 12:
            raise ValueError(f"搜索状态ID或节点数非法: {candidate_id or '<missing>'}")
        if not isinstance(connections, list) or len(connections) != len(sequence) - 1:
            raise ValueError(f"搜索状态连接数非法: {candidate_id}")
        for block in sequence:
            if block.get("modelName") not in ALLOWED_MODELS:
                raise ValueError(f"搜索状态含未授权型号: {block.get('modelName')}")
            if block.get("modeId") not in self.vocabularies["modeId"]:
                raise ValueError(f"搜索状态含训练词表外modeId: {block.get('modeId')}")
        if any(edge.get("geometry", {}).get("hardConstraintPassed") is not True for edge in connections):
            raise ValueError(f"搜索状态在GNN评分前未通过真实端口硬约束: {candidate_id}")
        meta = _sequence_metadata(sequence)
        node_rows = [raw_node(block, i, sequence, candidate["inventory"], self.vocabularies["modeId"], meta) for i, block in enumerate(sequence)]
        edge_rows = [raw_edge(edge, sequence[i], sequence[i + 1]) for i, edge in enumerate(connections)]
        record = {
            "candidateId": candidate_id,
            "sampleId": candidate_id,
            "sampleType": "complete" if sequence[-1]["modelName"] == "MK.glb" else "prefix",
            "nodeFeatures": [normalized(row, self.normalization["node"]) for row in node_rows],
            "edgeFeatures": [normalized(row, self.normalization["edge"]) for row in edge_rows],
            "globalFeatures": normalized(raw_global(candidate, sequence, meta), self.normalization["global"]),
            "edgeIndex": [[i, i + 1] for i in range(len(connections))],
        }
        edge_index = torch.tensor(record["edgeIndex"], dtype=torch.long).t().contiguous() if record["edgeIndex"] else torch.empty((2, 0), dtype=torch.long)
        edge_features = torch.tensor(record["edgeFeatures"], dtype=torch.float32) if record["edgeFeatures"] else torch.empty((0, len(self.normalization["edge"]["mean"])), dtype=torch.float32)
        return GraphSample(record, torch.tensor(record["nodeFeatures"], dtype=torch.float32), edge_features, edge_index, torch.tensor(record["globalFeatures"], dtype=torch.float32))

    def infer(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 256:
            raise ValueError("每次必须提交1至256个搜索状态")
        if len({str(row.get("candidateId")) for row in candidates}) != len(candidates):
            raise ValueError("搜索状态candidateId重复")
        samples = [self.sample(row) for row in candidates]
        batch = collate(samples)
        with torch.inference_mode():
            output = self.model(batch)
        mean = torch.tensor(self.normalization["fullLabels"]["mean"][:3])
        std = torch.tensor(self.normalization["fullLabels"]["std"][:3])
        full = output["regression"] * std + mean
        capture = torch.sigmoid(output["captureLogit"])
        failure = torch.softmax(output["failureLogits"], dim=1)
        rows = []
        for index, candidate in enumerate(candidates):
            predicted_time, predicted_length, predicted_score = (float(value) for value in full[index])
            probability = float(capture[index])
            failure_index = int(torch.argmax(failure[index]))
            # Frozen before test-v4 design formula: no coefficient is adapted from test-v4 or this Rapier run.
            ranking_score = .55 * probability + .30 * math.tanh(max(0.0, predicted_time) / 30.0) + .15 * math.tanh(predicted_score / 15.0)
            rows.append({
                "candidateId": candidate["candidateId"], "complete": candidate["functionalSequence"][-1]["modelName"] == "MK.glb",
                "captureProbability": probability, "predictedEffectiveMotionTime": max(0.0, predicted_time),
                "predictedTrajectoryLength": max(0.0, predicted_length), "predictedScore": predicted_score,
                "predictedFailureType": FAILURES[failure_index], "predictedFailureProbability": float(failure[index][failure_index]),
                "rankingScore": ranking_score,
            })
        if any(not torch.equal(value, self.before[key]) for key, value in self.model.state_dict().items()):
            raise RuntimeError("冻结GNN v4在推理期间发生变化")
        if not finite_tree(rows):
            raise RuntimeError("冻结GNN v4输出存在NaN或Infinity")
        return {
            "version": VERSION, "rankingVersion": RANKING_VERSION,
            "model": {"configurationId": "C3-edge-gnn-v4", "seed": 20260923, "epoch": 32, "sha256": MODEL_SHA256},
            "inputHashes": {"schema": SCHEMA_SHA256, "normalization": NORMALIZATION_SHA256, "vocabularies": VOCABULARIES_SHA256},
            "predictions": rows, "testV4UsedForTuning": False, "formalTrainingEligible": False,
        }


def main() -> None:
    predictor = FrozenV4Predictor()
    if "--server" in sys.argv:
        for line in sys.stdin:
            try:
                payload = json.loads(line)
                result = predictor.infer(payload.get("candidates"))
                print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)
            except Exception as error:
                print(json.dumps({"__error__": f"{type(error).__name__}: {error}"}, ensure_ascii=True), flush=True)
        return
    payload = json.load(sys.stdin)
    json.dump(predictor.infer(payload.get("candidates")), sys.stdout, ensure_ascii=True, allow_nan=False)


if __name__ == "__main__":
    main()
