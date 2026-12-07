from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from long_route_graph_v3 import (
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


VERSION = "6.3.4-frozen-gnn-v3-search-inference-v1"
MODEL_SHA256 = "61687a55833b07fc4f1ba03d9fde1ff47c5e0a073b5788967dda69a8a7753ec2"
SCHEMA_SHA256 = "725b2498ef90e2133ee4a5ef055ece1db1c540476de6e37e217f003319ba9969"
NORMALIZATION_SHA256 = "22e1f81671c61123edc6c36e427797b69edadf3fd7c030b3dea6b3fa6840ad76"
VOCABULARIES_SHA256 = "44512d0c8953059bebcc6688d58358119def397c341a8be30fa3bebb75aa8f7a"
ALLOWED_MODELS = {"2.glb", "5.glb", "6.glb", "MK.glb"}
RANKING_VERSION = "validation-frozen-prefix-ranking-v1"


def finite_tree(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)): return True
    if isinstance(value, (int, float)): return math.isfinite(float(value))
    if isinstance(value, list): return all(finite_tree(item) for item in value)
    if isinstance(value, dict): return all(finite_tree(item) for item in value.values())
    return False


def sigmoid(value: float) -> float:
    value = max(-60.0, min(60.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


class FrozenPredictor:
    def __init__(self) -> None:
        graph_dir = Path("ml/data/phase6-free-duration-long-route-graph/v3")
        training_dir = Path("ml/data/phase6-free-duration-long-route-gnn-training/v3")
        paths = {
            graph_dir / "graph-schema-v3.json": SCHEMA_SHA256,
            graph_dir / "normalization-v3.json": NORMALIZATION_SHA256,
            graph_dir / "vocabularies-v3.json": VOCABULARIES_SHA256,
            training_dir / "frozen-development-gnn-v3.pt": MODEL_SHA256,
        }
        for path, expected in paths.items():
            if sha256_file(path) != expected:
                raise ValueError(f"冻结输入哈希不一致: {path}")
        schema = read_json(graph_dir / "graph-schema-v3.json")
        self.normalization = read_json(graph_dir / "normalization-v3.json")
        self.vocabularies = read_json(graph_dir / "vocabularies-v3.json")["vocabularies"]
        checkpoint = torch.load(training_dir / "frozen-development-gnn-v3.pt", map_location="cpu", weights_only=False)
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
        if not candidate_id or not isinstance(sequence, list) or not 1 <= len(sequence) <= 8:
            raise ValueError(f"搜索前缀ID或节点数非法: {candidate_id or '<missing>'}")
        if not isinstance(connections, list) or len(connections) != len(sequence) - 1:
            raise ValueError(f"搜索前缀连接数非法: {candidate_id}")
        for block in sequence:
            if block.get("modelName") not in ALLOWED_MODELS:
                raise ValueError(f"搜索前缀含未授权型号: {block.get('modelName')}")
            if block.get("modeId") not in self.vocabularies["modeId"]:
                raise ValueError(f"搜索前缀含训练词表外modeId: {block.get('modeId')}")
        if any(connection.get("geometry", {}).get("hardConstraintPassed") is not True for connection in connections):
            raise ValueError(f"搜索前缀在GNN评分前未通过硬约束: {candidate_id}")
        meta = _sequence_metadata(sequence)
        mode_vocab = self.vocabularies["modeId"]
        node_raw = [raw_node(block, index, sequence, candidate["inventory"], mode_vocab, meta) for index, block in enumerate(sequence)]
        edge_raw = [raw_edge(connection, sequence[index], sequence[index + 1]) for index, connection in enumerate(connections)]
        record = {
            "candidateId": candidate_id,
            "sampleId": candidate_id,
            "sampleType": "complete" if sequence[-1]["modelName"] == "MK.glb" else "prefix",
            "nodeFeatures": [normalized(row, self.normalization["node"]) for row in node_raw],
            "edgeFeatures": [normalized(row, self.normalization["edge"]) for row in edge_raw],
            "globalFeatures": normalized(raw_global(candidate, sequence, meta), self.normalization["global"]),
            "edgeIndex": [[index, index + 1] for index in range(len(connections))],
        }
        edge_index = torch.tensor(record["edgeIndex"], dtype=torch.long).t().contiguous() if record["edgeIndex"] else torch.empty((2, 0), dtype=torch.long)
        edge_features = (
            torch.tensor(record["edgeFeatures"], dtype=torch.float32)
            if record["edgeFeatures"]
            else torch.empty((0, len(self.normalization["edge"]["mean"])), dtype=torch.float32)
        )
        return GraphSample(record, torch.tensor(record["nodeFeatures"], dtype=torch.float32), edge_features, edge_index, torch.tensor(record["globalFeatures"], dtype=torch.float32))

    def infer(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 256:
            raise ValueError("每次必须提交1至256个搜索前缀")
        if len({str(row.get("candidateId")) for row in candidates}) != len(candidates):
            raise ValueError("搜索前缀candidateId重复")
        samples = [self.sample(row) for row in candidates]
        batch = collate(samples)
        with torch.inference_mode():
            output = self.model(batch)
        full_mean = torch.tensor(self.normalization["fullLabels"]["mean"][:3])
        full_std = torch.tensor(self.normalization["fullLabels"]["std"][:3])
        prefix_mean = torch.tensor(self.normalization["prefixLabels"]["mean"])
        prefix_std = torch.tensor(self.normalization["prefixLabels"]["std"])
        full = output["regression"] * full_std + full_mean
        prefix = output["prefixRegression"] * prefix_std + prefix_mean
        full_capture = torch.sigmoid(output["captureLogit"])
        prefix_capture = torch.sigmoid(output["prefixCaptureLogit"])
        rows = []
        for index, candidate in enumerate(candidates):
            full_time, full_length, full_score = (float(value) for value in full[index])
            prefix_score, prefix_time, completion_count = (float(value) for value in prefix[index])
            prefix_probability = float(prefix_capture[index])
            full_probability = float(full_capture[index])
            ranking_score = (
                .40 * prefix_probability
                + .25 * sigmoid(prefix_time / 15.0)
                + .25 * sigmoid(prefix_score / 12.0)
                + .10 * sigmoid((max(0.0, full_time) * (.25 + .75 * full_probability)) / 12.0)
            )
            rows.append({
                "candidateId": candidate["candidateId"],
                "complete": candidate["functionalSequence"][-1]["modelName"] == "MK.glb",
                "captureProbability": full_probability,
                "predictedEffectiveMotionTime": max(0.0, full_time),
                "predictedTrajectoryLength": max(0.0, full_length),
                "predictedScore": full_score,
                "prefixAuxPrediction": {
                    "captureProbability": prefix_probability,
                    "bestObservedEffectiveMotionTime": max(0.0, prefix_time),
                    "bestObservedCompletionScore": prefix_score,
                    "completionCount": max(0.0, completion_count),
                    "labelScope": "best-observed-real-Rapier-completions-not-global-optimum",
                },
                "rankingScore": ranking_score,
            })
        if any(not torch.equal(value, self.before[key]) for key, value in self.model.state_dict().items()):
            raise RuntimeError("冻结GNN v3在推理期间发生变化")
        if not finite_tree(rows): raise RuntimeError("GNN v3搜索输出存在NaN或Infinity")
        return {
            "version": VERSION,
            "rankingVersion": RANKING_VERSION,
            "model": {"configurationId": "C4-edge-prefix-aux", "seed": 20260914, "epoch": 22, "sha256": MODEL_SHA256},
            "inputHashes": {"schema": SCHEMA_SHA256, "normalization": NORMALIZATION_SHA256, "vocabularies": VOCABULARIES_SHA256},
            "predictions": rows,
            "testV3UsedForTuning": False,
            "formalTrainingEligible": False,
        }


def main() -> None:
    predictor = FrozenPredictor()
    if "--server" in sys.argv:
        for line in sys.stdin:
            try:
                payload = json.loads(line)
                result = predictor.infer(payload.get("candidates"))
                sys.stdout.write(json.dumps(result, ensure_ascii=True, allow_nan=False) + "\n")
            except Exception as error:
                sys.stdout.write(json.dumps({"__error__": f"{type(error).__name__}: {error}"}, ensure_ascii=True) + "\n")
            sys.stdout.flush()
        return
    payload = json.load(sys.stdin)
    json.dump(predictor.infer(payload.get("candidates")), sys.stdout, ensure_ascii=True, allow_nan=False)


if __name__ == "__main__":
    main()
