from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from free_duration_graph_data import (
    FreeDurationGraphSample,
    apply_normalization,
    collate_free_duration_graphs,
    raw_edge_features,
    raw_global_features,
    raw_node_features,
    sha256_file,
)
from free_duration_gnn_training import move_batch
from free_duration_gnn_training_v2 import ExperimentConfig, REGRESSION_NAMES, _model


VERSION = "6.3.1-web-gnn-inference-v1"
EXPECTED_MODEL_HASH = "9479eb27ca92b959f5572abd65024cbc111d8a13b14f7d58b3fdcb7ae3772b0f"
EXPECTED_FEATURE_SCHEMA_HASH = "75a6436cf971220084ee4c73e916c715cecf1a979bb2f70609d876a0c45fca00"
EXPECTED_NORMALIZATION_HASH = "3385ccd9645984abdf7b6b99937e661d1f93de81324f756d8498a6ac070470de"
EXPECTED_VOCABULARIES_HASH = "9639b1bd6576164c699f6c3dba7f76750455a65957ef924002e5ba11e74fcf21"
ALLOWED_MODELS = {"2.glb", "5.glb", "6.glb", "MK.glb"}
CAPTURE_THRESHOLD = 0.5
UNCAPTURED_FACTOR = 0.25


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_tree(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(_finite_tree(item) for item in value)
    if isinstance(value, dict):
        return all(_finite_tree(item) for item in value.values())
    return False


def _validate_graph(graph: dict[str, Any], vocabularies: dict[str, dict[str, int]]) -> None:
    candidate_id = str(graph.get("candidateId") or "")
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    # The frozen graph network is permutation/batch based and accepts variable
    # graph sizes. Phase 6.3.3-A extends inference-only validation to 8 nodes;
    # weights and all learned normalization records remain frozen.
    if not candidate_id or not isinstance(nodes, list) or not 3 <= len(nodes) <= 8:
        raise ValueError(f"候选{candidate_id or '<missing>'}的ID或节点数非法")
    if not isinstance(edges, list) or len(edges) != len(nodes) - 1:
        raise ValueError(f"候选{candidate_id}不是完整顺序轨道")
    if sum(bool(node.get("isStart")) for node in nodes) != 1:
        raise ValueError(f"候选{candidate_id}必须恰有一个起点")
    terminals = [node for node in nodes if node.get("isTerminal")]
    if len(terminals) != 1 or terminals[0].get("modelName") != "MK.glb" or nodes[-1] is not terminals[0]:
        raise ValueError(f"候选{candidate_id}必须以唯一MK终点结束")
    for node in nodes:
        model_name = str(node.get("modelName"))
        mode_id = str(node.get("modeId"))
        if model_name not in ALLOWED_MODELS:
            raise ValueError(f"候选{candidate_id}含未授权型号{model_name}")
        if model_name not in vocabularies["modelName"] or mode_id not in vocabularies["modeId"]:
            raise ValueError(f"候选{candidate_id}含训练词表外节点类别: {model_name}/{mode_id}")
    for edge in edges:
        connection_type = str(edge.get("connectionType"))
        if edge.get("hardConstraintPassed") is not True:
            raise ValueError(f"候选{candidate_id}含未通过硬约束的连接")
        if connection_type not in vocabularies["connectionType"]:
            raise ValueError(f"候选{candidate_id}含训练词表外连接类型{connection_type}")
    if not isinstance(graph.get("global"), dict) or not _finite_tree(graph):
        raise ValueError(f"候选{candidate_id}全局特征缺失或存在NaN/Infinity")


def _sample(graph: dict[str, Any], vocabularies: dict[str, dict[str, int]], normalization: dict[str, Any]) -> FreeDurationGraphSample:
    _validate_graph(graph, vocabularies)
    nodes = graph["nodes"]
    node_index = {node["nodeId"]: index for index, node in enumerate(nodes)}
    origin = nodes[0]["position"]
    node_features = [
        apply_normalization(raw_node_features(node, origin, len(nodes), vocabularies), normalization["node"])
        for node in nodes
    ]
    edge_features = [
        apply_normalization(raw_edge_features(edge, vocabularies), normalization["edge"])
        for edge in graph["edges"]
    ]
    global_features = apply_normalization(raw_global_features(graph), normalization["global"])
    edge_index = torch.tensor(
        [[node_index[edge["from"]], node_index[edge["to"]]] for edge in graph["edges"]],
        dtype=torch.long,
    ).t().contiguous()
    return FreeDurationGraphSample(
        candidate_id=str(graph["candidateId"]),
        task_id=str(graph.get("taskId") or "web-free-duration-task"),
        task_family_id=str(graph.get("taskFamilyId") or "web-free-duration-task-family"),
        route_family_id=str(graph.get("routeFamilyId") or graph["candidateId"]),
        route_lineage_id=str(graph.get("routeLineageId") or graph.get("routeFamilyId") or graph["candidateId"]),
        split="web-inference",
        node_features=torch.tensor(node_features, dtype=torch.float32),
        edge_index=edge_index,
        edge_features=torch.tensor(edge_features, dtype=torch.float32),
        global_features=torch.tensor(global_features, dtype=torch.float32),
        capture_label=torch.tensor(0.0),
        failure_label=torch.tensor(0),
        regression_raw=torch.zeros(3, dtype=torch.float32),
        regression_normalized=torch.zeros(3, dtype=torch.float32),
        label_mask=torch.zeros(5, dtype=torch.bool),
    )


def infer_graphs(
    graphs: list[dict[str, Any]],
    graph_dir: Path = Path("ml/data/phase6-free-duration-gnn-v2/v1"),
    training_dir: Path = Path("ml/data/phase6-free-duration-gnn-training-v2/v1"),
) -> dict[str, Any]:
    if not isinstance(graphs, list) or not 1 <= len(graphs) <= 100:
        raise ValueError("网页推理每次必须提交1至100条候选")
    if len({str(graph.get("candidateId")) for graph in graphs}) != len(graphs):
        raise ValueError("candidateId重复")

    model_path = training_dir / "frozen-development-model.pt"
    if sha256_file(model_path) != EXPECTED_MODEL_HASH:
        raise ValueError("冻结GNN权重哈希不一致，拒绝网页推理")
    protected_files = {
        "feature-schema.json": EXPECTED_FEATURE_SCHEMA_HASH,
        "train-normalization.json": EXPECTED_NORMALIZATION_HASH,
        "vocabularies.json": EXPECTED_VOCABULARIES_HASH,
    }
    for name, expected_hash in protected_files.items():
        if sha256_file(graph_dir / name) != expected_hash:
            raise ValueError(f"冻结GNN输入文件{name}哈希不一致，拒绝网页推理")
    vocab_record = _load_json(graph_dir / "vocabularies.json")
    vocabularies = vocab_record["vocabularies"]
    normalization = _load_json(graph_dir / "train-normalization.json")
    dimensions = _load_json(graph_dir / "conversion-quality-report.json")["dimensions"]
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = ExperimentConfig(**checkpoint["configuration"])
    model = _model(config, dimensions)
    model.load_state_dict(checkpoint["stateDict"], strict=True)
    model.eval()

    samples = [_sample(graph, vocabularies, normalization) for graph in graphs]
    predictions: list[dict[str, Any]] = []
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    label_mean = torch.tensor(normalization["labels"]["mean"], dtype=torch.float32)
    label_std = torch.tensor(normalization["labels"]["std"], dtype=torch.float32)
    failure_names = {index: name for name, index in vocabularies["failureType"].items()}

    with torch.inference_mode():
        for start in range(0, len(samples), 32):
            batch = move_batch(collate_free_duration_graphs(samples[start:start + 32]), torch.device("cpu"))
            output = model(batch)
            probabilities = torch.sigmoid(output["captureLogit"])
            regression = output["regressionNormalized"] * label_std + label_mean
            failure_indices = output["failureLogits"].argmax(dim=1)
            for index, candidate_id in enumerate(batch.candidate_ids):
                predicted = [float(value) for value in regression[index].tolist()]
                probability = float(probabilities[index])
                effective_time = max(0.0, predicted[0])
                expected_utility = effective_time * (UNCAPTURED_FACTOR + (1.0 - UNCAPTURED_FACTOR) * probability)
                predictions.append({
                    "candidateId": candidate_id,
                    "captureProbability": probability,
                    "capturePredicted": probability >= CAPTURE_THRESHOLD,
                    "predictedEffectiveMotionTime": effective_time,
                    "predictedTrajectoryLength": max(0.0, predicted[1]),
                    "predictedScore": predicted[2],
                    "predictedFailureType": failure_names.get(int(failure_indices[index]), "<UNK>"),
                    "expectedUtility": expected_utility,
                })

    if any(not torch.equal(value, before[key]) for key, value in model.state_dict().items()):
        raise RuntimeError("网页推理期间冻结模型参数发生变化")
    if not _finite_tree(predictions):
        raise RuntimeError("GNN输出存在NaN或Infinity")
    predictions.sort(key=lambda row: (-row["expectedUtility"], row["candidateId"]))
    for rank, prediction in enumerate(predictions, 1):
        prediction["gnnRank"] = rank
    return {
        "version": VERSION,
        "model": {
            "configurationId": config.id,
            "seed": int(checkpoint["seed"]),
            "sha256": EXPECTED_MODEL_HASH,
            "captureThreshold": CAPTURE_THRESHOLD,
            "parameterCount": sum(parameter.numel() for parameter in model.parameters()),
            "featureSchemaVersion": "free-duration-graph-features-v1",
            "featureSchemaSha256": EXPECTED_FEATURE_SCHEMA_HASH,
            "normalizationSha256": EXPECTED_NORMALIZATION_HASH,
            "vocabulariesSha256": EXPECTED_VOCABULARIES_HASH,
        },
        "objective": {
            "id": "gnn-expected-utility-v1",
            "formula": "max(0,predictedEffectiveMotionTime)*(0.25+0.75*captureProbability)",
            "uncapturedPenaltyFactor": UNCAPTURED_FACTOR,
        },
        "candidateCount": len(predictions),
        "predictions": predictions,
        "warning": "开发模型在线推理；GNN仅排序几何合法候选，Rapier结果才是本次真实物理验证。",
        "formalTrainingEligible": False,
    }


def main() -> None:
    if "--server" in sys.argv:
        for line in sys.stdin:
            try:
                payload = json.loads(line)
                result = infer_graphs(payload.get("graphs"))
                sys.stdout.write(json.dumps(result, ensure_ascii=True, allow_nan=False) + "\n")
            except Exception as error:
                sys.stdout.write(json.dumps({"__error__": f"{type(error).__name__}: {error}"}, ensure_ascii=True) + "\n")
            sys.stdout.flush()
        return
    try:
        payload = json.load(sys.stdin)
        result = infer_graphs(payload.get("graphs"))
        # ASCII-safe JSON avoids Windows pipe code-page ambiguity; JSON clients
        # decode the escaped Chinese text back to Unicode.
        sys.stdout.write(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except Exception as error:
        sys.stderr.write(f"{type(error).__name__}: {error}\n")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
