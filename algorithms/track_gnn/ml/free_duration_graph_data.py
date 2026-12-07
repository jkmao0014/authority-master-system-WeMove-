from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


FEATURE_SCHEMA_VERSION = "free-duration-graph-v1"
CONVERTER_VERSION = "6.2.1-v1"
UNK = "<UNK>"
MODEL_NAMES = ["1.glb", "2.glb", "5.glb", "6.glb", "MK.glb"]
INVENTORY_MODELS = ["1.glb", "2.glb", "5.glb", "6.glb", "MK.glb"]


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_value(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8")


def make_vocab(values: Iterable[str], fixed: Sequence[str] | None = None) -> dict[str, int]:
    ordered = [UNK]
    if fixed:
        ordered.extend(value for value in fixed if value not in ordered)
    ordered.extend(value for value in sorted(set(values)) if value not in ordered)
    return {value: index for index, value in enumerate(ordered)}


def one_hot(index: int, size: int) -> list[float]:
    result = [0.0] * size
    result[index if 0 <= index < size else 0] = 1.0
    return result


def direction_one_hot(value: Any) -> list[float]:
    if value is None:
        return one_hot(4, 5)
    direction = int(value)
    return one_hot(direction if 0 <= direction <= 3 else 4, 5)


def feature_schema(vocabularies: dict[str, dict[str, int]]) -> dict[str, Any]:
    model_names = [f"model::{name}" for name, _ in sorted(vocabularies["modelName"].items(), key=lambda item: item[1])]
    mode_names = [f"mode::{name}" for name, _ in sorted(vocabularies["modeId"].items(), key=lambda item: item[1])]
    connection_names = [f"connection::{name}" for name, _ in sorted(vocabularies["connectionType"].items(), key=lambda item: item[1])]
    node_continuous = [
        "position.col", "position.row", "position.layer",
        "relative.col", "relative.row", "relative.layer",
        "rotation.sin", "rotation.cos",
        "inputHeight", "outputHeight", "inputHeightPresent", "outputHeightPresent",
        "isStart", "isTerminal", "sequenceIndex", "sequencePositionNormalized",
    ]
    direction_names = [f"inputDirection::{index}" for index in range(5)] + [f"outputDirection::{index}" for index in range(5)]
    edge_continuous = ["portDistance", "heightDifference", "directionError", "hardConstraintPassed", "forwardSequence"]
    global_names = [
        "workspace.gridCount", "workspace.minLayer", "workspace.maxLayer", "workspace.maxFootprintCells",
        *[f"initialInventory.{name}" for name in INVENTORY_MODELS],
        *[f"usedInventory.{name}" for name in INVENTORY_MODELS],
        "maxFunctionalCount", "actualFunctionalCount", "inventoryUtilization",
    ]
    node_names = model_names + mode_names + node_continuous + direction_names
    edge_names = connection_names + edge_continuous
    return {
        "version": FEATURE_SCHEMA_VERSION,
        "node": {
            "names": node_names,
            "dimension": len(node_names),
            "normalizedIndices": [node_names.index(name) for name in node_continuous[:10] + ["sequenceIndex"]],
        },
        "edge": {
            "names": edge_names,
            "dimension": len(edge_names),
            "normalizedIndices": [edge_names.index(name) for name in edge_continuous[:3]],
        },
        "global": {
            "names": global_names,
            "dimension": len(global_names),
            "normalizedIndices": list(range(len(global_names))),
        },
        "labels": {
            "classification": ["captureLabel", "failureType"],
            "regression": ["effectiveMotionTime", "trajectoryLength", "score"],
            "rawAndNormalizedRegression": True,
        },
    }


def raw_node_features(node: dict[str, Any], origin: dict[str, float], count: int, vocabularies: dict[str, dict[str, int]]) -> list[float]:
    model_vocab = vocabularies["modelName"]
    mode_vocab = vocabularies["modeId"]
    position = node["position"]
    rotation = float(node.get("rotation") or 0.0)
    input_height = node.get("inputHeight")
    output_height = node.get("outputHeight")
    continuous = [
        float(position["col"]), float(position["row"]), float(position["layer"]),
        float(position["col"] - origin["col"]), float(position["row"] - origin["row"]), float(position["layer"] - origin["layer"]),
        math.sin(rotation), math.cos(rotation),
        float(input_height or 0.0), float(output_height or 0.0),
        float(input_height is not None), float(output_height is not None),
        float(bool(node.get("isStart"))), float(bool(node.get("isTerminal"))),
        float(node["sequenceIndex"]), float(node["sequenceIndex"]) / max(1, count - 1),
    ]
    return (
        one_hot(model_vocab.get(str(node["modelName"]), 0), len(model_vocab))
        + one_hot(mode_vocab.get(str(node["modeId"]), 0), len(mode_vocab))
        + continuous
        + direction_one_hot(node.get("inputDirection"))
        + direction_one_hot(node.get("outputDirection"))
    )


def raw_edge_features(edge: dict[str, Any], vocabularies: dict[str, dict[str, int]]) -> list[float]:
    vocab = vocabularies["connectionType"]
    return one_hot(vocab.get(str(edge["connectionType"]), 0), len(vocab)) + [
        float(edge.get("portDistance") or 0.0),
        float(edge.get("heightDifference") or 0.0),
        float(edge.get("directionError") or 0.0),
        float(bool(edge.get("hardConstraintPassed"))),
        1.0,
    ]


def raw_global_features(record: dict[str, Any]) -> list[float]:
    global_data = record["global"]
    workspace = global_data["workspace"]
    initial = global_data["initialInventory"]
    used = global_data["usedInventory"]
    initial_total = sum(float(initial.get(name, 0)) for name in INVENTORY_MODELS if name != "1.glb")
    used_total = sum(float(used.get(name, 0)) for name in INVENTORY_MODELS if name != "1.glb")
    return [
        float(workspace["gridCount"]), float(workspace["minLayer"]), float(workspace["maxLayer"]), float(workspace["maxFootprintCells"]),
        *[float(initial.get(name, 0)) for name in INVENTORY_MODELS],
        *[float(used.get(name, 0)) for name in INVENTORY_MODELS],
        float(global_data["maxFunctionalCount"]), float(global_data["actualFunctionalCount"]),
        used_total / max(1.0, initial_total),
    ]


def fit_normalization(vectors: list[list[float]], indices: list[int]) -> dict[str, list[float]]:
    if not vectors:
        raise ValueError("不能从空训练集拟合归一化参数")
    dimension = len(vectors[0])
    means = [0.0] * dimension
    stds = [1.0] * dimension
    for index in indices:
        values = [row[index] for row in vectors]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        means[index] = mean
        stds[index] = max(math.sqrt(variance), 1e-8)
    return {"mean": means, "std": stds, "normalizedIndices": list(indices)}


def apply_normalization(vector: list[float], stats: dict[str, list[float]]) -> list[float]:
    output = list(vector)
    for index in stats["normalizedIndices"]:
        output[index] = (output[index] - stats["mean"][index]) / stats["std"][index]
    return output


def detect_unknowns(rows: list[dict[str, Any]], vocabularies: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    unknowns: dict[str, dict[str, int]] = {"modelName": {}, "modeId": {}, "connectionType": {}, "failureType": {}}
    for row in rows:
        for node in row["nodes"]:
            for key in ["modelName", "modeId"]:
                value = str(node[key])
                if value not in vocabularies[key]:
                    unknowns[key][value] = unknowns[key].get(value, 0) + 1
        for edge in row["edges"]:
            value = str(edge["connectionType"])
            if value not in vocabularies["connectionType"]:
                unknowns["connectionType"][value] = unknowns["connectionType"].get(value, 0) + 1
        failure = str(row["labels"].get("failureType") or "none")
        if failure not in vocabularies["failureType"]:
            unknowns["failureType"][failure] = unknowns["failureType"].get(failure, 0) + 1
    return unknowns


def verify_no_leakage(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    leakage: list[dict[str, Any]] = []
    for key in ["taskFamilyId", "routeFamilyId", "routeLineageId"]:
        seen: dict[str, set[str]] = {}
        for row in rows:
            seen.setdefault(str(row[key]), set()).add(str(row["split"]))
        leakage.extend({"key": key, "family": family, "splits": sorted(splits)} for family, splits in seen.items() if len(splits) > 1)
    return leakage


def convert_dataset(
    input_dir: Path,
    output_dir: Path,
    seed: int = 20260901,
    expected_count: int = 300,
    test_split: str = "test",
) -> dict[str, Any]:
    graph_path = input_dir / "graph-preparation.jsonl"
    physical_path = input_dir / "physical-results.jsonl"
    split_path = input_dir / "dataset-split.json"
    quality_path = input_dir / "quality-report.json"
    graphs = read_jsonl(graph_path)
    physical = read_jsonl(physical_path)
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    source_quality = json.loads(quality_path.read_text(encoding="utf-8"))
    if len(graphs) != expected_count or len(physical) != expected_count:
        raise ValueError(f"固定输入必须各有{expected_count}条，实际图{len(graphs)}、物理{len(physical)}")
    graph_ids = [row["candidateId"] for row in graphs]
    physical_by_id = {row["candidateId"]: row for row in physical}
    if len(set(graph_ids)) != expected_count or set(graph_ids) != set(physical_by_id):
        raise ValueError("图记录与物理记录candidateId不完全对应")
    if any(physical_by_id[candidate_id]["runStatus"] != "completed" for candidate_id in graph_ids):
        raise ValueError("阶段6.2.1不接受not-run或execution-error物理结果")
    if any(row["labels"].get("formalTrainingEligible") is not False for row in graphs):
        raise ValueError("开发数据资格被错误升级")
    assignment = splits["assignment"]
    if any(assignment.get(row["candidateId"]) != row["split"] for row in graphs):
        raise ValueError("图记录中的split与冻结划分不一致")
    split_names = ["train", "validation", test_split]
    split_counts = {name: sum(row["split"] == name for row in graphs) for name in split_names}
    expected_split_counts = {name: int(splits["counts"][name]) for name in split_names}
    if split_counts != expected_split_counts:
        raise ValueError(f"冻结划分数量被改变: {split_counts}")
    leakage = verify_no_leakage(graphs)
    if leakage:
        raise ValueError(f"检测到谱系泄漏: {leakage[:3]}")

    train_rows = [row for row in graphs if row["split"] == "train"]
    vocabularies = {
        "modelName": make_vocab((node["modelName"] for row in train_rows for node in row["nodes"]), fixed=MODEL_NAMES),
        "modeId": make_vocab(node["modeId"] for row in train_rows for node in row["nodes"]),
        "connectionType": make_vocab(edge["connectionType"] for row in train_rows for edge in row["edges"]),
        "failureType": make_vocab(str(row["labels"].get("failureType") or "none") for row in train_rows),
    }
    schema = feature_schema(vocabularies)

    raw_records: list[dict[str, Any]] = []
    for row in graphs:
        origin = row["nodes"][0]["position"]
        node_index = {node["nodeId"]: index for index, node in enumerate(row["nodes"])}
        raw_records.append({
            "candidateId": row["candidateId"], "taskId": row["taskId"], "taskFamilyId": row["taskFamilyId"],
            "routeFamilyId": row["routeFamilyId"], "routeLineageId": row["routeLineageId"], "split": row["split"],
            "nodeFeaturesRaw": [raw_node_features(node, origin, len(row["nodes"]), vocabularies) for node in row["nodes"]],
            "edgeIndex": [[node_index[edge["from"]], node_index[edge["to"]]] for edge in row["edges"]],
            "edgeFeaturesRaw": [raw_edge_features(edge, vocabularies) for edge in row["edges"]],
            "globalFeaturesRaw": raw_global_features(row),
            "labelsRaw": {
                "captureLabel": float(bool(row["labels"]["captureLabel"])),
                "effectiveMotionTime": float(row["labels"]["effectiveMotionTime"]),
                "trajectoryLength": float(row["labels"]["trajectoryLength"]),
                "score": float(row["labels"]["score"]),
                "failureType": str(row["labels"].get("failureType") or "none"),
            },
            "labelMask": {
                "captureLabel": bool(row["labels"]["labelMask"]),
                "effectiveMotionTime": bool(row["labels"]["labelMask"]),
                "trajectoryLength": bool(row["labels"]["labelMask"]),
                "score": bool(row["labels"]["labelMask"]),
                "failureType": bool(row["labels"]["labelMask"]),
            },
            "labelSource": row["labels"]["labelSource"], "formalTrainingEligible": False,
        })

    train_raw = [record for record in raw_records if record["split"] == "train"]
    node_vectors = [vector for record in train_raw for vector in record["nodeFeaturesRaw"]]
    edge_vectors = [vector for record in train_raw for vector in record["edgeFeaturesRaw"]]
    global_vectors = [record["globalFeaturesRaw"] for record in train_raw]
    regression_names = ["effectiveMotionTime", "trajectoryLength", "score"]
    label_vectors = [[record["labelsRaw"][name] for name in regression_names] for record in train_raw]
    normalization = {
        "version": CONVERTER_VERSION,
        "fitSplit": "train",
        "fitCandidateIdsSha256": sha256_value(sorted(record["candidateId"] for record in train_raw)),
        "node": fit_normalization(node_vectors, schema["node"]["normalizedIndices"]),
        "edge": fit_normalization(edge_vectors, schema["edge"]["normalizedIndices"]),
        "global": fit_normalization(global_vectors, schema["global"]["normalizedIndices"]),
        "labels": fit_normalization(label_vectors, list(range(len(regression_names)))),
        "labelNames": regression_names,
    }
    converted: list[dict[str, Any]] = []
    for record in raw_records:
        raw_labels = record.pop("labelsRaw")
        node_raw = record.pop("nodeFeaturesRaw")
        edge_raw = record.pop("edgeFeaturesRaw")
        global_raw = record.pop("globalFeaturesRaw")
        label_vector = [raw_labels[name] for name in regression_names]
        normalized_labels = apply_normalization(label_vector, normalization["labels"])
        converted.append({
            **record,
            "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
            "nodeFeatures": [apply_normalization(vector, normalization["node"]) for vector in node_raw],
            "edgeFeatures": [apply_normalization(vector, normalization["edge"]) for vector in edge_raw],
            "globalFeatures": apply_normalization(global_raw, normalization["global"]),
            "labels": {
                "captureLabel": raw_labels["captureLabel"],
                "failureType": vocabularies["failureType"].get(raw_labels["failureType"], 0),
                "failureTypeName": raw_labels["failureType"],
                "regressionRaw": dict(zip(regression_names, label_vector)),
                "regressionNormalized": dict(zip(regression_names, normalized_labels)),
            },
        })

    unknowns = detect_unknowns(graphs, vocabularies)
    unknown_count = sum(sum(values.values()) for values in unknowns.values())
    all_numbers_finite = all(
        math.isfinite(value)
        for record in converted
        for vector in record["nodeFeatures"] + record["edgeFeatures"] + [record["globalFeatures"]]
        for value in vector
    )
    for split in split_names:
        write_jsonl(output_dir / f"{split}.jsonl", (record for record in converted if record["split"] == split))
    vocab_record = {
        "version": CONVERTER_VERSION,
        "fitSplit": "train",
        "vocabularies": vocabularies,
        "sha256": sha256_value(vocabularies),
    }
    schema["sha256"] = sha256_value(schema)
    normalization["sha256"] = sha256_value(normalization)
    write_json(output_dir / "vocabularies.json", vocab_record)
    write_json(output_dir / "feature-schema.json", schema)
    write_json(output_dir / "train-normalization.json", normalization)
    output_filenames = [f"{name}.jsonl" for name in split_names]
    output_hashes = {name: sha256_file(output_dir / name) for name in output_filenames}
    test_lock = None
    if test_split == "test-v2":
        source_lock_path = input_dir / "test-v2-lock.json"
        source_lock = json.loads(source_lock_path.read_text(encoding="utf-8")) if source_lock_path.exists() else {}
        test_lock = {
            **source_lock,
            "graphFile": "test-v2.jsonl",
            "graphFileSha256": output_hashes["test-v2.jsonl"],
            "featureSchemaSha256": schema["sha256"],
            "normalizationSha256": normalization["sha256"],
            "predictionsGenerated": False,
            "metricsComputed": False,
        }
        test_lock["sha256"] = sha256_value(test_lock)
        write_json(output_dir / "test-v2-lock.json", test_lock)
    report = {
        "version": CONVERTER_VERSION,
        "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        "seed": seed,
        "source": {
            "directory": str(input_dir),
            "hashes": {path.name: sha256_file(path) for path in [graph_path, physical_path, split_path, quality_path]},
            "sourceQualityPassed": source_quality.get("passed") is True,
            "formalTrainingEligible": False,
        },
        "counts": split_counts,
        "graphsConverted": len(converted),
        "dimensions": {
            "node": schema["node"]["dimension"],
            "edge": schema["edge"]["dimension"],
            "global": schema["global"]["dimension"],
            "failureClasses": len(vocabularies["failureType"]),
        },
        "labels": {
            "capture": {"positive": sum(record["labels"]["captureLabel"] == 1 for record in converted), "negative": sum(record["labels"]["captureLabel"] == 0 for record in converted)},
            "failureTypes": {name: sum(record["labels"]["failureTypeName"] == name for record in converted) for name in vocabularies["failureType"] if name != UNK},
        },
        "unknowns": unknowns,
        "unknownCount": unknown_count,
        "leakage": leakage,
        "normalizationFitSplit": "train",
        "outputHashes": output_hashes,
        "testV2Lock": test_lock,
        "gates": {
            f"all{expected_count}Parsed": len(converted) == expected_count,
            "candidateIdsUniqueAndMatched": len(set(graph_ids)) == expected_count and set(graph_ids) == set(physical_by_id),
            "nodeAndEdgeCountsValid": all(len(record["edgeIndex"]) == len(record["nodeFeatures"]) - 1 for record in converted),
            "featureDimensionsStable": all(len(vector) == schema["node"]["dimension"] for record in converted for vector in record["nodeFeatures"]) and all(len(vector) == schema["edge"]["dimension"] for record in converted for vector in record["edgeFeatures"]) and all(len(record["globalFeatures"]) == schema["global"]["dimension"] for record in converted),
            "noNaNOrInfinity": all_numbers_finite,
            "unknownsExplicitlyRecorded": True,
            "oneStartAndOneTerminal": all(
                sum(bool(node.get("isStart")) for node in row["nodes"]) == 1
                and sum(bool(node.get("isTerminal")) and node.get("modelName") == "MK.glb" for node in row["nodes"]) == 1
                for row in graphs
            ),
            "noLineageLeakage": not leakage,
            "trainOnlyPreprocessing": normalization["fitSplit"] == "train" and vocab_record["fitSplit"] == "train",
            "developmentQualificationPreserved": all(record["formalTrainingEligible"] is False for record in converted),
        },
    }
    report["passed"] = all(report["gates"].values())
    report["datasetSha256"] = sha256_value({"outputs": output_hashes, "schema": schema["sha256"], "normalization": normalization["sha256"]})
    write_json(output_dir / "conversion-quality-report.json", report)
    return report


@dataclass
class FreeDurationGraphSample:
    candidate_id: str
    task_id: str
    task_family_id: str
    route_family_id: str
    route_lineage_id: str
    split: str
    node_features: Tensor
    edge_index: Tensor
    edge_features: Tensor
    global_features: Tensor
    capture_label: Tensor
    failure_label: Tensor
    regression_raw: Tensor
    regression_normalized: Tensor
    label_mask: Tensor


class FreeDurationGraphDataset(Dataset[FreeDurationGraphSample]):
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.records = read_jsonl(self.path)
        if not self.records:
            raise ValueError(f"图数据为空: {self.path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> FreeDurationGraphSample:
        record = self.records[index]
        labels = record["labels"]
        regression_names = ["effectiveMotionTime", "trajectoryLength", "score"]
        edge_index = torch.tensor(record["edgeIndex"], dtype=torch.long).t().contiguous()
        if edge_index.numel() == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        mask = record["labelMask"]
        return FreeDurationGraphSample(
            candidate_id=record["candidateId"], task_id=record["taskId"], task_family_id=record["taskFamilyId"],
            route_family_id=record["routeFamilyId"], route_lineage_id=record["routeLineageId"], split=record["split"],
            node_features=torch.tensor(record["nodeFeatures"], dtype=torch.float32),
            edge_index=edge_index,
            edge_features=torch.tensor(record["edgeFeatures"], dtype=torch.float32),
            global_features=torch.tensor(record["globalFeatures"], dtype=torch.float32),
            capture_label=torch.tensor(labels["captureLabel"], dtype=torch.float32),
            failure_label=torch.tensor(labels["failureType"], dtype=torch.long),
            regression_raw=torch.tensor([labels["regressionRaw"][name] for name in regression_names], dtype=torch.float32),
            regression_normalized=torch.tensor([labels["regressionNormalized"][name] for name in regression_names], dtype=torch.float32),
            label_mask=torch.tensor([mask["captureLabel"], mask["failureType"], mask["effectiveMotionTime"], mask["trajectoryLength"], mask["score"]], dtype=torch.bool),
        )


@dataclass
class FreeDurationGraphBatch:
    candidate_ids: list[str]
    task_ids: list[str]
    route_family_ids: list[str]
    node_features: Tensor
    edge_index: Tensor
    edge_features: Tensor
    batch_index: Tensor
    graph_ptr: Tensor
    global_features: Tensor
    capture_labels: Tensor
    failure_labels: Tensor
    regression_raw: Tensor
    regression_normalized: Tensor
    label_mask: Tensor


def collate_free_duration_graphs(samples: list[FreeDurationGraphSample]) -> FreeDurationGraphBatch:
    if not samples:
        raise ValueError("不能批处理空图列表")
    node_offset = 0
    shifted_edges: list[Tensor] = []
    batch_indices: list[Tensor] = []
    graph_ptr = [0]
    for graph_index, sample in enumerate(samples):
        shifted_edges.append(sample.edge_index + node_offset)
        batch_indices.append(torch.full((sample.node_features.shape[0],), graph_index, dtype=torch.long))
        node_offset += sample.node_features.shape[0]
        graph_ptr.append(node_offset)
    return FreeDurationGraphBatch(
        candidate_ids=[sample.candidate_id for sample in samples],
        task_ids=[sample.task_id for sample in samples],
        route_family_ids=[sample.route_family_id for sample in samples],
        node_features=torch.cat([sample.node_features for sample in samples], dim=0),
        edge_index=torch.cat(shifted_edges, dim=1),
        edge_features=torch.cat([sample.edge_features for sample in samples], dim=0),
        batch_index=torch.cat(batch_indices),
        graph_ptr=torch.tensor(graph_ptr, dtype=torch.long),
        global_features=torch.stack([sample.global_features for sample in samples]),
        capture_labels=torch.stack([sample.capture_label for sample in samples]),
        failure_labels=torch.stack([sample.failure_label for sample in samples]),
        regression_raw=torch.stack([sample.regression_raw for sample in samples]),
        regression_normalized=torch.stack([sample.regression_normalized for sample in samples]),
        label_mask=torch.stack([sample.label_mask for sample in samples]),
    )


def make_graph_loader(path: Path, batch_size: int, split: str, seed: int = 20260901) -> DataLoader:
    dataset = FreeDurationGraphDataset(path)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        generator=generator if split == "train" else None,
        collate_fn=collate_free_duration_graphs,
        num_workers=0,
    )


class MessageLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.message_linear = nn.Linear(hidden_dim + edge_dim, hidden_dim)

    def forward(self, nodes: Tensor, edge_index: Tensor, edge_features: Tensor) -> Tensor:
        source, target = edge_index
        messages = self.message_linear(torch.cat([nodes[source], edge_features], dim=-1))
        aggregate = torch.zeros_like(nodes)
        counts = torch.zeros((nodes.shape[0], 1), dtype=nodes.dtype, device=nodes.device)
        aggregate.index_add_(0, target, messages)
        counts.index_add_(0, target, torch.ones((target.shape[0], 1), dtype=nodes.dtype, device=nodes.device))
        return F.relu(self.self_linear(nodes) + aggregate / counts.clamp_min(1.0))


class MinimalFreeDurationGNN(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, failure_classes: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([MessageLayer(hidden_dim, edge_dim), MessageLayer(hidden_dim, edge_dim)])
        self.global_encoder = nn.Linear(global_dim, hidden_dim)
        self.capture_head = nn.Linear(hidden_dim * 2, 1)
        self.regression_head = nn.Linear(hidden_dim * 2, 3)
        self.failure_head = nn.Linear(hidden_dim * 2, failure_classes)

    def forward(self, batch: FreeDurationGraphBatch) -> dict[str, Tensor]:
        nodes = F.relu(self.node_encoder(batch.node_features))
        for layer in self.layers:
            nodes = layer(nodes, batch.edge_index, batch.edge_features)
        graph_count = batch.global_features.shape[0]
        pooled = torch.zeros((graph_count, nodes.shape[1]), dtype=nodes.dtype, device=nodes.device)
        counts = torch.zeros((graph_count, 1), dtype=nodes.dtype, device=nodes.device)
        pooled.index_add_(0, batch.batch_index, nodes)
        counts.index_add_(0, batch.batch_index, torch.ones((nodes.shape[0], 1), dtype=nodes.dtype, device=nodes.device))
        representation = torch.cat([pooled / counts.clamp_min(1.0), F.relu(self.global_encoder(batch.global_features))], dim=-1)
        return {
            "captureLogit": self.capture_head(representation).squeeze(-1),
            "regressionNormalized": self.regression_head(representation),
            "failureLogits": self.failure_head(representation),
        }


def multitask_loss(outputs: dict[str, Tensor], batch: FreeDurationGraphBatch) -> tuple[Tensor, dict[str, float]]:
    capture_mask = batch.label_mask[:, 0]
    failure_mask = batch.label_mask[:, 1]
    regression_mask = batch.label_mask[:, 2:5]
    capture = F.binary_cross_entropy_with_logits(outputs["captureLogit"][capture_mask], batch.capture_labels[capture_mask])
    regression = F.mse_loss(outputs["regressionNormalized"][regression_mask], batch.regression_normalized[regression_mask])
    failure = F.cross_entropy(outputs["failureLogits"][failure_mask], batch.failure_labels[failure_mask])
    total = capture + regression + 0.25 * failure
    return total, {"capture": float(capture.detach()), "regression": float(regression.detach()), "failure": float(failure.detach()), "total": float(total.detach())}


def run_forward_backward_smoke(output_dir: Path, seed: int = 20260901, batch_size: int = 16) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    schema = json.loads((output_dir / "feature-schema.json").read_text(encoding="utf-8"))
    vocabularies = json.loads((output_dir / "vocabularies.json").read_text(encoding="utf-8"))["vocabularies"]
    loader = make_graph_loader(output_dir / "train.jsonl", batch_size=batch_size, split="train", seed=seed)
    batch = next(iter(loader))
    model = MinimalFreeDurationGNN(
        node_dim=schema["node"]["dimension"], edge_dim=schema["edge"]["dimension"],
        global_dim=schema["global"]["dimension"], failure_classes=len(vocabularies["failureType"]), hidden_dim=32,
    )
    outputs = model(batch)
    loss, losses = multitask_loss(outputs, batch)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    report = {
        "version": CONVERTER_VERSION,
        "purpose": "data-interface-smoke-only-not-training",
        "device": "cpu",
        "seed": seed,
        "batchSize": len(batch.candidate_ids),
        "batchCandidateIds": batch.candidate_ids,
        "totalNodes": int(batch.node_features.shape[0]),
        "totalEdges": int(batch.edge_features.shape[0]),
        "dimensions": {"node": int(batch.node_features.shape[1]), "edge": int(batch.edge_features.shape[1]), "global": int(batch.global_features.shape[1])},
        "outputShapes": {name: list(tensor.shape) for name, tensor in outputs.items()},
        "losses": losses,
        "lossFinite": bool(torch.isfinite(loss).item()),
        "gradientTensorCount": len(gradients),
        "gradientsFinite": bool(gradients and all(torch.isfinite(gradient).all().item() for gradient in gradients)),
        "optimizerSteps": 0,
        "weightsSaved": False,
        "formalTrainingPerformed": False,
    }
    report["passed"] = report["lossFinite"] and report["gradientsFinite"] and report["outputShapes"] == {
        "captureLogit": [batch_size], "regressionNormalized": [batch_size, 3], "failureLogits": [batch_size, len(vocabularies["failureType"])]
    }
    write_json(output_dir / "forward-backward-smoke-report.json", report)
    return report
