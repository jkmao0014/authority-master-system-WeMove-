from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


VERSION = "6.3.8-E-ideal-gnn-v1"
SOURCE_VERSION = "6.3.8-D-ideal-motion-dev-v1"
SCHEMA_VERSION = "ideal-motion-graph-v1"
MODELS = ["<UNK>", "1.glb", "2.glb", "3.glb", "4.glb", "5.glb", "6.glb", "7.glb", "8.glb", "9.glb", "10.glb", "11.glb", "12.glb", "MK.glb"]
ABILITIES = ["<UNK>", "straight", "curve", "crossing", "drop", "release", "capture", "end"]
CONNECTIONS = ["<UNK>", "contact", "capture", "trigger", "flight"]
PROFILES = ["<UNK>", "classic-balanced", "straight-diverse", "curve-diverse"]
INVENTORY_MODELS = [f"{index}.glb" for index in range(1, 13)] + ["MK.glb"]


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def one_hot(value: str, vocabulary: list[str]) -> list[float]:
    result = [0.0] * len(vocabulary)
    result[vocabulary.index(value) if value in vocabulary else 0] = 1.0
    return result


def _point(value: Any) -> tuple[list[float], float]:
    if not isinstance(value, dict):
        return [0.0, 0.0, 0.0], 0.0
    return [float(value.get(axis, 0.0)) for axis in ("x", "y", "z")], 1.0


def validate_source(source_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    required = ["graph-preparation.jsonl", "dataset-split.json", "quality-report.json", "manifest.json"]
    missing = [name for name in required if not (source_dir / name).is_file()]
    if missing:
        raise ValueError(f"6.3.8-D输入缺失: {missing}")
    manifest = read_json(source_dir / "manifest.json")
    quality = read_json(source_dir / "quality-report.json")
    split = read_json(source_dir / "dataset-split.json")
    rows = read_jsonl(source_dir / "graph-preparation.jsonl")
    if manifest.get("datasetVersion") != SOURCE_VERSION or quality.get("datasetVersion") != SOURCE_VERSION:
        raise ValueError("6.3.8-D数据版本不匹配")
    if quality.get("passed") is not True or len(rows) != 120:
        raise ValueError("6.3.8-D质量门禁未通过或候选数不是120")
    for meta in manifest.get("files", []):
        path = source_dir / str(meta.get("name"))
        if not path.is_file() or sha256_file(path) != meta.get("sha256"):
            raise ValueError(f"6.3.8-D文件哈希不匹配: {path.name}")
    ids = [str(row["candidateId"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("candidateId不唯一")
    owners: dict[str, str] = {}
    for split_name, values in split.get("splits", {}).items():
        for candidate_id in values:
            if candidate_id in owners:
                raise ValueError(f"候选重复划分: {candidate_id}")
            owners[candidate_id] = split_name
    if set(owners) != set(ids):
        raise ValueError("数据划分与120条图不完全对应")
    for row in rows:
        if row.get("formalTrainingEligible") is not False or row.get("labels", {}).get("physicalLabelMask") is not False or row.get("labels", {}).get("realityLabelMask") is not False:
            raise ValueError("理想数据隔离标记被破坏")
        if row.get("labels", {}).get("idealPathReachesMk") is not True:
            raise ValueError("E阶段只接受完成MK的理想几何路线")
        if len(row.get("nodes", [])) < 2 or len(row.get("edges", [])) != len(row.get("nodes", [])) - 1:
            raise ValueError(f"节点边数量不匹配: {row.get('candidateId')}")
        row["split"] = owners[row["candidateId"]]
    for key in ("taskFamilyId", "routeLineageId"):
        family_owner: dict[str, str] = {}
        for row in rows:
            value = str(row[key])
            if value in family_owner and family_owner[value] != row["split"]:
                raise ValueError(f"谱系泄漏: {key}:{value}")
            family_owner[value] = row["split"]
    return rows, split, quality


def encode_graph(row: dict[str, Any]) -> dict[str, Any]:
    nodes = row["nodes"]
    workspace = row["global"]["workspace"]
    cols = max(1.0, float(workspace.get("gridCols", workspace.get("gridCount", 14))))
    rows = max(1.0, float(workspace.get("gridRows", workspace.get("gridCount", 14))))
    layers = max(1.0, float(workspace.get("maxLayer", 2)) - float(workspace.get("minLayer", 0)) + 1.0)
    origin = nodes[0]["position"]
    node_features = []
    unknowns: list[str] = []
    for node in nodes:
        model = str(node.get("modelName", "<UNK>"))
        ability = str(node.get("ability", "<UNK>"))
        if model not in MODELS:
            unknowns.append(f"model:{model}")
        if ability not in ABILITIES:
            unknowns.append(f"ability:{ability}")
        position = node["position"]
        rotation = float(node.get("rotation", 0.0))
        input_point, input_mask = _point(node.get("inputPoint"))
        output_point, output_mask = _point(node.get("outputPoint"))
        sequence_index = int(node.get("sequenceIndex", 0))
        denominator = max(1, len(nodes) - 1)
        node_features.append(
            one_hot(model, MODELS)
            + one_hot(ability, ABILITIES)
            + [float(position["col"]) / cols, float(position["row"]) / rows, float(position["layer"]) / layers]
            + [(float(position["col"]) - float(origin["col"])) / cols, (float(position["row"]) - float(origin["row"])) / rows, (float(position["layer"]) - float(origin["layer"])) / layers]
            + [math.sin(rotation), math.cos(rotation), sequence_index / denominator, 1.0 / len(nodes)]
            + [float(bool(node.get("isStart"))), float(bool(node.get("isTerminal")))]
            + input_point + [input_mask] + output_point + [output_mask]
        )
    edge_features = []
    edge_index = []
    node_index = {str(node["nodeId"]): index for index, node in enumerate(nodes)}
    for edge in row["edges"]:
        connection = str(edge.get("connectionType", "<UNK>"))
        if connection not in CONNECTIONS:
            unknowns.append(f"connection:{connection}")
        edge_index.append([node_index[str(edge["from"])], node_index[str(edge["to"])]])
        edge_features.append(one_hot(connection, CONNECTIONS) + [
            float(edge.get("distanceCells", 0.0)),
            float(edge.get("heightErrorCells", 0.0)),
            float(edge.get("directionErrorDegrees", 0.0)) / 180.0,
            float(bool(edge.get("hardConstraintPassed")))
        ])
    inventory = row["global"]["inventory"]
    used = {name: 0 for name in INVENTORY_MODELS}
    for node in nodes:
        if node["modelName"] in used:
            used[node["modelName"]] += 1
    global_features = (
        one_hot(str(row["global"].get("profileId", "<UNK>")), PROFILES)
        + [cols / 20.0, rows / 20.0, layers / 4.0, len(nodes) / 12.0]
        + [float(inventory.get(name, 0)) / 12.0 for name in INVENTORY_MODELS]
        + [float(used[name]) / 12.0 for name in INVENTORY_MODELS]
        + [sum(used.values()) / max(1.0, sum(float(inventory.get(name, 0)) for name in INVENTORY_MODELS))]
    )
    labels = row["labels"]
    target = [float(labels["idealCenterlineLengthCells"]), float(labels["idealMotionTimeSeconds"]), float(row["global"]["routeLength"])]
    values = node_features + edge_features + [global_features, target]
    if any(not math.isfinite(float(value)) for vector in values for value in vector):
        raise ValueError(f"NaN或Infinity: {row['candidateId']}")
    return {
        "schemaVersion": SCHEMA_VERSION,
        "candidateId": row["candidateId"], "taskId": row["taskId"], "taskFamilyId": row["taskFamilyId"],
        "routeFamilyId": row["routeFamilyId"], "routeLineageId": row["routeLineageId"], "split": row["split"],
        "nodeFeatures": node_features, "edgeFeatures": edge_features, "edgeIndex": edge_index, "globalFeatures": global_features,
        "targetsRaw": target, "targetsNormalized": None, "unknownCategories": sorted(set(unknowns)),
        "labelSource": "ideal-motion-v1", "physicalLabelMask": False, "realityLabelMask": False,
        "formalTrainingEligible": False,
    }


def fit_normalization(records: list[dict[str, Any]]) -> dict[str, Any]:
    values = torch.tensor([row["targetsRaw"] for row in records], dtype=torch.float32)
    mean = values.mean(0)
    std = values.std(0, unbiased=False).clamp_min(1e-8)
    return {"version": "ideal-motion-train-only-normalization-v1", "fitSplit": "train", "labels": ["idealCenterlineLengthCells", "idealMotionTimeSeconds", "routeLength"], "mean": mean.tolist(), "std": std.tolist()}


def apply_normalization(records: list[dict[str, Any]], normalization: dict[str, Any]) -> None:
    mean, std = normalization["mean"], normalization["std"]
    for row in records:
        row["targetsNormalized"] = [(value - mean[index]) / std[index] for index, value in enumerate(row["targetsRaw"])]


class IdealMotionDataset(Dataset):
    def __init__(self, path: Path, allowed_split: str, require_labels: bool = True):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.records = payload["records"]
        if any(row["split"] != allowed_split for row in self.records):
            raise ValueError("数据文件包含错误划分")
        if require_labels and any(row.get("targetsNormalized") is None for row in self.records):
            raise PermissionError("当前划分没有可用标签")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


@dataclass
class GraphBatch:
    nodes: Tensor
    edges: Tensor
    edge_index: Tensor
    node_batch: Tensor
    global_features: Tensor
    targets: Tensor | None
    records: list[dict[str, Any]]


def collate(records: list[dict[str, Any]]) -> GraphBatch:
    nodes, edges, indexes, batches = [], [], [], []
    offset = 0
    for graph_index, row in enumerate(records):
        node = torch.tensor(row["nodeFeatures"], dtype=torch.float32)
        edge = torch.tensor(row["edgeFeatures"], dtype=torch.float32)
        index = torch.tensor(row["edgeIndex"], dtype=torch.long).t().contiguous()
        nodes.append(node); edges.append(edge); indexes.append(index + offset); batches.append(torch.full((len(node),), graph_index, dtype=torch.long))
        offset += len(node)
    labels_available = all(row.get("targetsNormalized") is not None for row in records)
    return GraphBatch(
        nodes=torch.cat(nodes), edges=torch.cat(edges), edge_index=torch.cat(indexes, dim=1), node_batch=torch.cat(batches),
        global_features=torch.tensor([row["globalFeatures"] for row in records], dtype=torch.float32),
        targets=torch.tensor([row["targetsNormalized"] for row in records], dtype=torch.float32) if labels_available else None,
        records=records,
    )


def loader(path: Path, split: str, batch_size: int, seed: int, shuffle: bool = False) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(IdealMotionDataset(path, split), batch_size=batch_size, shuffle=shuffle, generator=generator, collate_fn=collate, num_workers=0)


class IdealMotionGNN(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, hidden: int = 48, layers: int = 2):
        super().__init__()
        self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.message_layers = nn.ModuleList(nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, hidden)) for _ in range(layers))
        self.update_layers = nn.ModuleList(nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.LayerNorm(hidden)) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden * 2 + global_dim, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, batch: GraphBatch) -> Tensor:
        node = self.node_encoder(batch.nodes)
        edge = self.edge_encoder(batch.edges)
        source, target = batch.edge_index
        for message_layer, update_layer in zip(self.message_layers, self.update_layers):
            message = message_layer(torch.cat([node[source], edge], dim=1))
            aggregate = torch.zeros_like(node)
            aggregate.index_add_(0, target, message)
            degree = torch.zeros((len(node), 1), dtype=node.dtype, device=node.device)
            degree.index_add_(0, target, torch.ones((len(target), 1), dtype=node.dtype, device=node.device))
            node = update_layer(torch.cat([node, aggregate / degree.clamp_min(1.0)], dim=1))
        graph_count = len(batch.records)
        mean_pool = torch.zeros((graph_count, node.shape[1]), dtype=node.dtype, device=node.device)
        mean_pool.index_add_(0, batch.node_batch, node)
        counts = torch.bincount(batch.node_batch, minlength=graph_count).to(node.dtype).unsqueeze(1)
        mean_pool = mean_pool / counts.clamp_min(1.0)
        max_pool = torch.stack([node[batch.node_batch == index].max(0).values for index in range(graph_count)])
        return self.head(torch.cat([mean_pool, max_pool, batch.global_features], dim=1))


def loss_fn(output: Tensor, target: Tensor) -> tuple[Tensor, dict[str, float]]:
    primary = F.mse_loss(output[:, :2], target[:, :2])
    auxiliary = F.mse_loss(output[:, 2], target[:, 2])
    loss = primary + 0.2 * auxiliary
    return loss, {"total": float(loss.detach()), "idealRegression": float(primary.detach()), "routeLengthAuxiliary": float(auxiliary.detach())}


def set_seed(seed: int) -> None:
    random.seed(seed); torch.manual_seed(seed)
    # 当前Windows CPU运行时缺少torch._inductor的可选SymPy依赖；小模型使用
    # 单线程CPU与固定seed即可保持本阶段重复运行一致，又不引入新系统依赖。
    torch.set_num_threads(1)


def dimensions(record: dict[str, Any]) -> tuple[int, int, int]:
    return len(record["nodeFeatures"][0]), len(record["edgeFeatures"][0]), len(record["globalFeatures"])


def denormalize(values: Tensor, normalization: dict[str, Any]) -> Tensor:
    return values * torch.tensor(normalization["std"], dtype=values.dtype) + torch.tensor(normalization["mean"], dtype=values.dtype)


def _rank(values: list[float]) -> list[float]:
    result = [0.0] * len(values)
    for rank, index in enumerate(sorted(range(len(values)), key=lambda item: (values[item], item)), 1):
        result[index] = float(rank)
    return result


def correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    lm, rm = sum(left) / len(left), sum(right) / len(right)
    denominator = math.sqrt(sum((value - lm) ** 2 for value in left) * sum((value - rm) ** 2 for value in right))
    return None if denominator == 0 else sum((a - lm) * (b - rm) for a, b in zip(left, right)) / denominator


def regression_metrics(truth: list[float], prediction: list[float]) -> dict[str, float | None]:
    return {
        "mae": sum(abs(a - b) for a, b in zip(truth, prediction)) / len(truth),
        "rmse": math.sqrt(sum((a - b) ** 2 for a, b in zip(truth, prediction)) / len(truth)),
        "pearson": correlation(truth, prediction),
        "spearman": correlation(_rank(truth), _rank(prediction)),
    }


def predict(model: IdealMotionGNN, data_loader: DataLoader, normalization: dict[str, Any]) -> list[dict[str, Any]]:
    model.eval(); output_rows = []
    with torch.no_grad():
        for batch in data_loader:
            prediction = denormalize(model(batch), normalization)
            for index, row in enumerate(batch.records):
                actual = row["targetsRaw"]; predicted = prediction[index].tolist()
                output_rows.append({
                    "candidateId": row["candidateId"], "taskId": row["taskId"], "taskFamilyId": row["taskFamilyId"],
                    "routeFamilyId": row["routeFamilyId"], "routeLineageId": row["routeLineageId"], "split": row["split"],
                    "actualCenterlineLengthCells": actual[0], "predictedCenterlineLengthCells": predicted[0],
                    "actualIdealMotionTimeSeconds": actual[1], "predictedIdealMotionTimeSeconds": predicted[1],
                    "actualRouteLength": actual[2], "predictedRouteLength": predicted[2],
                    "labelSource": "ideal-motion-v1", "rapierLabelUsed": False, "realityLabelUsed": False, "formalTrainingEligible": False,
                })
    return output_rows


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, actual, predicted in [
        ("centerlineLengthCells", "actualCenterlineLengthCells", "predictedCenterlineLengthCells"),
        ("idealMotionTimeSeconds", "actualIdealMotionTimeSeconds", "predictedIdealMotionTimeSeconds"),
        ("routeLengthAuxiliary", "actualRouteLength", "predictedRouteLength"),
    ]:
        result[name] = regression_metrics([float(row[actual]) for row in rows], [float(row[predicted]) for row in rows])
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["taskId"], []).append(row)
    comparable = [group for group in groups.values() if len(group) > 1]
    rank_values = [correlation(_rank([row["actualCenterlineLengthCells"] for row in group]), _rank([row["predictedCenterlineLengthCells"] for row in group])) for group in comparable]
    finite_ranks = [value for value in rank_values if value is not None]
    result["ranking"] = {"taskCount": len(groups), "comparableTaskCount": len(comparable), "meanTaskSpearman": sum(finite_ranks) / len(finite_ranks) if finite_ranks else None}
    return result

