from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from free_duration_graph_data import (
    FEATURE_SCHEMA_VERSION,
    FreeDurationGraphBatch,
    FreeDurationGraphDataset,
    MessageLayer,
    make_graph_loader,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)


TRAINING_VERSION = "6.2.2-v1"
MODEL_VERSION = "free-duration-development-gnn-v1"
LOSS_VERSION = "free-duration-multitask-loss-v1"
REGRESSION_NAMES = ["effectiveMotionTime", "trajectoryLength", "score"]
DEFAULT_SEEDS = [20260903, 20260904]


@dataclass(frozen=True)
class TrainingConfig:
    hidden_dim: int = 64
    message_passing_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 100
    patience: int = 15
    min_delta: float = 1e-6
    device: str = "cpu"
    torch_threads: int = 1
    capture_weight: float = 1.0
    regression_weight: float = 1.0
    failure_weight: float = 0.25


def set_deterministic_seed(seed: int, threads: int = 1) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, threads))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except ModuleNotFoundError as error:
        # PyTorch 2.13 may import the optional inductor/sympy stack merely to
        # enable this flag. The CPU layers used here are deterministic with a
        # fixed seed and one thread; do not make inference/training depend on
        # that unrelated optional compiler package.
        if error.name != "sympy":
            raise


def stable_hash_file_manifest(paths: Iterable[Path]) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in paths}


def _embedded_hash(record: dict[str, Any]) -> str:
    payload = dict(record)
    payload.pop("sha256", None)
    return sha256_value(payload)


def _check_leakage(records_by_split: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for key in ["taskFamilyId", "routeFamilyId", "routeLineageId"]:
        owners: dict[str, set[str]] = {}
        for split, records in records_by_split.items():
            for record in records:
                owners.setdefault(str(record[key]), set()).add(split)
        for family, splits in owners.items():
            if len(splits) > 1:
                failures.append({"field": key, "family": family, "splits": sorted(splits)})
    return failures


def validate_training_input(input_dir: Path) -> dict[str, Any]:
    input_dir = Path(input_dir)
    required = [
        "train.jsonl", "validation.jsonl", "test.jsonl", "vocabularies.json",
        "feature-schema.json", "train-normalization.json", "conversion-quality-report.json",
    ]
    paths = {name: input_dir / name for name in required}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise ValueError(f"6.2.2输入文件缺失: {missing}")

    records = {split: read_jsonl(paths[f"{split}.jsonl"]) for split in ["train", "validation", "test"]}
    expected_counts = {"train": 135, "validation": 75, "test": 90}
    counts = {split: len(rows) for split, rows in records.items()}
    if counts != expected_counts:
        raise ValueError(f"冻结划分数量不一致: {counts}")

    flat = [record for split in ["train", "validation", "test"] for record in records[split]]
    candidate_ids = [record["candidateId"] for record in flat]
    if len(flat) != 300 or len(set(candidate_ids)) != 300:
        raise ValueError("必须具有300个唯一candidateId")
    for split, rows in records.items():
        if any(record["split"] != split for record in rows):
            raise ValueError(f"{split}文件包含错误split记录")
        if any(record.get("formalTrainingEligible") is not False for record in rows):
            raise ValueError("开发数据资格被错误升级")
    leakage = _check_leakage(records)
    if leakage:
        raise ValueError(f"检测到谱系泄漏: {leakage[:3]}")

    report = json.loads(paths["conversion-quality-report.json"].read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("datasetSha256") != "5388c28313513a9236be9f2afb379811f531e7e8ddc69cd5f373ca4a8b8b71e4":
        raise ValueError("6.2.1质量报告或冻结数据集哈希不一致")
    for split in ["train", "validation", "test"]:
        expected = report["outputHashes"].get(f"{split}.jsonl")
        actual = sha256_file(paths[f"{split}.jsonl"])
        if expected != actual:
            raise ValueError(f"{split}.jsonl哈希与6.2.1报告不一致")

    schema = json.loads(paths["feature-schema.json"].read_text(encoding="utf-8"))
    vocab = json.loads(paths["vocabularies.json"].read_text(encoding="utf-8"))
    normalization = json.loads(paths["train-normalization.json"].read_text(encoding="utf-8"))
    if schema.get("version") != FEATURE_SCHEMA_VERSION or _embedded_hash(schema) != schema.get("sha256"):
        raise ValueError("特征模式版本或内嵌哈希不一致")
    if vocab.get("fitSplit") != "train" or sha256_value(vocab.get("vocabularies")) != vocab.get("sha256"):
        raise ValueError("词表不是train-only或内嵌哈希不一致")
    if normalization.get("fitSplit") != "train" or _embedded_hash(normalization) != normalization.get("sha256"):
        raise ValueError("归一化不是train-only或内嵌哈希不一致")

    train_ids_hash = sha256_value(sorted(record["candidateId"] for record in records["train"]))
    if normalization.get("fitCandidateIdsSha256") != train_ids_hash:
        raise ValueError("归一化拟合集合不是冻结训练集")

    all_values_finite = all(
        math.isfinite(float(value))
        for record in flat
        for matrix in [record["nodeFeatures"], record["edgeFeatures"], [record["globalFeatures"]]]
        for row in matrix
        for value in row
    )
    if not all_values_finite:
        raise ValueError("训练输入含NaN或Infinity")

    return {
        "version": TRAINING_VERSION,
        "inputDirectory": str(input_dir.resolve()),
        "counts": counts,
        "candidateCount": len(flat),
        "candidateIdsSha256": sha256_value(candidate_ids),
        "inputHashes": stable_hash_file_manifest(paths.values()),
        "datasetSha256": report["datasetSha256"],
        "featureSchemaVersion": schema["version"],
        "featureDimensions": report["dimensions"],
        "vocabularySha256": vocab["sha256"],
        "normalizationSha256": normalization["sha256"],
        "normalizationFitSplit": normalization["fitSplit"],
        "leakage": leakage,
        "formalTrainingEligible": False,
        "passed": True,
    }


def move_batch(batch: FreeDurationGraphBatch, device: torch.device) -> FreeDurationGraphBatch:
    tensor_fields = {
        "node_features", "edge_index", "edge_features", "batch_index", "graph_ptr",
        "global_features", "capture_labels", "failure_labels", "regression_raw",
        "regression_normalized", "label_mask",
    }
    values = {name: getattr(batch, name) for name in batch.__dataclass_fields__}
    for name in tensor_fields:
        values[name] = values[name].to(device)
    return FreeDurationGraphBatch(**values)


class DevelopmentFreeDurationGNN(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, failure_classes: int,
                 hidden_dim: int = 64, layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("GNN至少需要两层消息传递")
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([MessageLayer(hidden_dim, edge_dim) for _ in range(layers)])
        self.global_encoder = nn.Linear(global_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.capture_head = nn.Linear(hidden_dim * 2, 1)
        self.regression_head = nn.Linear(hidden_dim * 2, 3)
        self.failure_head = nn.Linear(hidden_dim * 2, failure_classes)

    def forward(self, batch: FreeDurationGraphBatch) -> dict[str, Tensor]:
        nodes = self.dropout(F.relu(self.node_encoder(batch.node_features)))
        for layer in self.layers:
            nodes = self.dropout(layer(nodes, batch.edge_index, batch.edge_features))
        graph_count = batch.global_features.shape[0]
        pooled = torch.zeros((graph_count, nodes.shape[1]), dtype=nodes.dtype, device=nodes.device)
        counts = torch.zeros((graph_count, 1), dtype=nodes.dtype, device=nodes.device)
        pooled.index_add_(0, batch.batch_index, nodes)
        counts.index_add_(0, batch.batch_index, torch.ones((nodes.shape[0], 1), dtype=nodes.dtype, device=nodes.device))
        global_encoded = F.relu(self.global_encoder(batch.global_features))
        representation = self.dropout(torch.cat([pooled / counts.clamp_min(1.0), global_encoded], dim=-1))
        return {
            "captureLogit": self.capture_head(representation).squeeze(-1),
            "regressionNormalized": self.regression_head(representation),
            "failureLogits": self.failure_head(representation),
        }


class GlobalMLPBaseline(nn.Module):
    def __init__(self, global_dim: int, failure_classes: int, hidden_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(global_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.capture_head = nn.Linear(hidden_dim, 1)
        self.regression_head = nn.Linear(hidden_dim, 3)
        self.failure_head = nn.Linear(hidden_dim, failure_classes)

    def forward(self, batch: FreeDurationGraphBatch) -> dict[str, Tensor]:
        representation = self.encoder(batch.global_features)
        return {
            "captureLogit": self.capture_head(representation).squeeze(-1),
            "regressionNormalized": self.regression_head(representation),
            "failureLogits": self.failure_head(representation),
        }


def train_class_weights(train_path: Path, failure_classes: int) -> dict[str, Tensor | dict[str, int]]:
    dataset = FreeDurationGraphDataset(train_path)
    positives = sum(int(sample.capture_label.item()) for sample in dataset)
    negatives = len(dataset) - positives
    capture_pos_weight = math.sqrt(negatives / max(1, positives))
    failure_counts = [0] * failure_classes
    for sample in dataset:
        failure_counts[int(sample.failure_label)] += 1
    present_weights = [math.sqrt(len(dataset) / count) for count in failure_counts if count > 0]
    mean_weight = statistics.fmean(present_weights)
    failure_weights = [math.sqrt(len(dataset) / count) / mean_weight if count else 0.0 for count in failure_counts]
    return {
        "capturePosWeight": torch.tensor(capture_pos_weight, dtype=torch.float32),
        "failureWeights": torch.tensor(failure_weights, dtype=torch.float32),
        "captureCounts": {"positive": positives, "negative": negatives},
        "failureCounts": {str(index): count for index, count in enumerate(failure_counts)},
    }


def masked_multitask_loss(outputs: dict[str, Tensor], batch: FreeDurationGraphBatch,
                          class_weights: dict[str, Tensor | dict[str, int]], config: TrainingConfig) -> tuple[Tensor, dict[str, float]]:
    zero = outputs["captureLogit"].sum() * 0.0
    capture_mask = batch.label_mask[:, 0]
    failure_mask = batch.label_mask[:, 1]
    regression_mask = batch.label_mask[:, 2:5]
    capture = zero if not capture_mask.any() else F.binary_cross_entropy_with_logits(
        outputs["captureLogit"][capture_mask], batch.capture_labels[capture_mask],
        pos_weight=class_weights["capturePosWeight"].to(outputs["captureLogit"].device),
    )
    regression_parts: list[Tensor] = []
    for index in range(3):
        mask = regression_mask[:, index]
        regression_parts.append(zero if not mask.any() else F.mse_loss(
            outputs["regressionNormalized"][mask, index], batch.regression_normalized[mask, index]
        ))
    regression = torch.stack(regression_parts).mean()
    failure = zero if not failure_mask.any() else F.cross_entropy(
        outputs["failureLogits"][failure_mask], batch.failure_labels[failure_mask],
        weight=class_weights["failureWeights"].to(outputs["failureLogits"].device),
    )
    total = config.capture_weight * capture + config.regression_weight * regression + config.failure_weight * failure
    names = ["effectiveMotionTime", "trajectoryLength", "score"]
    values = {
        "capture": float(capture.detach()), "failure": float(failure.detach()),
        **{f"regression.{name}": float(loss.detach()) for name, loss in zip(names, regression_parts)},
        "regression.mean": float(regression.detach()), "total": float(total.detach()),
    }
    return total, values


def _mean_losses(losses: list[dict[str, float]]) -> dict[str, float]:
    return {key: statistics.fmean(item[key] for item in losses) for key in losses[0]}


def run_epoch(model: nn.Module, loader: Any, device: torch.device, class_weights: dict[str, Any],
              config: TrainingConfig, optimizer: torch.optim.Optimizer | None = None) -> tuple[dict[str, float], bool]:
    training = optimizer is not None
    model.train(training)
    losses: list[dict[str, float]] = []
    finite_gradients = True
    for batch in loader:
        batch = move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            outputs = model(batch)
            loss, parts = masked_multitask_loss(outputs, batch, class_weights, config)
        if not torch.isfinite(loss):
            raise RuntimeError("训练损失出现NaN或Infinity")
        if training:
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            finite_gradients = finite_gradients and bool(gradients) and all(torch.isfinite(gradient).all().item() for gradient in gradients)
            if not finite_gradients:
                raise RuntimeError("训练梯度出现NaN或Infinity")
            optimizer.step()
        losses.append(parts)
    return _mean_losses(losses), finite_gradients


def _average_ranks(values: list[float]) -> list[float]:
    pairs = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][1] == pairs[index][1]:
            end += 1
        rank = (index + end - 1) / 2.0 + 1.0
        for offset in range(index, end):
            ranks[pairs[offset][0]] = rank
        index = end
    return ranks


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_mean, right_mean = statistics.fmean(left), statistics.fmean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(sum((a - left_mean) ** 2 for a in left) * sum((b - right_mean) ** 2 for b in right))
    return None if denominator == 0 else numerator / denominator


def binary_metrics(truth: list[int], probability: list[float]) -> dict[str, Any]:
    predicted = [int(value >= 0.5) for value in probability]
    tp = sum(a == 1 and b == 1 for a, b in zip(truth, predicted))
    tn = sum(a == 0 and b == 0 for a, b in zip(truth, predicted))
    fp = sum(a == 0 and b == 1 for a, b in zip(truth, predicted))
    fn = sum(a == 1 and b == 0 for a, b in zip(truth, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    positives = sum(truth)
    negatives = len(truth) - positives
    roc_auc: float | None = None
    pr_auc: float | None = None
    if positives and negatives:
        ranks = _average_ranks(probability)
        roc_auc = (sum(rank for rank, label in zip(ranks, truth) if label == 1) - positives * (positives + 1) / 2) / (positives * negatives)
        ordered = sorted(zip(probability, truth), reverse=True)
        hits = 0
        precisions: list[float] = []
        for index, (_, label) in enumerate(ordered, 1):
            if label == 1:
                hits += 1
                precisions.append(hits / index)
        pr_auc = statistics.fmean(precisions)
    return {
        "sampleCount": len(truth), "positiveCount": positives, "negativeCount": negatives,
        "accuracy": (tp + tn) / len(truth) if truth else 0.0,
        "balancedAccuracy": (recall + specificity) / 2 if positives and negatives else None,
        "precision": precision, "recall": recall, "f1": f1, "rocAuc": roc_auc, "prAuc": pr_auc,
        "confusionMatrix": [[tn, fp], [fn, tp]],
    }


def regression_metrics(truth: list[float], predicted: list[float]) -> dict[str, Any]:
    errors = [estimate - actual for actual, estimate in zip(truth, predicted)]
    mean = statistics.fmean(truth)
    total_variance = sum((value - mean) ** 2 for value in truth)
    squared_error = sum(error ** 2 for error in errors)
    return {
        "sampleCount": len(truth),
        "mae": statistics.fmean(abs(error) for error in errors),
        "rmse": math.sqrt(statistics.fmean(error ** 2 for error in errors)),
        "r2": None if total_variance == 0 else 1.0 - squared_error / total_variance,
        "spearman": _pearson(_average_ranks(truth), _average_ranks(predicted)),
    }


def multiclass_metrics(truth: list[int], predicted: list[int], class_names: list[str]) -> dict[str, Any]:
    count = len(class_names)
    matrix = [[0] * count for _ in range(count)]
    for actual, estimate in zip(truth, predicted):
        matrix[actual][estimate] += 1
    per_class: dict[str, Any] = {}
    f1_values: list[float] = []
    for index, name in enumerate(class_names):
        tp = matrix[index][index]
        support = sum(matrix[index])
        fp = sum(matrix[row][index] for row in range(count) if row != index)
        fn = support - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        reliable = support >= 5
        per_class[name] = {"support": support, "precision": precision, "recall": recall, "f1": f1, "reliable": reliable}
        if support:
            f1_values.append(f1)
    return {
        "sampleCount": len(truth),
        "accuracy": sum(matrix[index][index] for index in range(count)) / len(truth) if truth else 0.0,
        "macroF1PresentClasses": statistics.fmean(f1_values) if f1_values else 0.0,
        "perClass": per_class,
        "confusionMatrix": matrix,
    }


def _denormalize(values: Tensor, normalization: dict[str, Any]) -> Tensor:
    means = torch.tensor(normalization["labels"]["mean"], dtype=values.dtype, device=values.device)
    stds = torch.tensor(normalization["labels"]["std"], dtype=values.dtype, device=values.device)
    return values * stds + means


def predict(model: nn.Module, loader: Any, device: torch.device, normalization: dict[str, Any],
            metadata: dict[str, dict[str, Any]], failure_names: list[str]) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for original_batch in loader:
            batch = move_batch(original_batch, device)
            outputs = model(batch)
            probabilities = torch.sigmoid(outputs["captureLogit"])
            regression = _denormalize(outputs["regressionNormalized"], normalization)
            failure_predictions = outputs["failureLogits"].argmax(dim=1)
            if not all(torch.isfinite(value).all().item() for value in [probabilities, regression, outputs["failureLogits"]]):
                raise RuntimeError("模型预测出现NaN或Infinity")
            for index, candidate_id in enumerate(original_batch.candidate_ids):
                source = metadata[candidate_id]
                actual_regression = original_batch.regression_raw[index].tolist()
                predicted_regression = regression[index].cpu().tolist()
                actual_failure_index = int(original_batch.failure_labels[index])
                predicted_failure_index = int(failure_predictions[index].cpu())
                actual_capture = int(original_batch.capture_labels[index])
                probability = float(probabilities[index].cpu())
                rows.append({
                    "candidateId": candidate_id, "taskId": source["taskId"],
                    "taskFamilyId": source["taskFamilyId"], "routeFamilyId": source["routeFamilyId"],
                    "routeLineageId": source["routeLineageId"], "split": source["split"],
                    "capture": {"actual": actual_capture, "probability": probability, "predicted": int(probability >= 0.5), "correct": int(probability >= 0.5) == actual_capture},
                    "regression": {
                        name: {"actual": actual_regression[offset], "predicted": predicted_regression[offset], "absoluteError": abs(predicted_regression[offset] - actual_regression[offset])}
                        for offset, name in enumerate(REGRESSION_NAMES)
                    },
                    "failureType": {
                        "actualIndex": actual_failure_index, "actual": failure_names[actual_failure_index],
                        "predictedIndex": predicted_failure_index, "predicted": failure_names[predicted_failure_index],
                        "correct": predicted_failure_index == actual_failure_index,
                    },
                    "labelMask": source["labelMask"], "formalTrainingEligible": False,
                })
    return rows


def metrics_from_predictions(rows: list[dict[str, Any]], failure_names: list[str]) -> dict[str, Any]:
    capture = binary_metrics([row["capture"]["actual"] for row in rows], [row["capture"]["probability"] for row in rows])
    regression = {
        name: regression_metrics(
            [row["regression"][name]["actual"] for row in rows],
            [row["regression"][name]["predicted"] for row in rows],
        ) for name in REGRESSION_NAMES
    }
    failure = multiclass_metrics(
        [row["failureType"]["actualIndex"] for row in rows],
        [row["failureType"]["predictedIndex"] for row in rows], failure_names,
    )
    return {"capture": capture, "regression": regression, "failureType": failure}


def _checkpoint_payload(model: nn.Module, config: TrainingConfig, seed: int, best_epoch: int,
                        input_manifest: dict[str, Any], model_kind: str) -> dict[str, Any]:
    return {
        "trainingVersion": TRAINING_VERSION, "modelVersion": MODEL_VERSION, "modelKind": model_kind,
        "stateDict": model.state_dict(), "config": asdict(config), "seed": seed, "bestEpoch": best_epoch,
        "featureSchemaVersion": input_manifest["featureSchemaVersion"],
        "vocabularySha256": input_manifest["vocabularySha256"],
        "normalizationSha256": input_manifest["normalizationSha256"],
        "datasetSha256": input_manifest["datasetSha256"],
        "geometryVersion": "5.4.3-v4-full-static-port-calibration", "physicsVersion": "phase5-baseline-pre-reality-calibration",
        "objectiveVersion": "effective-motion-v1", "formalTrainingEligible": False,
    }


def train_one_seed(input_dir: Path, output_dir: Path, seed: int, config: TrainingConfig,
                   input_manifest: dict[str, Any], model_kind: str = "gnn", save_outputs: bool = True) -> dict[str, Any]:
    set_deterministic_seed(seed, config.torch_threads)
    device = torch.device(config.device)
    schema = json.loads((input_dir / "feature-schema.json").read_text(encoding="utf-8"))
    vocab_record = json.loads((input_dir / "vocabularies.json").read_text(encoding="utf-8"))
    vocab = vocab_record["vocabularies"]
    failure_names = [name for name, _ in sorted(vocab["failureType"].items(), key=lambda item: item[1])]
    normalization = json.loads((input_dir / "train-normalization.json").read_text(encoding="utf-8"))
    metadata = {record["candidateId"]: record for split in ["train", "validation", "test"] for record in read_jsonl(input_dir / f"{split}.jsonl")}
    class_weights = train_class_weights(input_dir / "train.jsonl", len(failure_names))
    if model_kind == "gnn":
        model: nn.Module = DevelopmentFreeDurationGNN(
            schema["node"]["dimension"], schema["edge"]["dimension"], schema["global"]["dimension"],
            len(failure_names), config.hidden_dim, config.message_passing_layers, config.dropout,
        )
    elif model_kind == "global-mlp":
        model = GlobalMLPBaseline(schema["global"]["dimension"], len(failure_names), 32, config.dropout)
    else:
        raise ValueError(f"未知模型类型: {model_kind}")
    model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_loader = make_graph_loader(input_dir / "train.jsonl", config.batch_size, "train", seed)
    validation_loader = make_graph_loader(input_dir / "validation.jsonl", config.batch_size, "validation", seed)

    history: list[dict[str, Any]] = []
    best_loss = math.inf
    best_epoch = 0
    best_payload: dict[str, Any] | None = None
    epochs_without_improvement = 0
    gradients_finite = True
    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        train_losses, finite = run_epoch(model, train_loader, device, class_weights, config, optimizer)
        validation_losses, _ = run_epoch(model, validation_loader, device, class_weights, config)
        gradients_finite = gradients_finite and finite
        record = {
            "epoch": epoch, "train": train_losses, "validation": validation_losses,
            "learningRate": optimizer.param_groups[0]["lr"], "epochSeconds": time.perf_counter() - started,
        }
        history.append(record)
        current = validation_losses["total"]
        if current < best_loss - config.min_delta:
            best_loss, best_epoch = current, epoch
            best_payload = _checkpoint_payload(model, config, seed, best_epoch, input_manifest, model_kind)
            best_payload["stateDict"] = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.patience:
            break
    if best_payload is None:
        raise RuntimeError("没有产生可保存的最佳模型")

    seed_dir = output_dir / f"seed-{seed}" if model_kind == "gnn" else output_dir / "baseline-global-mlp"
    checkpoint_path = seed_dir / "best-model.pt"
    if save_outputs:
        seed_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(seed_dir / "history.jsonl", history)
        torch.save(best_payload, checkpoint_path)

    persisted_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if save_outputs else best_payload
    model.load_state_dict(persisted_payload["stateDict"])
    model.eval()
    validation_rows = predict(model, validation_loader, device, normalization, metadata, failure_names)
    validation_metrics = metrics_from_predictions(validation_rows, failure_names)
    test_loader = make_graph_loader(input_dir / "test.jsonl", config.batch_size, "test", seed)
    test_rows = predict(model, test_loader, device, normalization, metadata, failure_names)
    test_metrics = metrics_from_predictions(test_rows, failure_names)

    reloaded = DevelopmentFreeDurationGNN(
        schema["node"]["dimension"], schema["edge"]["dimension"], schema["global"]["dimension"],
        len(failure_names), config.hidden_dim, config.message_passing_layers, config.dropout,
    ) if model_kind == "gnn" else GlobalMLPBaseline(schema["global"]["dimension"], len(failure_names), 32, config.dropout)
    reloaded.load_state_dict(persisted_payload["stateDict"])
    reloaded.to(device).eval()
    reload_rows = predict(reloaded, make_graph_loader(input_dir / "validation.jsonl", config.batch_size, "validation", seed), device, normalization, metadata, failure_names)
    reload_identical = sha256_value(validation_rows) == sha256_value(reload_rows)
    if not reload_identical:
        raise RuntimeError("最佳模型重新加载前后预测不一致")

    summary = {
        "trainingVersion": TRAINING_VERSION, "modelKind": model_kind, "seed": seed,
        "epochsRun": len(history), "bestEpoch": best_epoch, "bestValidationLoss": best_loss,
        "stopReason": "early-stopping-patience" if len(history) < config.max_epochs else "maximum-epochs",
        "lossProgress": {
            "firstTrain": history[0]["train"]["total"], "firstValidation": history[0]["validation"]["total"],
            "trainAtBest": history[best_epoch - 1]["train"]["total"], "validationAtBest": history[best_epoch - 1]["validation"]["total"],
            "finalTrain": history[-1]["train"]["total"], "finalValidation": history[-1]["validation"]["total"],
        },
        "overfittingSignal": history[-1]["train"]["total"] < history[best_epoch - 1]["train"]["total"] and history[-1]["validation"]["total"] > best_loss,
        "parameterCount": parameter_count, "gradientsFinite": gradients_finite,
        "outputsFinite": True, "reloadPredictionsIdentical": reload_identical,
        "testEvaluationCount": 1, "testUsedForSelection": False,
        "validationMetrics": validation_metrics, "testMetrics": test_metrics,
        "formalTrainingEligible": False,
    }
    if save_outputs:
        write_json(seed_dir / "validation-metrics.json", validation_metrics)
        write_json(seed_dir / "test-metrics.json", test_metrics)
        write_jsonl(seed_dir / "predictions.jsonl", validation_rows + test_rows)
        write_json(seed_dir / "confusion-matrices.json", {
            "validation": {"capture": validation_metrics["capture"]["confusionMatrix"], "failureType": validation_metrics["failureType"]["confusionMatrix"]},
            "test": {"capture": test_metrics["capture"]["confusionMatrix"], "failureType": test_metrics["failureType"]["confusionMatrix"]},
        })
        write_json(seed_dir / "training-summary.json", summary)
    return summary


def constant_baselines(input_dir: Path) -> dict[str, Any]:
    train = read_jsonl(input_dir / "train.jsonl")
    validation = read_jsonl(input_dir / "validation.jsonl")
    test = read_jsonl(input_dir / "test.jsonl")
    majority = int(sum(row["labels"]["captureLabel"] for row in train) >= len(train) / 2)
    means = {name: statistics.fmean(row["labels"]["regressionRaw"][name] for row in train) for name in REGRESSION_NAMES}
    failure_counts: dict[int, int] = {}
    for row in train:
        label = int(row["labels"]["failureType"])
        failure_counts[label] = failure_counts.get(label, 0) + 1
    failure_majority = max(failure_counts, key=failure_counts.get)

    def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        capture_truth = [int(row["labels"]["captureLabel"]) for row in rows]
        regression = {name: regression_metrics([row["labels"]["regressionRaw"][name] for row in rows], [means[name]] * len(rows)) for name in REGRESSION_NAMES}
        failure_truth = [int(row["labels"]["failureType"]) for row in rows]
        class_count = max(max(failure_truth), max(failure_counts)) + 1
        return {
            "capture": binary_metrics(capture_truth, [float(majority)] * len(rows)),
            "regression": regression,
            "failureType": multiclass_metrics(failure_truth, [failure_majority] * len(rows), [str(index) for index in range(class_count)]),
        }
    return {
        "fitSplit": "train", "majorityCapture": majority, "regressionTrainMeans": means,
        "failureMajorityIndex": failure_majority, "validation": evaluate(validation), "test": evaluate(test),
        "testUsedForFitting": False, "formalTrainingEligible": False,
    }


def _metric_summary(result: dict[str, Any]) -> dict[str, float | None]:
    test = result["testMetrics"]
    return {
        "captureF1": test["capture"]["f1"], "captureRocAuc": test["capture"]["rocAuc"],
        "effectiveMotionTimeMae": test["regression"]["effectiveMotionTime"]["mae"],
        "trajectoryLengthMae": test["regression"]["trajectoryLength"]["mae"],
        "scoreMae": test["regression"]["score"]["mae"],
        "failureMacroF1": test["failureType"]["macroF1PresentClasses"],
    }


def _mean_and_range(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values), "range": max(values) - min(values)}


def write_predictions_csv(output_dir: Path, seed: int) -> None:
    rows = read_jsonl(output_dir / f"seed-{seed}" / "predictions.jsonl")
    path = output_dir / f"seed-{seed}" / "predictions.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidateId", "split", "captureActual", "captureProbability", "capturePredicted", "effectiveActual", "effectivePredicted", "trajectoryActual", "trajectoryPredicted", "scoreActual", "scorePredicted", "failureActual", "failurePredicted"])
        for row in rows:
            writer.writerow([
                row["candidateId"], row["split"], row["capture"]["actual"], row["capture"]["probability"], row["capture"]["predicted"],
                row["regression"]["effectiveMotionTime"]["actual"], row["regression"]["effectiveMotionTime"]["predicted"],
                row["regression"]["trajectoryLength"]["actual"], row["regression"]["trajectoryLength"]["predicted"],
                row["regression"]["score"]["actual"], row["regression"]["score"]["predicted"],
                row["failureType"]["actual"], row["failureType"]["predicted"],
            ])


def write_static_report(output_dir: Path, comparison: dict[str, Any], seed_results: list[dict[str, Any]]) -> None:
    rows = []
    charts = []
    for result in seed_results:
        summary = _metric_summary(result)
        rows.append("<tr>" + "".join(f"<td>{value:.4f}</td>" if isinstance(value, float) else f"<td>{value}</td>" for value in [result["seed"], result["bestEpoch"], summary["captureF1"], summary["captureRocAuc"], summary["effectiveMotionTimeMae"], summary["trajectoryLengthMae"], summary["scoreMae"], summary["failureMacroF1"]]) + "</tr>")
        history = read_jsonl(output_dir / f"seed-{result['seed']}" / "history.jsonl")
        values = [entry["train"]["total"] for entry in history] + [entry["validation"]["total"] for entry in history]
        low, high = min(values), max(values)
        def points(key: str) -> str:
            return " ".join(
                f"{30 + index * 640 / max(1, len(history) - 1):.1f},{20 + (high - entry[key]['total']) * 190 / max(1e-9, high - low):.1f}"
                for index, entry in enumerate(history)
            )
        charts.append(f"<h3>种子 {result['seed']}（最佳epoch {result['bestEpoch']}）</h3><svg viewBox='0 0 700 240' role='img' aria-label='训练和验证损失曲线'><rect x='30' y='20' width='640' height='190' fill='#fafafa' stroke='#bbb'/><polyline fill='none' stroke='#1677ff' stroke-width='3' points='{points('train')}'/><polyline fill='none' stroke='#e8590c' stroke-width='3' points='{points('validation')}'/><text x='35' y='232' fill='#1677ff'>train</text><text x='100' y='232' fill='#e8590c'>validation</text></svg>")
    primary_predictions = [row for row in read_jsonl(output_dir / "seed-20260903" / "predictions.jsonl") if row["split"] == "test"]
    largest_errors = sorted(primary_predictions, key=lambda row: row["regression"]["effectiveMotionTime"]["absoluteError"], reverse=True)[:10]
    error_rows = "".join(f"<tr><td>{row['candidateId']}</td><td>{row['capture']['actual']}</td><td>{row['capture']['probability']:.4f}</td><td>{row['regression']['effectiveMotionTime']['actual']:.4f}</td><td>{row['regression']['effectiveMotionTime']['predicted']:.4f}</td><td>{row['regression']['effectiveMotionTime']['absoluteError']:.4f}</td></tr>" for row in largest_errors)
    primary = next(result for result in seed_results if result["seed"] == 20260903)
    html = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>阶段6.2.2训练报告</title>
<style>body{{font-family:Arial,'Microsoft YaHei';margin:32px;max-width:1100px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #bbb;padding:8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}.warning{{background:#fff3cd;padding:12px}}svg{{width:100%;max-width:700px}}</style>
<h1>阶段6.2.2 最小GNN训练报告</h1><p class='warning'>开发模型，不能作为论文正式结果。formalTrainingEligible=false。</p>
<p>固定数据：train 135 / validation 75 / test 90。test未参与早停、调参或模型选择。</p>
<table><thead><tr><th>种子</th><th>最佳epoch</th><th>Capture F1</th><th>ROC-AUC</th><th>时间MAE</th><th>轨迹MAE</th><th>Score MAE</th><th>失败Macro-F1</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>训练与验证总损失</h2>{''.join(charts)}
<h2>主种子混淆矩阵</h2><pre>{json.dumps({'capture': primary['testMetrics']['capture']['confusionMatrix'], 'failureType': primary['testMetrics']['failureType']['confusionMatrix']}, ensure_ascii=False, indent=2)}</pre>
<h2>有效运动时间误差最大的10个测试候选</h2><table><thead><tr><th>candidateId</th><th>捕获真值</th><th>捕获概率</th><th>时间真值</th><th>时间预测</th><th>绝对误差</th></tr></thead><tbody>{error_rows}</tbody></table>
<h2>基线比较</h2><pre>{json.dumps(comparison, ensure_ascii=False, indent=2)}</pre></html>"""
    (output_dir / "training-report.html").write_text(html, encoding="utf-8")


def run_training_pipeline(input_dir: Path, output_dir: Path, config: TrainingConfig | None = None,
                          seeds: list[int] | None = None) -> dict[str, Any]:
    config = config or TrainingConfig()
    seeds = seeds or list(DEFAULT_SEEDS)
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_manifest = validate_training_input(input_dir)
    write_json(output_dir / "training-config.json", {"version": TRAINING_VERSION, "modelVersion": MODEL_VERSION, "lossVersion": LOSS_VERSION, "config": asdict(config), "seeds": seeds, "primarySeed": 20260903, "formalTrainingEligible": False})
    write_json(output_dir / "input-manifest.json", input_manifest)

    seed_results = [train_one_seed(input_dir, output_dir, seed, config, input_manifest) for seed in seeds]
    for seed in seeds:
        write_predictions_csv(output_dir, seed)
    constants = constant_baselines(input_dir)
    mlp_config = TrainingConfig(**{**asdict(config), "max_epochs": min(config.max_epochs, 60), "patience": min(config.patience, 10)})
    mlp = train_one_seed(input_dir, output_dir, 20260903, mlp_config, input_manifest, model_kind="global-mlp")
    baselines = {"constant": constants, "globalMlp": mlp}
    write_json(output_dir / "baseline-metrics.json", baselines)

    primary = next(result for result in seed_results if result["seed"] == 20260903)
    primary_metrics = _metric_summary(primary)
    mlp_metrics = _metric_summary(mlp)
    constant_test = constants["test"]
    comparison = {
        "primarySeed": 20260903,
        "gnn": primary_metrics,
        "globalMlp": mlp_metrics,
        "constant": {
            "captureF1": constant_test["capture"]["f1"],
            "effectiveMotionTimeMae": constant_test["regression"]["effectiveMotionTime"]["mae"],
            "trajectoryLengthMae": constant_test["regression"]["trajectoryLength"]["mae"],
            "scoreMae": constant_test["regression"]["score"]["mae"],
        },
        "gnnBeatsConstant": {
            "captureF1": primary_metrics["captureF1"] > constant_test["capture"]["f1"],
            **{name: primary_metrics[f"{name}Mae"] < constant_test["regression"][name]["mae"] for name in REGRESSION_NAMES},
        },
        "gnnBeatsGlobalMlp": {
            "captureF1": primary_metrics["captureF1"] > mlp_metrics["captureF1"],
            **{name: primary_metrics[f"{name}Mae"] < mlp_metrics[f"{name}Mae"] for name in REGRESSION_NAMES},
        },
        "selectionPolicy": "validation-total-loss-only",
        "testUsedForSelection": False,
    }
    write_json(output_dir / "comparison-report.json", comparison)

    summaries = [_metric_summary(result) for result in seed_results]
    primary_repeat = train_one_seed(input_dir, output_dir, 20260903, config, input_manifest, save_outputs=False)
    reproducibility_fields = ["epochsRun", "bestEpoch", "bestValidationLoss", "validationMetrics", "testMetrics"]
    same_seed_identical = sha256_value({key: primary[key] for key in reproducibility_fields}) == sha256_value({key: primary_repeat[key] for key in reproducibility_fields})
    reproducibility = {
        "seeds": seeds, "runCount": len(seed_results), "sampleSizeWarning": "仅2个种子，不作为论文正式统计",
        "metrics": {key: _mean_and_range([float(summary[key]) for summary in summaries if summary[key] is not None]) for key in summaries[0]},
        "deterministicAlgorithms": True, "primarySeedChosenBeforeTest": True,
        "sameSeedRecheck": {"seed": 20260903, "identical": same_seed_identical, "comparedFields": reproducibility_fields},
    }
    write_json(output_dir / "reproducibility-report.json", reproducibility)
    write_static_report(output_dir, comparison, seed_results)

    expected_test_ids = {record["candidateId"] for record in read_jsonl(input_dir / "test.jsonl")}
    prediction_gates = []
    for seed in seeds:
        predictions = read_jsonl(output_dir / f"seed-{seed}" / "predictions.jsonl")
        test_predictions = [row for row in predictions if row["split"] == "test"]
        prediction_gates.append(len(test_predictions) == 90 and {row["candidateId"] for row in test_predictions} == expected_test_ids and len({row["candidateId"] for row in test_predictions}) == 90)
    required_outputs = [
        "training-config.json", "input-manifest.json", "baseline-metrics.json", "comparison-report.json",
        "reproducibility-report.json", "training-report.html",
        *[f"seed-{seed}/history.jsonl" for seed in seeds],
        *[f"seed-{seed}/best-model.pt" for seed in seeds],
        *[f"seed-{seed}/validation-metrics.json" for seed in seeds],
        *[f"seed-{seed}/test-metrics.json" for seed in seeds],
        *[f"seed-{seed}/predictions.jsonl" for seed in seeds],
    ]
    gates = {
        "inputManifestPassed": input_manifest["passed"], "frozenSplitPreserved": input_manifest["counts"] == {"train": 135, "validation": 75, "test": 90},
        "noLineageLeakage": not input_manifest["leakage"], "trainOnlyPreprocessing": input_manifest["normalizationFitSplit"] == "train",
        "testNotUsedForSelection": all(not result["testUsedForSelection"] for result in seed_results),
        "lossesAndGradientsFinite": all(result["gradientsFinite"] and result["outputsFinite"] for result in seed_results),
        "bestWeightsReloadable": all(result["reloadPredictionsIdentical"] for result in seed_results),
        "sameSeedReproducible": same_seed_identical,
        "testPredictionsCompleteAndUnique": all(prediction_gates), "failedSamplesPreserved": input_manifest["candidateCount"] == 300,
        "developmentOnly": all(result["formalTrainingEligible"] is False for result in seed_results),
        "outputsComplete": all((output_dir / name).is_file() for name in required_outputs),
    }
    quality = {
        "version": TRAINING_VERSION, "gates": gates, "passed": all(gates.values()),
        "seedSummaries": seed_results, "comparison": comparison, "formalTrainingEligible": False,
    }
    write_json(output_dir / "training-quality-report.json", quality)
    return quality
