from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


VERSION = "6.3.5-B-v1"
SCHEMA_VERSION = "long-route-graph-v4"
EXPECTED_SOURCE_VERSION = "6.3.5-A-v1"
EXPECTED_DATASET_SHA256 = "c6961ea384a2dca88c970fa6dae887d45867679d49dab67a4ca06c87ea432937"
EXPECTED_SPLIT_SHA256 = "832cbc471cf6667068551f99699d4337c4867438405d4a42316a022bad8df3d0"
EXPECTED_COUNTS = {"train-v4": 630, "validation-v4": 135, "test-v4": 135}
MODELS = ["<UNK>", "1.glb", "2.glb", "5.glb", "6.glb", "MK.glb"]
CONNECTIONS = ["<UNK>", "contact", "capture"]
SOURCES = ["<UNK>", "deterministic-strict-enumeration"]
INVENTORY_PROFILES = ["<UNK>", "straight-heavy", "left-heavy", "right-heavy", "balanced-turns", "turn-heavy", "tight", "redundant"]
ROUTE_TYPES = ["<UNK>", "pure-straight", "single-left", "single-right", "straight-turn-mixed", "consecutive-same-turn", "alternating-turns", "multi-turn", "immediate-first-turn", "late-first-turn"]
FAILURES = ["<UNK>", "none", "fell-out", "out-of-bounds", "wrong-order", "stalled", "missed-capture", "timeout", "glb-load-failure", "rapier-init-failure", "execution-error", "context-mismatch", "not-run"]
INVENTORY_MODELS = ["1.glb", "2.glb", "5.glb", "6.glb", "MK.glb"]


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_value(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
    return rows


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


def direction(value: Any) -> list[float]:
    index = int(value) if value is not None and 0 <= int(value) <= 3 else 4
    result = [0.0] * 5
    result[index] = 1.0
    return result


def _split_leakage(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    leaks = []
    for field in ["taskFamilyId", "routeFamilyId", "routeLineageId"]:
        owners: dict[str, set[str]] = defaultdict(set)
        for candidate in candidates:
            owners[str(candidate[field])].add(str(candidate["split"]))
        leaks.extend({"field": field, "value": value, "splits": sorted(splits)} for value, splits in owners.items() if len(splits) > 1)
    return leaks


def validate_source(input_dir: Path) -> dict[str, Any]:
    required = ["complete-candidates.jsonl", "physical-results.jsonl", "route-prefixes.jsonl", "dataset-split-v4.json", "frozen-test-v4.json", "quality-report.json", "output-manifest.json"]
    missing = [name for name in required if not (input_dir / name).is_file()]
    if missing:
        raise ValueError(f"6.3.5-A冻结输入缺失: {missing}")
    candidates = read_jsonl(input_dir / required[0])
    physical = read_jsonl(input_dir / required[1])
    prefixes = read_jsonl(input_dir / required[2])
    split = read_json(input_dir / required[3])
    frozen_test = read_json(input_dir / required[4])
    quality = read_json(input_dir / required[5])
    manifest = read_json(input_dir / required[6])
    candidate_ids = [str(row["candidateId"]) for row in candidates]
    physical_ids = [str(row["candidateId"]) for row in physical]
    if manifest.get("version") != EXPECTED_SOURCE_VERSION or manifest.get("datasetSha256") != EXPECTED_DATASET_SHA256:
        raise ValueError("6.3.5-A数据版本或数据集SHA-256不一致")
    hash_mismatches = [name for name, meta in manifest.get("files", {}).items()
                       if not (input_dir / name).is_file() or sha256_file(input_dir / name) != meta.get("sha256")]
    if hash_mismatches:
        raise ValueError(f"6.3.5-A输出清单SHA-256不一致: {hash_mismatches}")
    if sha256_file(input_dir / "dataset-split-v4.json") != EXPECTED_SPLIT_SHA256 or split.get("counts") != EXPECTED_COUNTS:
        raise ValueError("冻结dataset-split-v4数量或SHA-256不一致")
    if len(candidates) != 900 or len(set(candidate_ids)) != 900 or len(physical) != 900 or set(candidate_ids) != set(physical_ids):
        raise ValueError("900条候选与物理结果未一一对应")
    if len(physical_ids) != len(set(physical_ids)) or any(row.get("runStatus") != "completed" or int(row.get("trialIndex", -1)) != 0 for row in physical):
        raise ValueError("每个候选必须恰有一次completed真实Rapier结果")
    if len(prefixes) != 9000 or any(not row.get("prefixLabelMask") for row in prefixes):
        raise ValueError("9000条前缀没有全部获得真实观察标签")
    if quality.get("physicalComplete") is not True or quality.get("passed") is not True or quality.get("physical", {}).get("notRun") != 0 or quality.get("physical", {}).get("executionErrors") != 0:
        raise ValueError("6.3.3-A-B质量门禁未通过")
    assignments = split["assignment"]
    for candidate in candidates:
        assigned = assignments.get(candidate["candidateId"])
        if assigned not in EXPECTED_COUNTS:
            raise ValueError(f"候选{candidate['candidateId']}没有冻结划分")
        candidate["split"] = assigned
        if candidate.get("formalTrainingEligible") is not False:
            raise ValueError("开发数据资格被错误升级")
    candidate_by_id = {row["candidateId"]: row for row in candidates}
    for prefix in prefixes:
        parent = candidate_by_id.get(prefix.get("parentCandidateId"))
        if parent is None or prefix.get("split") != parent.get("split") or prefix.get("routeLineageId") != parent.get("routeLineageId"):
            raise ValueError(f"前缀{prefix.get('prefixId')}没有继承父路线划分或谱系")
    leaks = _split_leakage(candidates)
    if leaks:
        raise ValueError(f"检测到冻结划分谱系泄漏: {leaks[:3]}")
    if frozen_test.get("metricsComputed") or frozen_test.get("predictionsGenerated"):
        raise ValueError("test-v4冻结记录已被污染")
    return {
        "required": required, "candidates": candidates, "physical": physical, "prefixes": prefixes,
        "split": split, "quality": quality, "manifest": manifest, "frozenTest": frozen_test,
        "sourceHashes": {name: sha256_file(input_dir / name) for name in required}, "leakage": leaks,
    }


def schema(mode_vocab: list[str]) -> dict[str, Any]:
    model = [f"model::{x}" for x in MODELS]
    modes = [f"mode::{x}" for x in mode_vocab]
    numeric = [
        "position.col", "position.row", "position.layer", "relative.col", "relative.row", "relative.layer",
        "relativeTerminal.col", "relativeTerminal.row", "relativeTerminal.layer",
        "rotation.sin", "rotation.cos", "inputHeight", "outputHeight", "inputHeightPresent", "outputHeightPresent",
        "isStart", "isTerminal", "isTurn", "turnDirection", "sequenceIndex", "sequencePositionNormalized",
        "consecutiveTurnCount", "cumulativeTurnCount", "distanceFromFirstTurn", "prefixLength",
        *[f"remaining.{name}" for name in INVENTORY_MODELS], *[f"used.{name}" for name in INVENTORY_MODELS],
    ]
    node_names = model + modes + [f"previous::{x}" for x in MODELS] + [f"next::{x}" for x in MODELS] + numeric + [f"inputDirection::{x}" for x in range(5)] + [f"outputDirection::{x}" for x in range(5)]
    pair_names = [f"pair::{a}->{b}" for a in MODELS for b in MODELS]
    edge_names = [f"connection::{x}" for x in CONNECTIONS] + pair_names + ["portDistance", "heightDifference", "directionError", "sharedBoundary", "hardConstraintPassed", "forwardSequence", "rotationDelta.sin", "rotationDelta.cos", "straightToTurn", "turnToStraight", "consecutiveSameTurn", "alternatingTurn", "connectsMk"]
    global_names = [
        "workspace.gridCount", "workspace.minLayer", "workspace.maxLayer", "workspace.maxFootprintCells",
        *[f"initial.{name}" for name in INVENTORY_MODELS], *[f"used.{name}" for name in INVENTORY_MODELS], *[f"remaining.{name}" for name in INVENTORY_MODELS],
        "maxFunctionalCount", "actualFunctionalCount", "inventoryUtilization", "routeLength", "turnCount", "leftTurnCount", "rightTurnCount", "maximumConsecutiveTurnCount", "turnDensity", "firstTurnIndex", "supportCount", "isCompleteRoute", "isPrefix",
        *[f"start::{x}" for x in MODELS], *[f"source::{x}" for x in SOURCES], *[f"inventoryProfile::{x}" for x in INVENTORY_PROFILES], *[f"routeType::{x}" for x in ROUTE_TYPES],
    ]
    return {
        "version": SCHEMA_VERSION,
        "node": {"names": node_names, "dimension": len(node_names), "normalize": [node_names.index(x) for x in numeric]},
        "edge": {"names": edge_names, "dimension": len(edge_names), "normalize": [edge_names.index(x) for x in ["portDistance", "heightDifference", "directionError"]]},
        "global": {"names": global_names, "dimension": len(global_names), "normalize": list(range(4 + 15 + 8))},
        "fullLabels": ["captureLabel", "effectiveMotionTime", "trajectoryLength", "score", "failureType", "firstFailureSequenceIndex", "failedAtSequenceOne", "failedAtFirstTurn", "firstFailureModelName"],
        "prefixLabels": ["bestObservedCompletionScore", "bestObservedEffectiveMotionTime", "anyObservedCompletionCaptured", "completionCount"],
    }


def _turn_direction(block: dict[str, Any]) -> float:
    if block.get("modelName") == "5.glb": return -1.0
    if block.get("modelName") == "6.glb": return 1.0
    return 0.0


def _sequence_metadata(sequence: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [_turn_direction(block) for block in sequence]
    turn_indices = [i for i, value in enumerate(turns) if value]
    consecutive, maximum = 0, 0
    per_node = []
    for index, value in enumerate(turns):
        consecutive = consecutive + 1 if value else 0
        maximum = max(maximum, consecutive)
        per_node.append(consecutive)
    return {"turns": turns, "turnIndices": turn_indices, "consecutive": per_node, "maximum": maximum, "first": turn_indices[0] if turn_indices else None}


def _cumulative_inventory(sequence: list[dict[str, Any]], upto: int) -> dict[str, int]:
    counts = Counter(block["modelName"] for block in sequence[:upto + 1])
    return {name: int(counts.get(name, 0)) for name in INVENTORY_MODELS}


def raw_node(block: dict[str, Any], index: int, sequence: list[dict[str, Any]], inventory: dict[str, Any], mode_vocab: list[str], meta: dict[str, Any]) -> list[float]:
    origin = sequence[0]
    terminal = sequence[-1]
    mode = block.get("mode") or {}
    ports = mode.get("geometryPorts") or {}
    input_port, output_port = ports.get("input") or {}, ports.get("output") or {}
    used = _cumulative_inventory(sequence, index)
    remaining = {name: max(0, int(inventory.get(name, 0)) - used[name]) for name in INVENTORY_MODELS}
    first = meta["first"]
    numeric = [
        float(block["col"]), float(block["row"]), float(block["layer"]), float(block["col"] - origin["col"]), float(block["row"] - origin["row"]), float(block["layer"] - origin["layer"]),
        float(block["col"] - terminal["col"]), float(block["row"] - terminal["row"]), float(block["layer"] - terminal["layer"]),
        math.sin(float(block.get("rotation") or 0)), math.cos(float(block.get("rotation") or 0)),
        float(input_port.get("point", {}).get("y") or 0), float(output_port.get("point", {}).get("y") or 0), float(bool(input_port)), float(bool(output_port)),
        float(index == 0), float(block.get("modelName") == "MK.glb"), float(bool(meta["turns"][index])), meta["turns"][index],
        float(index), float(index) / max(1, len(sequence) - 1), float(meta["consecutive"][index]), float(sum(bool(x) for x in meta["turns"][:index + 1])), float(index - first if first is not None else len(sequence)), float(len(sequence)),
        *[float(remaining[name]) for name in INVENTORY_MODELS], *[float(used[name]) for name in INVENTORY_MODELS],
    ]
    previous = sequence[index - 1]["modelName"] if index else "<UNK>"
    following = sequence[index + 1]["modelName"] if index + 1 < len(sequence) else "<UNK>"
    return one_hot(str(block["modelName"]), MODELS) + one_hot(str(block.get("modeId") or "<UNK>"), mode_vocab) + one_hot(previous, MODELS) + one_hot(following, MODELS) + numeric + direction(mode.get("inputTravelDir")) + direction(mode.get("outputDir"))


def raw_edge(connection: dict[str, Any], left: dict[str, Any], right: dict[str, Any]) -> list[float]:
    geometry = connection.get("geometry") or {}
    left_value, right_value = _turn_direction(left), _turn_direction(right)
    left_turn, right_turn = bool(left_value), bool(right_value)
    pair = f"{left['modelName']}->{right['modelName']}"
    pairs = [f"{a}->{b}" for a in MODELS for b in MODELS]
    return one_hot(str(connection.get("type") or "<UNK>"), CONNECTIONS) + one_hot(pair, pairs) + [
        float(geometry.get("distanceCells") or 0), float(geometry.get("heightErrorCells") or 0), float(geometry.get("directionErrorDegrees") or 0),
        float(geometry.get("colliderCheck") == "calibrated-boundary-openings-align"), float(geometry.get("hardConstraintPassed") is True), 1.0,
        math.sin(float(right.get("rotation") or 0) - float(left.get("rotation") or 0)), math.cos(float(right.get("rotation") or 0) - float(left.get("rotation") or 0)),
        float(not left_turn and right_turn), float(left_turn and not right_turn), float(left_turn and right_turn and left_value == right_value), float(left_turn and right_turn and left_value != right_value), float(right.get("modelName") == "MK.glb"),
    ]


def raw_global(candidate: dict[str, Any], sequence: list[dict[str, Any]], meta: dict[str, Any]) -> list[float]:
    workspace, initial = candidate["workspace"], candidate["inventory"]
    used_counts = Counter(block["modelName"] for block in sequence)
    used = {name: int(used_counts.get(name, 0)) for name in INVENTORY_MODELS}
    remaining = {name: max(0, int(initial.get(name, 0)) - used[name]) for name in INVENTORY_MODELS}
    turns = meta["turns"]
    return [
        float(workspace["gridCount"]), float(workspace["minLayer"]), float(workspace["maxLayer"]), float(workspace["maxFootprintCells"]),
        *[float(initial.get(name, 0)) for name in INVENTORY_MODELS], *[float(used[name]) for name in INVENTORY_MODELS], *[float(remaining[name]) for name in INVENTORY_MODELS],
        float(candidate.get("maxFunctionalCount") or candidate.get("task", {}).get("maxFunctionalCount") or len(candidate["functionalSequence"])), float(len(sequence)), float(len(sequence) / max(1, sum(int(initial.get(name, 0)) for name in INVENTORY_MODELS))), float(len(sequence)),
        float(len(meta["turnIndices"])), float(sum(value < 0 for value in turns)), float(sum(value > 0 for value in turns)), float(meta["maximum"]), float(len(meta["turnIndices"]) / max(1, len(sequence) - 1)), float(meta["first"] if meta["first"] is not None else len(sequence)), float(used.get("1.glb", 0)), float(sequence[-1].get("modelName") == "MK.glb"), float(sequence[-1].get("modelName") != "MK.glb"),
        *one_hot(str(sequence[0]["modelName"]), MODELS), *one_hot(str(candidate.get("candidateSource") or "<UNK>"), SOURCES), *one_hot(str(candidate.get("inventoryProfile") or "<UNK>"), INVENTORY_PROFILES), *one_hot(str(candidate.get("routeType") or "<UNK>"), ROUTE_TYPES),
    ]


def fit_stats(vectors: list[list[float]], indices: list[int]) -> dict[str, Any]:
    if not vectors: raise ValueError("不能从空train-v4拟合归一化")
    mean, std = [0.0] * len(vectors[0]), [1.0] * len(vectors[0])
    for index in indices:
        values = [row[index] for row in vectors]
        mean[index] = sum(values) / len(values)
        std[index] = max(math.sqrt(sum((value - mean[index]) ** 2 for value in values) / len(values)), 1e-8)
    return {"mean": mean, "std": std, "normalizedIndices": indices}


def normalized(values: list[float], stats: dict[str, Any]) -> list[float]:
    result = list(values)
    for index in stats["normalizedIndices"]: result[index] = (result[index] - stats["mean"][index]) / stats["std"][index]
    return result


def _full_raw(candidate: dict[str, Any], physical: dict[str, Any], mode_vocab: list[str]) -> dict[str, Any]:
    sequence = candidate["functionalSequence"]
    meta = _sequence_metadata(sequence)
    connections = candidate["connections"]
    is_frozen_test = candidate["split"] == "test-v4"
    failure = str(physical.get("failureType") or "none") if not is_frozen_test else "<UNK>"
    failure_index = physical.get("firstFailureSequenceIndex", physical.get("failureSequenceIndex")) if not is_frozen_test else None
    labels_raw = None if is_frozen_test else {"captureLabel": float(bool(physical["captured"])), "effectiveMotionTime": float(physical["effectiveMotionTime"]), "trajectoryLength": float(physical["trajectoryLength"]), "score": float(physical["score"]), "failureType": failure, "firstFailureSequenceIndex": float(failure_index) if failure_index is not None else 0.0, "failedAtSequenceOne": float(failure_index == 1), "failedAtFirstTurn": float(bool(physical.get("failedAtFirstTurn"))), "firstFailureModelName": str(physical.get("firstFailureModelName") or physical.get("failureModelName") or "<UNK>")}
    return {
        "sampleType": "complete", "sampleId": candidate["candidateId"], "candidateId": candidate["candidateId"], "parentCandidateId": None,
        "taskId": candidate["taskId"], "taskFamilyId": candidate["taskFamilyId"], "routeFamilyId": candidate["routeFamilyId"], "routeLineageId": candidate["routeLineageId"], "split": candidate["split"],
        "nodeRaw": [raw_node(block, i, sequence, candidate["inventory"], mode_vocab, meta) for i, block in enumerate(sequence)],
        "edgeIndex": [[i, i + 1] for i in range(len(sequence) - 1)],
        "edgeRaw": [raw_edge(connection, sequence[i], sequence[i + 1]) for i, connection in enumerate(connections)],
        "globalRaw": raw_global(candidate, sequence, meta),
        "labelsRaw": labels_raw,
        "labelMask": {"captureLabel": True, "effectiveMotionTime": True, "trajectoryLength": True, "score": True, "failureType": True, "firstFailureSequenceIndex": failure_index is not None, "failedAtSequenceOne": True, "failedAtFirstTurn": True, "firstFailureModelName": failure_index is not None},
        "labelSource": "real-rapier-phase635a", "routeMeta": {"routeLength": len(sequence), "turnDensity": len(meta["turnIndices"]) / max(1, len(sequence) - 1), "startModel": sequence[0]["modelName"], "candidateSource": candidate.get("candidateSource"), "inventoryProfile": candidate.get("inventoryProfile"), "routeType": candidate.get("routeType"), "maximumConsecutiveTurnCount": meta["maximum"]},
        "failureMeta": {} if is_frozen_test else {"failureModelName": physical.get("firstFailureModelName") or physical.get("failureModelName"), "firstTurnIndex": physical.get("firstTurnIndex"), "failedAtFirstTurn": bool(physical.get("failedAtFirstTurn"))},
        "formalTrainingEligible": False,
    }


def _prefix_raw(prefix: dict[str, Any], candidate: dict[str, Any], mode_vocab: list[str]) -> dict[str, Any]:
    sequence = prefix["prefixSequence"]
    meta = _sequence_metadata(sequence)
    connection_count = max(0, len(sequence) - 1)
    connections = candidate["connections"][:connection_count]
    return {
        "sampleType": "prefix", "sampleId": prefix["prefixId"], "candidateId": candidate["candidateId"], "parentCandidateId": candidate["candidateId"],
        "taskId": prefix["taskId"], "taskFamilyId": prefix["taskFamilyId"], "routeFamilyId": prefix["routeFamilyId"], "routeLineageId": prefix["routeLineageId"], "split": prefix["split"],
        "nodeRaw": [raw_node(block, i, sequence, candidate["inventory"], mode_vocab, meta) for i, block in enumerate(sequence)],
        "edgeIndex": [[i, i + 1] for i in range(connection_count)],
        "edgeRaw": [raw_edge(connection, sequence[i], sequence[i + 1]) for i, connection in enumerate(connections)],
        "globalRaw": raw_global(candidate, sequence, meta),
        "labelsRaw": {"bestObservedCompletionScore": float(prefix["bestObservedCompletionScore"]), "bestObservedEffectiveMotionTime": float(prefix["bestObservedEffectiveMotionTime"]), "anyObservedCompletionCaptured": float(bool(prefix["anyObservedCompletionCaptured"])), "completionCount": float(prefix["completionCount"])},
        "labelMask": bool(prefix["prefixLabelMask"]), "labelSource": prefix["prefixLabelSource"], "formalTrainingEligible": False,
    }


def convert(input_dir: Path, output_dir: Path, seed: int = 20260922) -> dict[str, Any]:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    source = validate_source(input_dir)
    candidates, physical, prefixes = source["candidates"], source["physical"], source["prefixes"]
    candidate_by_id = {row["candidateId"]: row for row in candidates}
    physical_by_id = {row["candidateId"]: row for row in physical}
    train_candidates = [row for row in candidates if row["split"] == "train-v4"]
    mode_vocab = ["<UNK>"] + sorted({str(block.get("modeId") or "<UNK>") for candidate in train_candidates for block in candidate["functionalSequence"]})
    vocabs = {"modelName": MODELS, "modeId": mode_vocab, "connectionType": CONNECTIONS, "failureType": FAILURES, "candidateSource": SOURCES, "inventoryProfile": INVENTORY_PROFILES, "routeType": ROUTE_TYPES}
    graph_schema = schema(mode_vocab)
    full_raw = [_full_raw(candidate, physical_by_id[candidate["candidateId"]], mode_vocab) for candidate in candidates]
    prefix_raw = [_prefix_raw(prefix, candidate_by_id[prefix["parentCandidateId"]], mode_vocab) for prefix in prefixes]
    fit_rows = [row for row in full_raw + prefix_raw if row["split"] == "train-v4"]
    full_train = [row for row in full_raw if row["split"] == "train-v4"]
    prefix_train = [row for row in prefix_raw if row["split"] == "train-v4"]
    full_regression = ["effectiveMotionTime", "trajectoryLength", "score", "firstFailureSequenceIndex"]
    prefix_regression = ["bestObservedCompletionScore", "bestObservedEffectiveMotionTime", "completionCount"]
    normalization = {
        "version": VERSION, "fitSplit": "train-v4",
        "fitCandidateIdsSha256": sha256_value(sorted(row["candidateId"] for row in full_train)),
        "fitPrefixIdsSha256": sha256_value(sorted(row["sampleId"] for row in prefix_train)),
        "node": fit_stats([x for row in fit_rows for x in row["nodeRaw"]], graph_schema["node"]["normalize"]),
        "edge": fit_stats([x for row in fit_rows for x in row["edgeRaw"]], graph_schema["edge"]["normalize"]),
        "global": fit_stats([row["globalRaw"] for row in fit_rows], graph_schema["global"]["normalize"]),
        "fullLabels": fit_stats([[row["labelsRaw"][name] for name in full_regression] for row in full_train], list(range(len(full_regression)))),
        "fullRegressionNames": full_regression,
        "prefixLabels": fit_stats([[row["labelsRaw"][name] for name in prefix_regression] for row in prefix_train], list(range(len(prefix_regression)))),
        "prefixRegressionNames": prefix_regression,
    }
    def transform(row: dict[str, Any]) -> dict[str, Any]:
        result = {key: value for key, value in row.items() if key not in {"nodeRaw", "edgeRaw", "globalRaw", "labelsRaw"}}
        result.update({"featureSchemaVersion": SCHEMA_VERSION, "nodeFeatures": [normalized(x, normalization["node"]) for x in row["nodeRaw"]], "edgeFeatures": [normalized(x, normalization["edge"]) for x in row["edgeRaw"]], "globalFeatures": normalized(row["globalRaw"], normalization["global"])})
        if row["split"] == "test-v4":
            result.update({"labels": None, "labelMask": False, "labelSource": "frozen-test-v4-redacted", "labelsRedacted": True})
        elif row["sampleType"] == "complete":
            raw = row["labelsRaw"]
            reg = [raw[name] for name in full_regression]
            result["labels"] = {**raw, "failureTypeIndex": FAILURES.index(raw["failureType"]) if raw["failureType"] in FAILURES else 0, "firstFailureModelIndex": MODELS.index(raw["firstFailureModelName"]) if raw["firstFailureModelName"] in MODELS else 0, "regressionNormalized": dict(zip(full_regression, normalized(reg, normalization["fullLabels"])))}
            result["labelsRedacted"] = False
        else:
            raw = row["labelsRaw"]
            reg = [raw[name] for name in prefix_regression]
            result["labels"] = {**raw, "regressionNormalized": dict(zip(prefix_regression, normalized(reg, normalization["prefixLabels"])))}
            result["labelsRedacted"] = False
        return result
    full = [transform(row) for row in full_raw]
    prefix_graphs = [transform(row) for row in prefix_raw]
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split_name in EXPECTED_COUNTS:
        full_part = [row for row in full if row["split"] == split_name]
        prefix_part = [row for row in prefix_graphs if row["split"] == split_name]
        full_name = f"{split_name}.pt" if split_name != "test-v4" else "frozen-test-v4.pt"
        prefix_name = f"{split_name}-prefix.pt" if split_name != "test-v4" else "frozen-test-prefix-v4.pt"
        torch.save({"version": VERSION, "split": split_name, "records": full_part}, output_dir / full_name)
        torch.save({"version": VERSION, "split": split_name, "records": prefix_part}, output_dir / prefix_name)
        files[full_name] = sha256_file(output_dir / full_name)
        files[prefix_name] = sha256_file(output_dir / prefix_name)
    graph_schema["sha256"] = sha256_value(graph_schema)
    vocab_record = {"version": VERSION, "fitSplit": "train-v4", "vocabularies": vocabs, "sha256": sha256_value(vocabs)}
    normalization["sha256"] = sha256_value(normalization)
    write_json(output_dir / "feature-schema-v4.json", graph_schema)
    write_json(output_dir / "vocabularies-v4.json", vocab_record)
    write_json(output_dir / "normalization-v4.json", normalization)
    unknowns = {
        "modeId": Counter(str(block.get("modeId") or "<UNK>") for candidate in candidates if candidate["split"] != "train-v4" for block in candidate["functionalSequence"] if str(block.get("modeId") or "<UNK>") not in mode_vocab),
        "modelName": Counter(block["modelName"] for candidate in candidates for block in candidate["functionalSequence"] if block["modelName"] not in MODELS),
    }
    finite = all(math.isfinite(float(value)) for row in full + prefix_graphs for group in [row["nodeFeatures"], row["edgeFeatures"], [row["globalFeatures"]]] for vector in group for value in vector)
    full_counts = Counter(row["split"] for row in full)
    prefix_counts = Counter(row["split"] for row in prefix_graphs)
    content_sha = sha256_value({"full": [{"id": x["sampleId"], "nodes": x["nodeFeatures"], "edges": x["edgeFeatures"], "global": x["globalFeatures"]} for x in full], "prefix": [{"id": x["sampleId"], "nodes": x["nodeFeatures"], "edges": x["edgeFeatures"], "global": x["globalFeatures"]} for x in prefix_graphs]})
    gates = {
        "sourceIntegrityPassed": True, "all900CompleteConverted": len(full) == 900, "all9000PrefixesConverted": len(prefix_graphs) == 9000,
        "splitCountsUnchanged": dict(full_counts) == EXPECTED_COUNTS, "nodeEdgeCountsValid": all(len(x["edgeIndex"]) == max(0, len(x["nodeFeatures"]) - 1) and len(x["edgeFeatures"]) == len(x["edgeIndex"]) for x in full + prefix_graphs),
        "featureDimensionsStable": all(all(len(v) == graph_schema["node"]["dimension"] for v in x["nodeFeatures"]) and all(len(v) == graph_schema["edge"]["dimension"] for v in x["edgeFeatures"]) and len(x["globalFeatures"]) == graph_schema["global"]["dimension"] for x in full + prefix_graphs),
        "noNaNOrInfinity": finite, "trainOnlyNormalization": normalization["fitSplit"] == "train-v4", "noLineageLeakage": not source["leakage"],
        "prefixesFollowParentSplit": all(x["split"] == candidate_by_id[x["parentCandidateId"]]["split"] for x in prefix_graphs),
        "testLabelsRedacted": all(x["labels"] is None and x["labelsRedacted"] for x in full + prefix_graphs if x["split"] == "test-v4"),
        "developmentOnly": all(x["formalTrainingEligible"] is False for x in full + prefix_graphs),
    }
    report = {"version": VERSION, "sourceVersion": EXPECTED_SOURCE_VERSION, "sourceDatasetSha256": EXPECTED_DATASET_SHA256, "sourceSplitSha256": EXPECTED_SPLIT_SHA256, "seed": seed, "completeGraphs": len(full), "prefixGraphs": len(prefix_graphs), "counts": dict(full_counts), "prefixCounts": dict(prefix_counts), "dimensions": {"node": graph_schema["node"]["dimension"], "edge": graph_schema["edge"]["dimension"], "global": graph_schema["global"]["dimension"], "failureClasses": len(FAILURES)}, "unknowns": {k: dict(v) for k, v in unknowns.items()}, "unknownCount": sum(sum(v.values()) for v in unknowns.values()), "contentSha256": content_sha, "outputHashes": files, "gates": gates, "passed": all(gates.values()), "formalTrainingEligible": False, "testV4": {"convertedStructureOnly": True, "labelsRedacted": True, "metricsComputed": False, "predictionsGenerated": False}}
    integrity = {"version": VERSION, "sourceHashes": source["sourceHashes"], "candidateIdsSha256": sha256_value(sorted(row["candidateId"] for row in candidates)), "prefixIdsSha256": sha256_value(sorted(row["prefixId"] for row in prefixes)), "splitSha256": EXPECTED_SPLIT_SHA256, "leakage": [], "testV4LabelsReadForTraining": False, "passed": report["passed"]}
    manifest = {"version": VERSION, "featureSchemaVersion": SCHEMA_VERSION, "source": str(input_dir), "sourceDatasetSha256": EXPECTED_DATASET_SHA256, "sourceSplitSha256": EXPECTED_SPLIT_SHA256, "contentSha256": content_sha, "counts": dict(full_counts), "prefixCounts": dict(prefix_counts), "files": files, "testV4Policy": "structure-converted-labels-redacted-no-metrics-no-predictions", "formalTrainingEligible": False}
    write_json(output_dir / "graph-conversion-report.json", report)
    write_json(output_dir / "data-integrity-report.json", integrity)
    write_json(output_dir / "dataset-manifest.json", manifest)
    return report


@dataclass
class GraphSample:
    record: dict[str, Any]
    nodes: Tensor
    edges: Tensor
    edge_index: Tensor
    global_features: Tensor


class LongRouteDataset(Dataset[GraphSample]):
    def __init__(self, path: Path, allow_splits: set[str]) -> None:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.records = payload["records"]
        if payload.get("split") not in allow_splits:
            raise PermissionError(f"训练或验证DataLoader禁止加载{payload.get('split')}")
        if not self.records or any(row["split"] not in allow_splits for row in self.records):
            raise ValueError("图数据为空或混入未授权划分")
    def __len__(self) -> int: return len(self.records)
    def __getitem__(self, index: int) -> GraphSample:
        row = self.records[index]
        edge_index = torch.tensor(row["edgeIndex"], dtype=torch.long).t().contiguous() if row["edgeIndex"] else torch.empty((2, 0), dtype=torch.long)
        return GraphSample(row, torch.tensor(row["nodeFeatures"], dtype=torch.float32), torch.tensor(row["edgeFeatures"], dtype=torch.float32), edge_index, torch.tensor(row["globalFeatures"], dtype=torch.float32))


@dataclass
class GraphBatch:
    records: list[dict[str, Any]]
    nodes: Tensor
    edges: Tensor
    edge_index: Tensor
    batch_index: Tensor
    global_features: Tensor


def collate(samples: list[GraphSample]) -> GraphBatch:
    offset, edges, batch = 0, [], []
    for graph_index, sample in enumerate(samples):
        edges.append(sample.edge_index + offset)
        batch.append(torch.full((sample.nodes.shape[0],), graph_index, dtype=torch.long))
        offset += sample.nodes.shape[0]
    return GraphBatch([x.record for x in samples], torch.cat([x.nodes for x in samples]), torch.cat([x.edges for x in samples]) if any(x.edges.shape[0] for x in samples) else torch.empty((0, samples[0].edges.shape[1])), torch.cat(edges, dim=1), torch.cat(batch), torch.stack([x.global_features for x in samples]))


def loader(path: Path, split: str, batch_size: int, seed: int) -> DataLoader:
    if split not in {"train-v4", "validation-v4"}: raise PermissionError("test-v4不能进入训练或验证DataLoader")
    dataset = LongRouteDataset(path, {split})
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == "train-v4", generator=generator if split == "train-v4" else None, collate_fn=collate, num_workers=0)


class ResidualMessageLayer(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, use_edge: bool) -> None:
        super().__init__(); self.use_edge = use_edge
        self.message = nn.Linear(hidden + (edge_dim if use_edge else 0), hidden)
        self.update = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.LayerNorm(hidden))
    def forward(self, nodes: Tensor, edge_index: Tensor, edges: Tensor) -> Tensor:
        source, target = edge_index
        message_input = torch.cat([nodes[source], edges], dim=1) if self.use_edge else nodes[source]
        messages = self.message(message_input)
        aggregate = torch.zeros_like(nodes); count = torch.zeros((nodes.shape[0], 1), device=nodes.device)
        aggregate.index_add_(0, target, messages); count.index_add_(0, target, torch.ones((target.shape[0], 1), device=nodes.device))
        return nodes + self.update(torch.cat([nodes, aggregate / count.clamp_min(1)], dim=1))


class LongRouteGNN(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, failure_classes: int, hidden: int = 64, layers: int = 3, use_graph: bool = True, use_edge: bool = True, dropout: float = .15) -> None:
        super().__init__(); self.use_graph = use_graph
        self.node_encoder = nn.Linear(node_dim, hidden); self.edge_encoder = nn.Linear(edge_dim, hidden)
        self.layers = nn.ModuleList([ResidualMessageLayer(hidden, hidden, use_edge) for _ in range(layers)])
        self.global_encoder = nn.Sequential(nn.Linear(global_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        merged = hidden * 2 if use_graph else hidden
        self.shared = nn.Sequential(nn.Linear(merged, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.capture = nn.Linear(hidden, 1); self.regression = nn.Linear(hidden, 3); self.failure = nn.Linear(hidden, failure_classes)
        self.failure_index = nn.Linear(hidden, 1); self.failed_sequence_one = nn.Linear(hidden, 1)
        self.failed_at_first_turn = nn.Linear(hidden, 1); self.failure_model = nn.Linear(hidden, len(MODELS))
        self.prefix_capture = nn.Linear(hidden, 1); self.prefix_regression = nn.Linear(hidden, 3)
    def forward(self, batch: GraphBatch) -> dict[str, Tensor]:
        global_encoded = self.global_encoder(batch.global_features)
        if self.use_graph:
            nodes = F.relu(self.node_encoder(batch.nodes)); edges = F.relu(self.edge_encoder(batch.edges))
            for layer in self.layers: nodes = layer(nodes, batch.edge_index, edges)
            pooled = torch.zeros((len(batch.records), nodes.shape[1]), device=nodes.device); counts = torch.zeros((len(batch.records), 1), device=nodes.device)
            pooled.index_add_(0, batch.batch_index, nodes); counts.index_add_(0, batch.batch_index, torch.ones((nodes.shape[0], 1), device=nodes.device))
            representation = torch.cat([pooled / counts.clamp_min(1), global_encoded], dim=1)
        else: representation = global_encoded
        shared = self.shared(representation)
        return {"captureLogit": self.capture(shared).squeeze(1), "regression": self.regression(shared), "failureLogits": self.failure(shared), "failureIndex": self.failure_index(shared).squeeze(1), "failedAtSequenceOneLogit": self.failed_sequence_one(shared).squeeze(1), "failedAtFirstTurnLogit": self.failed_at_first_turn(shared).squeeze(1), "failureModelLogits": self.failure_model(shared), "prefixCaptureLogit": self.prefix_capture(shared).squeeze(1), "prefixRegression": self.prefix_regression(shared)}


def smoke(graph_dir: Path, seed: int = 20260922) -> dict[str, Any]:
    random.seed(seed); torch.manual_seed(seed)
    report = read_json(graph_dir / "graph-conversion-report.json")
    batch = next(iter(loader(graph_dir / "train-v4.pt", "train-v4", 16, seed)))
    model = LongRouteGNN(report["dimensions"]["node"], report["dimensions"]["edge"], report["dimensions"]["global"], report["dimensions"]["failureClasses"])
    output = model(batch)
    labels = torch.tensor([row["labels"]["captureLabel"] for row in batch.records])
    loss = F.binary_cross_entropy_with_logits(output["captureLogit"], labels) + output["regression"].square().mean()
    loss.backward(); gradients = [p.grad for p in model.parameters() if p.grad is not None]
    result = {"version": VERSION, "batchSize": len(batch.records), "dimensions": report["dimensions"], "outputShapes": {k: list(v.shape) for k, v in output.items()}, "lossFinite": bool(torch.isfinite(loss)), "gradientsFinite": bool(gradients and all(torch.isfinite(g).all() for g in gradients)), "testV4Loaded": False, "weightsSaved": False}
    result["passed"] = result["lossFinite"] and result["gradientsFinite"]
    write_json(graph_dir / "forward-backward-smoke-report.json", result)
    return result
