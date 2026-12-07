"""P38 read-only development diagnosis. No optimizer, test reader or threshold fitting."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from physical_gnn_development import (ROOT, FEATURES, SPEC, METHODS, SEEDS, stable, digest, file_sha, finite,
    DevelopmentDataset, CompleteRouteModel, evaluate, validate_predictions, losses, tensor_state_hash)
from expanded_physical_graph import collate_expanded
from train_physical_gnn_development import load_protocol, configure_runtime, run_ids, verify_bundle, immutable, text

VERSION = "frozen-physical-gnn-diagnosis-p38-v1"
TRAINING = ROOT / "ml/experiments/physical-gnn-development/p37-v1/3df412d899cb0423"
PARENT = ROOT / "output/physical-gnn-diagnostics/p38-v1"
RULES = {"splits": ["train", "validation"], "threshold": .5, "scoreBins": 10,
    "models": list(METHODS), "seeds": list(SEEDS), "optimizerSteps": 0, "newPhysicalTrials": 0,
    "noThresholdSweep": True, "noCheckpointReselection": True, "noTraining": True,
    "gradientScope": "full-train-at-frozen-best-checkpoint; exclude-head-parameters; autograd.grad-only",
    "gradientCausalityClaim": False, "modelTestOpened": False, "formalTrainingEligible": False}


def stats(values):
    if not values:
        return {"n": 0, "min": None, "max": None, "mean": None, "std": None}
    average = math.fsum(values) / len(values)
    return {"n": len(values), "min": min(values), "max": max(values), "mean": average,
            "std": math.sqrt(math.fsum((v - average) ** 2 for v in values) / len(values))}


def groups(rows, key):
    buckets = defaultdict(list)
    for g in rows:
        buckets[str(key(g))].append(g)
    return {name: {"graphs": len(gs), "captured": sum(g["labels"]["raw"]["captureLabel"] for g in gs),
                   "failed": sum(not g["labels"]["raw"]["captureLabel"] for g in gs)} for name, gs in sorted(buckets.items())}


def profile(rows):
    feature = lambda g, name: g["x_raw"]["global"][FEATURES["global"].index(name)]
    return {"graphs": len(rows), "capture": groups(rows, lambda g: g["labels"]["raw"]["captureLabel"]),
        "failureTypes": dict(sorted(Counter(str(g["labels"]["raw"]["termination"]) for g in rows).items())),
        "taskIds": len({g["taskId"] for g in rows}), "taskFamilies": len({g["taskFamilyId"] for g in rows}),
        "routeFamilies": len({g["routeFamilyId"] for g in rows}), "routeLineages": len({g["routeLineageId"] for g in rows}),
        "bySourcePhase": groups(rows, lambda g: g["sourcePhase"]),
        "byOriginalContract": groups(rows, lambda g: g["labelContract"]["observerVersion"] + "|" + g["labelContract"]["labelVersion"]),
        "byPlannedReusedEntities": groups(rows, lambda g: int(feature(g, "plannedReusedEntities"))),
        "byPassiveFlightEdges": groups(rows, lambda g: sum(e[-1] == 1 for e in g["x_raw"]["edge"])),
        "functionalEntities": stats([feature(g, "functionalEntities") for g in rows]),
        "orderedVisitsIncludingMK": stats([len(g["visit_entity"]) for g in rows]),
        "successfulTime": stats([g["labels"]["raw"]["effectiveMotionTime"] for g in rows if g["labels"]["regressionMask"][0]]),
        "observedFailureTimesAreNotSuccessTargets": True}


def category_coverage(train, validation, registry):
    result = {}
    for field, vocab in (("entity_model", "modelName"), ("channel_mode", "modeId"), ("edge_type", "connectionType")):
        counts = {role: Counter(i for g in rows for i in g[field]) for role, rows in (("train", train), ("validation", validation))}
        unseen = sorted(set(counts["validation"]) - set(counts["train"]))
        result[vocab] = {"trainCounts": {registry[vocab][i]: n for i, n in sorted(counts["train"].items())},
            "validationCounts": {registry[vocab][i]: n for i, n in sorted(counts["validation"].items())},
            "validationOnlyRegisteredCategories": [registry[vocab][i] for i in unseen],
            "affectedValidationCandidateIds": [g["candidateId"] for g in validation if set(g[field]) & set(unseen)],
            "isUnknownEncoding": False, "interpretation": "registered but absent from training examples; not evidence of unknown-vocabulary conversion"}
    return result


def feature_drift(train, validation):
    result = []
    for kind, names in FEATURES.items():
        def pooled(rows):
            return [g["x_raw"][kind] for g in rows] if kind == "global" else [v for g in rows for v in g["x_raw"][kind]]
        a, b = pooled(train), pooled(validation)
        for i, name in enumerate(names):
            x, y = stats([v[i] for v in a]), stats([v[i] for v in b])
            if not x["n"] or not y["n"]:
                continue
            outside = sum(v[i] < x["min"] or v[i] > x["max"] for v in b)
            result.append({"kind": kind, "feature": name, "train": x, "validation": y,
                "validationOutsideTrainRange": outside, "trainConstant": x["std"] == 0,
                "absoluteMeanShiftInTrainStd": abs(x["mean"] - y["mean"]) / x["std"] if x["std"] > 0 else None})
    return result


def fingerprint(g):
    keys = ("x", "entity_model", "channel_mode", "channel_entity", "visit_entity", "visit_channel", "edge_index", "edge_type")
    return digest({k: g[k] for k in keys})


def exact_input_conflicts(data):
    buckets = defaultdict(list)
    for role in ("train", "validation"):
        for g in data[role]:
            buckets[fingerprint(g)].append({"candidateId": g["candidateId"], "split": role, "captured": g["labels"]["raw"]["captureLabel"]})
    return {"fingerprintIncludesOnlyModelInputs": True,
        "duplicateInputGroups": [{"inputSHA256": h, "records": rows, "oppositeCaptureLabels": len({r["captured"] for r in rows}) > 1}
                                 for h, rows in sorted(buckets.items()) if len(rows) > 1],
        "doesNotTestGeometricIsomorphismOrAllMissingVariables": True}


def infer(model, rows, normalizer, role):
    """Preserve true split and deterministic evaluation order; never shuffle train inference."""
    if role not in ("train", "validation"):
        raise ValueError("P38 development roles only")
    result = []; offset = 0; model.eval()
    batches = DataLoader(DevelopmentDataset(rows, role), batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_expanded)
    with torch.no_grad():
        for batch in batches:
            out = model(batch)
            if not all(torch.isfinite(v).all() for v in out.values()):
                raise ValueError("P38 nonfinite inference")
            for i, probability in enumerate(torch.sigmoid(out["capture"]).tolist()):
                g = rows[offset + i]; t, length = float(out["time"][i]), float(out["length"][i])
                seconds = t * normalizer["regressions"][0]["std"][0] + normalizer["regressions"][0]["mean"][0]
                distance = length * normalizer["regressions"][1]["std"][0] + normalizer["regressions"][1]["mean"][0]
                result.append({"candidateId": g["candidateId"], "taskId": g["taskId"], "routeFamilyId": g["routeFamilyId"],
                    "sourcePhase": g["sourcePhase"], "labelContract": g["labelContract"], "captureLogit": float(out["capture"][i]),
                    "captureScoreSigmoid": probability, "predictedNormalizedTime": t, "predictedNormalizedLength": length,
                    "predictedSuccessfulMotionTime": seconds, "predictedSuccessfulTrajectoryLength": distance,
                    "rankingProxy": probability * max(0., seconds)})
            offset += len(batch["candidateId"])
    validate_predictions(result, rows)
    return result


def score_diagnostics(predicted, rows):
    validate_predictions(predicted, rows)
    scores = [p["captureScoreSigmoid"] for p in predicted]; positives = sum(p >= .5 for p in scores)
    return {"threshold": .5, "thresholdFitted": False, "predictedPositive": positives, "predictedNegative": len(scores) - positives,
        "collapse": "all-negative" if positives == 0 else "all-positive" if positives == len(scores) else "mixed",
        "allScores": stats(scores),
        "byActualClass": {str(label): stats([p["captureScoreSigmoid"] for p, g in zip(predicted, rows) if g["labels"]["raw"]["captureLabel"] == label]) for label in (0, 1)},
        "fixedWidthScoreHistogram": [sum(min(9, int(p * 10)) == i for p in scores) for i in range(10)],
        "scoresAreUncalibrated": True}


def gradient_diagnostics(model, rows, weights):
    if any(g["split"] != "train" for g in rows):
        raise ValueError("P38 gradient diagnosis train-only")
    model.eval(); model.zero_grad(set_to_none=True)
    out = model(collate_expanded(rows)); _, terms = losses(out, collate_expanded(rows), weights)
    shared = [(name, p) for name, p in model.named_parameters() if not name.startswith("head.")]
    vectors = {}
    for term in ("capture", "time", "length"):
        grads = torch.autograd.grad(terms[term], [p for _, p in shared], retain_graph=term != "length", allow_unused=True)
        vec = torch.cat([(g if g is not None else torch.zeros_like(p)).detach().flatten() for (_, p), g in zip(shared, grads)])
        if not torch.isfinite(vec).all():
            raise ValueError("P38 nonfinite diagnostic gradient")
        vectors[term] = vec
    norms = {name: float(torch.linalg.vector_norm(v)) for name, v in vectors.items()}
    def cosine(a, b):
        return float(torch.dot(vectors[a], vectors[b]) / (norms[a] * norms[b])) if norms[a] and norms[b] else None
    result = {"scope": RULES["gradientScope"], "sharedParameterCount": sum(p.numel() for _, p in shared),
        "losses": {k: float(v.detach()) for k, v in terms.items()}, "sharedGradientNorms": norms,
        "timeToCaptureNormRatio": norms["time"] / norms["capture"] if norms["capture"] else None,
        "weightedLengthGradientNorm": .25 * norms["length"],
        "captureTimeCosine": cosine("capture", "time"), "captureLengthCosine": cosine("capture", "length"),
        "optimizerSteps": 0, "notProofOfTrainingTrajectoryOrCausality": True}
    model.zero_grad(set_to_none=True)
    return result


def history_diagnostics(history, best_epoch):
    selected = next(v for v in history if v["epoch"] == best_epoch)
    lowest_capture = min(history, key=lambda v: (v["validationCriterion"]["capture"], v["epoch"]))
    return {"selectedEpochUnchanged": best_epoch, "selectedCriterion": selected["validationCriterion"],
        "diagnosticLowestCaptureLossEpoch": lowest_capture["epoch"], "lowestCaptureLoss": lowest_capture["validationCriterion"]["capture"],
        "selectedMinusLowestCaptureLoss": selected["validationCriterion"]["capture"] - lowest_capture["validationCriterion"]["capture"],
        "doesNotAuthorizeCheckpointReselection": True, "epochs": history}


def annotated_rows(pred, rows, run_id, role):
    result = []
    for p, g in zip(pred, rows):
        label = g["labels"]["raw"]; positive = p["captureScoreSigmoid"] >= .5; captured = bool(label["captureLabel"])
        result.append({"runId": run_id, "split": role, **p, "originalLabel": label,
            "classificationOutcome": ("TP" if positive else "FN") if captured else ("FP" if positive else "TN"),
            "absoluteSuccessfulTimeError": abs(p["predictedSuccessfulMotionTime"] - label["effectiveMotionTime"]) if g["labels"]["regressionMask"][0] else None,
            "formalTrainingEligible": False})
    return result


def build(directory=TRAINING):
    configure_runtime(); directory = Path(directory).resolve()
    if directory != TRAINING.resolve():
        raise ValueError("P38 fixed P37 frozen models only")
    directory, protocol, data = load_protocol(directory)
    pointer = json.loads((directory / "latest-report.json").read_text(encoding="utf8"))
    report_dir = directory / pointer["reportDirectory"]
    if file_sha(report_dir / "output-manifest.json") != pointer["manifestSHA256"]:
        raise ValueError("P38 frozen report manifest hash")
    manifest = json.loads((report_dir / "output-manifest.json").read_text(encoding="utf8"))
    for f, h in manifest["files"].items():
        if file_sha(report_dir / f) != h:
            raise ValueError("P38 frozen report hash")
    selection = json.loads((report_dir / "frozen-selection.json").read_text(encoding="utf8"))
    selected_run = selection["selectedGnnArchitecture"] + "-seed" + str(selection["representativeSeedPredeclared"])
    context = {"version": VERSION, "rules": RULES, "sourceProtocolSHA256": digest(protocol),
        "sourceInputHashes": data["inputHashes"], "selectionSHA256": file_sha(report_dir / "frozen-selection.json"),
        "checkpointHashes": {rid: file_sha(directory / "runs" / rid / "best-checkpoint.pt") for rid in run_ids()},
        "sourceHashes": {"diagnose_physical_gnn.py": file_sha(Path(__file__))}, "formalTrainingEligible": False}
    model_reports, records = {}, []
    for rid in run_ids():
        path = directory / "runs" / rid; summary = verify_bundle(path, protocol, data, recompute=False)
        checkpoint = torch.load(path / "best-checkpoint.pt", map_location="cpu", weights_only=True)
        if checkpoint["protocolSHA256"] != digest(protocol) or tensor_state_hash(checkpoint["stateDict"]) != summary["tensorStateSHA256"]:
            raise ValueError("P38 frozen checkpoint mismatch")
        model = CompleteRouteModel(summary["method"], data["registry"], SPEC["hidden"], SPEC["messageRounds"])
        model.load_state_dict(checkpoint["stateDict"]); before = tensor_state_hash(model.state_dict())
        roles = {}
        for role in ("train", "validation"):
            pred = infer(model, data[role], data["normalizer"], role)
            if role == "validation" and "".join(text(p) for p in pred) != (path / "validation-predictions.jsonl").read_text(encoding="utf8"):
                raise ValueError("P38 validation predictions changed")
            roles[role] = {"metrics": evaluate(pred, data[role], protocol["classWeightsTrainOnly"]), "scoreDiagnostics": score_diagnostics(pred, data[role])}
            records.extend(annotated_rows(pred, data[role], rid, role))
        history = json.loads((path / "epoch-history.json").read_text(encoding="utf8"))
        model_reports[rid] = {"method": summary["method"], "seed": summary["seed"], "bestEpoch": summary["bestEpoch"],
            **roles, "gradientsAtFrozenCheckpoint": gradient_diagnostics(model, data["train"], protocol["classWeightsTrainOnly"]),
            "historyDiagnostic": history_diagnostics(history, summary["bestEpoch"])}
        if tensor_state_hash(model.state_dict()) != before or any(p.grad is not None for p in model.parameters()):
            raise ValueError("P38 diagnostics mutated model or retained gradients")
    profiles = {role: profile(data[role]) for role in ("train", "validation")}
    coverage = category_coverage(data["train"], data["validation"], data["registry"])
    drift = feature_drift(data["train"], data["validation"])
    report = {"version": VERSION, "sourceCounts": {k: len(data[k]) for k in ("train", "validation")}, "frozenModels": 9,
        "selectedRunUnchanged": selected_run, "modelDiagnostics": model_reports,
        "classificationThresholdUnchanged": .5, "noThresholdOrCheckpointSelection": True,
        "optimizerSteps": 0, "newPhysicalTrials": 0, "modelTestOpened": False, "formalTrainingEligible": False}
    quality = {"version": VERSION, "passed": True, "trainRowsPerModel": 97, "validationRowsPerModel": 36,
        "totalPredictionRows": len(records), "validationPredictionsExactlyMatchP37": True, "allNineWeightsUnchanged": True,
        "noNaNOrInfinity": True, "trainNormalizationRecomputedByP37Reader": True, "noTestOrSealedLabelsReadByDiagnosis": True,
        "noOptimizerCreated": True, "gradientDiagnosisTrainOnly": True, "oldFlagsOrLabelsNotRewritten": True,
        "qualityPassDoesNotMeanPredictivePerformancePass": True, "formalTrainingEligible": False}
    payloads = {"context.json": text(context), "dataset-profiles.json": text(profiles), "category-coverage.json": text(coverage),
        "feature-drift.json": text(drift), "exact-input-audit.json": text(exact_input_conflicts(data)),
        "model-diagnostics.json": text(report), "development-predictions.jsonl": "".join(text(r) for r in records), "quality-report.json": text(quality)}
    for content in payloads.values():
        for line in content.splitlines():
            finite(json.loads(line))
    return context, payloads


def analyze(verify_only=False):
    context, files = build(); output = PARENT / digest(context)[:16]
    manifest = {"version": VERSION, "contextSHA256": digest(context),
                "files": {f: __import__("hashlib").sha256(content.encode("utf8")).hexdigest() for f, content in files.items()}}
    files["output-manifest.json"] = text(manifest)
    for name, content in files.items():
        if verify_only:
            if (output / name).read_bytes() != content.encode("utf8"):
                raise ValueError("P38 diagnosis not reproducible: " + name)
        else:
            immutable(output / name, content)
    return {"output": str(output), "contextSHA256": digest(context), "mode": "verify-only" if verify_only else "analyze",
        "models": 9, "graphsPerModel": 133, "predictionRows": 1197, "optimizerSteps": 0, "newPhysicalTrials": 0,
        "modelTestOpened": False, "formalTrainingEligible": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--analyze", action="store_true"); mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(); print(json.dumps(analyze(args.verify_only), ensure_ascii=False, indent=2, allow_nan=False))
