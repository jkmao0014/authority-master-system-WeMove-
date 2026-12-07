"""P39 matched-budget capture-only vs joint training; development data only."""
import argparse
import copy
import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from physical_gnn_development import (ROOT, SPEC, SEEDS, stable, digest, file_sha, finite, CompleteRouteModel,
    loader, losses, predictions, capture_metrics, selection_score, regression_metrics, tensor_state_hash)
from train_physical_gnn_development import (load_protocol as load_p37, verify_bundle as verify_p37,
    configure_runtime, immutable, text, torch_bytes)
from diagnose_physical_gnn import TRAINING as P37, infer, score_diagnostics, stats

VERSION = "matched-physical-capture-ablation-p39-v1"
PARENT = ROOT / "ml/experiments/physical-capture-ablation/p39-v1"
ARMS = ("joint", "capture-only")
PLAN = {"architecture": "gnn-edge", "seeds": list(SEEDS), "representativeSeed": SEEDS[0],
    "hidden": SPEC["hidden"], "messageRounds": SPEC["messageRounds"], "batchSize": SPEC["batchSize"],
    "epochs": 60, "earlyStopping": False, "learningRate": SPEC["learningRate"], "weightDecay": SPEC["weightDecay"],
    "gradientClip": SPEC["gradientClip"], "dropout": 0., "classificationThreshold": .5,
    "primaryComparison": "matched-final-epoch60; paired-seed-deltas; no-best-seed-selection",
    "secondaryComparison": "minimum-validation-train-weighted-capture-BCE-in-each-arm; same-rule",
    "jointLoss": "train-weighted-BCE+success-time-MSE+0.25*success-length-MSE",
    "captureOnlyLoss": "train-weighted-BCE-only", "untrainedRegressionHeadsNotPublished": True,
    "sameInitializationAndPerEpochDataOrder": True, "sameMaximumEpochsAsP37": True,
    "differenceFromP37": "both arms run60 without early stopping; P37 is historical reference, not matched-budget control",
    "device": "cpu", "formalTrainingEligible": False, "modelTestOpened": False}


def ids():
    return [arm + "-seed" + str(seed) for seed in SEEDS for arm in ARMS]


def capture_loss(out, batch, weights):
    targets = batch["classification"][:, 0].float(); valid = batch["classification_mask"][:, 0]
    sample = torch.tensor(weights, dtype=out["capture"].dtype)[targets.long()]
    return (torch.nn.functional.binary_cross_entropy_with_logits(out["capture"], targets, reduction="none") * sample)[valid].mean()


def objective(out, batch, weights, arm):
    if arm not in ARMS:
        raise ValueError("P39 unknown arm")
    return capture_loss(out, batch, weights) if arm == "capture-only" else losses(out, batch, weights)[0]


def capture_evaluation(pred, rows, weights):
    # P37's stable float64 weighted BCE; time/length do not enter this criterion.
    from physical_gnn_development import validate_predictions
    validate_predictions(pred, rows)
    logits = torch.tensor([p["captureLogit"] for p in pred], dtype=torch.float64)
    targets = torch.tensor([g["labels"]["classification"][0] for g in rows], dtype=torch.float64)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    sw = torch.tensor(weights, dtype=torch.float64)[targets.long()]
    return {"weightedCaptureBCE": float((ce * sw).mean()),
        "capture": capture_metrics(targets.tolist(), [p["captureScoreSigmoid"] for p in pred]),
        "scoreDiagnostics": score_diagnostics(pred, rows)}


def publishable_predictions(pred, arm):
    if arm not in ARMS:
        raise ValueError("P39 unknown arm")
    forbidden = {"predictedNormalizedTime", "predictedNormalizedLength", "predictedSuccessfulMotionTime", "predictedSuccessfulTrajectoryLength", "rankingProxy"}
    return [{**{k: v for k, v in p.items() if arm == "joint" or k not in forbidden},
        "arm": arm, "regressionHeadsTrained": arm == "joint", "formalTrainingEligible": False} for p in pred]


def model_evaluation(model, data, arm, seed):
    result, records = {}, []
    for role in ("train", "validation"):
        p = infer(model, data[role], data["normalizer"], role)
        result[role] = capture_evaluation(p, data[role], data["weights"])
        valid = [(v, g) for v, g in zip(p, data[role]) if g["labels"]["regressionMask"][0]]
        result[role]["successfulTime"] = regression_metrics([g["labels"]["raw"]["effectiveMotionTime"] for v, g in valid],
            [v["predictedSuccessfulMotionTime"] for v, g in valid]) if arm == "joint" else None
        result[role]["regressionHeadsTrained"] = arm == "joint"
        records.extend({"split": role, **r} for r in publishable_predictions(p, arm))
    return result, records


def save_work(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.parent / (uuid.uuid4().hex[:12] + ".tmp")
    with stage.open("xb") as handle:
        torch.save(payload, handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(stage, path)


def prepare():
    configure_runtime(); _, source, data = load_p37(P37)
    references = {}
    for seed in SEEDS:
        rid = "gnn-edge-seed" + str(seed); path = P37 / "runs" / rid
        s = verify_p37(path, source, data, recompute=False)
        references[str(seed)] = {"bestEpoch": s["bestEpoch"], "predictionsSHA256": file_sha(path / "validation-predictions.jsonl"),
            "summarySHA256": file_sha(path / "run-summary.json"), "checkpointSHA256": file_sha(path / "best-checkpoint.pt")}
    protocol = {"version": VERSION, "plan": PLAN, "sourceP37ProtocolSHA256": digest(source), "inputHashes": data["inputHashes"],
        "weightsTrainOnly": source["classWeightsTrainOnly"], "sourceRuntime": source["runtime"], "runOrder": ids(), "historicalReferences": references,
        "codeHashes": {"train_physical_capture_ablation.py": file_sha(Path(__file__)), "diagnose_physical_gnn.py": file_sha(ROOT / "ml/diagnose_physical_gnn.py")},
        "developmentOnly": True, "notAuthorized": ["test-label-reading", "sealed-test", "Rapier-runs", "web-replacement", "physics-changes", "formal-paper-claims"],
        "formalTrainingEligible": False}
    h = digest(protocol); directory = PARENT / h[:16]
    auth = directory / "authorization.json"
    when = json.loads(auth.read_text(encoding="utf8"))["frozenAtUtc"] if auth.exists() else datetime.now(timezone.utc).isoformat()
    files = {"protocol.json": text(protocol), "authorization.json": text({"protocolSHA256": h, "frozenAtUtc": when,
        "authorizedRunIds": ids(), "epochsPerRun": 60, "testOpeningAuthorized": False, "formalTrainingEligible": False})}
    for f, c in files.items(): immutable(directory / f, c)
    immutable(directory / "plan-manifest.json", text({"protocolSHA256": h, "files": {f: hashlib.sha256(c.encode("utf8")).hexdigest() for f, c in files.items()}}))
    return {"output": str(directory), "protocolSHA256": h, "plannedRuns": 6, "optimizerStepsThisInvocation": 0}


def load_protocol(directory):
    configure_runtime(); directory = Path(directory).resolve()
    if directory.parent != PARENT.resolve(): raise ValueError("P39 directory outside versioned scope")
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf8"))
    h = digest(protocol); manifest = json.loads((directory / "plan-manifest.json").read_text(encoding="utf8"))
    if directory.name != h[:16] or manifest["protocolSHA256"] != h or protocol["version"] != VERSION or protocol["plan"] != PLAN or protocol["runOrder"] != ids():
        raise ValueError("P39 frozen plan mismatch")
    for name, expected in manifest["files"].items():
        if file_sha(directory / name) != expected: raise ValueError("P39 authorization or plan changed")
    for name, expected in protocol["codeHashes"].items():
        if file_sha(ROOT / "ml" / name) != expected: raise ValueError("P39 source changed")
    _, source, data = load_p37(P37)
    if digest(source) != protocol["sourceP37ProtocolSHA256"] or data["inputHashes"] != protocol["inputHashes"] or source["classWeightsTrainOnly"] != protocol["weightsTrainOnly"]:
        raise ValueError("P39 source data changed")
    auth = json.loads((directory / "authorization.json").read_text(encoding="utf8"))
    if auth["protocolSHA256"] != h or auth["authorizedRunIds"] != ids() or auth["testOpeningAuthorized"] is not False:
        raise ValueError("P39 training authorization mismatch")
    for seed in SEEDS:
        ref = protocol["historicalReferences"][str(seed)]; path = P37 / "runs" / ("gnn-edge-seed" + str(seed))
        for name, key in (("validation-predictions.jsonl", "predictionsSHA256"), ("run-summary.json", "summarySHA256"), ("best-checkpoint.pt", "checkpointSHA256")):
            if file_sha(path / name) != ref[key]: raise ValueError("P39 historical reference changed")
    data["weights"] = protocol["weightsTrainOnly"]
    return directory, protocol, data


def train_one(data, arm, seed, plan, work=None, protocol_hash="fixture", reference=None, interrupt_after_epoch=None):
    if arm not in ARMS: raise ValueError("P39 unknown arm")
    torch.manual_seed(seed); model = CompleteRouteModel("gnn-edge", data["registry"], plan["hidden"], plan["messageRounds"])
    initial = tensor_state_hash(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=plan["learningRate"], weight_decay=plan["weightDecay"])
    batches = loader(data["train"], "train", seed, plan["batchSize"])
    history, best_state, best_value, best_epoch, steps, start, reference_exact = [], None, float("inf"), 0, 0, 1, None
    if work is not None and Path(work).exists():
        s = torch.load(work, map_location="cpu", weights_only=True)
        if s["protocolSHA256"] != protocol_hash or s["arm"] != arm or s["seed"] != seed or s["plan"] != plan:
            raise ValueError("P39 resume context mismatch")
        model.load_state_dict(s["state"]); opt.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["torchRng"]); batches.generator.set_state(s["loaderRng"])
        history, best_state, best_value, best_epoch, steps, start, reference_exact = s["history"], s["bestState"], s["bestValue"], s["bestEpoch"], s["steps"], s["epoch"] + 1, s["referenceExact"]
    old_steps = steps
    for epoch in range(start, plan["epochs"] + 1):
        model.train(); seen, total, order = 0, 0., []
        for batch in batches:
            opt.zero_grad(set_to_none=True); loss = objective(model(batch), batch, data["weights"], arm)
            if not torch.isfinite(loss): raise ValueError("P39 nonfinite loss")
            loss.backward(); grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads): raise ValueError("P39 nonfinite gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradientClip"], error_if_nonfinite=True)
            opt.step(); steps += 1
            if not all(torch.isfinite(p).all() for p in model.parameters()): raise ValueError("P39 nonfinite weight")
            count = len(batch["candidateId"]); total += float(loss.detach()) * count; seen += count; order.extend(batch["candidateId"])
        pred = predictions(model, data["validation"], data["normalizer"], seed)
        ev = capture_evaluation(pred, data["validation"], data["weights"])
        history.append({"epoch": epoch, "trainLoss": total / seen, "validationCapture": ev, "dataOrderSHA256": digest(order), "optimizerSteps": steps,
            "originalJointCriterion": selection_score(pred, data["validation"], data["weights"]) if arm == "joint" else None})
        if arm == "joint" and reference is not None and epoch == reference["bestEpoch"]:
            reference_exact = hashlib.sha256("".join(text(p) for p in pred).encode("utf8")).hexdigest() == reference["predictionsSHA256"]
            if not reference_exact: raise ValueError("P39 joint control cannot replay P37 reference")
        if ev["weightedCaptureBCE"] < best_value - SPEC["minimumImprovement"]:
            best_value, best_epoch, best_state = ev["weightedCaptureBCE"], epoch, copy.deepcopy(model.state_dict())
        if work is not None:
            save_work(work, {"protocolSHA256": protocol_hash, "arm": arm, "seed": seed, "plan": plan, "initialSHA256": initial,
                "state": model.state_dict(), "optimizer": opt.state_dict(), "torchRng": torch.get_rng_state(), "loaderRng": batches.generator.get_state(),
                "epoch": epoch, "history": history, "bestState": best_state, "bestValue": best_value, "bestEpoch": best_epoch, "steps": steps, "referenceExact": reference_exact})
        if interrupt_after_epoch == epoch: raise RuntimeError("P39 intentional fixture interruption")
    final = copy.deepcopy(model.state_dict()); final_metrics, final_pred = model_evaluation(model, data, arm, seed)
    model.load_state_dict(best_state); best_metrics, best_pred = model_evaluation(model, data, arm, seed)
    return {"arm": arm, "seed": seed, "epochsCompleted": len(history), "optimizerSteps": steps, "optimizerStepsThisInvocation": steps - old_steps,
        "resumedFromEpoch": start - 1, "initialTensorSHA256": initial, "finalTensorSHA256": tensor_state_hash(final),
        "bestCaptureTensorSHA256": tensor_state_hash(best_state), "bestCaptureEpoch": best_epoch, "dataOrderSHA256": digest([h["dataOrderSHA256"] for h in history]),
        "p37JointReferenceExactlyReplayed": reference_exact, "finiteLossesGradientsWeights": True,
        "final": final_metrics, "bestCapture": best_metrics, "finalState": final, "bestState": best_state,
        "finalPredictions": final_pred, "bestPredictions": best_pred, "history": history, "formalTrainingEligible": False}


def verify_bundle(directory, protocol, data, recompute=False):
    manifest = json.loads((directory / "output-manifest.json").read_text(encoding="utf8"))
    if manifest["protocolSHA256"] != digest(protocol): raise ValueError("P39 run protocol")
    for name, h in manifest["files"].items():
        if file_sha(directory / name) != h: raise ValueError("P39 run artifact changed")
    summary = json.loads((directory / "run-summary.json").read_text(encoding="utf8"))
    if recompute:
        for kind, filename, hash_key in (("final", "final.pt", "finalTensorSHA256"), ("bestCapture", "best-capture.pt", "bestCaptureTensorSHA256")):
            cp = torch.load(directory / filename, map_location="cpu", weights_only=True)
            if cp["protocolSHA256"] != digest(protocol) or cp["arm"] != summary["arm"] or tensor_state_hash(cp["stateDict"]) != summary[hash_key]:
                raise ValueError("P39 checkpoint identity")
            model = CompleteRouteModel("gnn-edge", data["registry"], PLAN["hidden"], PLAN["messageRounds"]); model.load_state_dict(cp["stateDict"])
            metrics, pred = model_evaluation(model, data, summary["arm"], summary["seed"])
            if stable(metrics) != stable(summary[kind]) or "".join(text(p) for p in pred) != (directory / (kind + "-predictions.jsonl")).read_text(encoding="utf8"):
                raise ValueError("P39 frozen inference mismatch")
    return summary


def comparison(summaries):
    result = {"version": VERSION, "completedRuns": len(summaries), "plannedRuns": 6, "complete": len(summaries) == 6,
        "primary": {}, "secondary": {}, "pairedSeeds": [], "modelTestOpened": False, "formalTrainingEligible": False,
        "noFormalCausalityOrSignificanceClaim": True, "webModelReplaced": False, "captureOnlyIsNotATimePredictor": True}
    for section, kind in (("primary", "final"), ("secondary", "bestCapture")):
        for arm in ARMS:
            rows = [s for s in summaries if s["arm"] == arm]
            if rows:
                result[section][arm] = {"runs": len(rows), **{name: stats([s[kind]["validation"]["capture"][name] for s in rows]) for name in ("accuracy", "balancedAccuracy", "rocAuc", "recall", "f1")},
                    "weightedCaptureBCE": stats([s[kind]["validation"]["weightedCaptureBCE"] for s in rows])}
    for seed in SEEDS:
        paired = {s["arm"]: s for s in summaries if s["seed"] == seed}
        if len(paired) == 2:
            a, b = paired["joint"], paired["capture-only"]
            if a["initialTensorSHA256"] != b["initialTensorSHA256"] or a["dataOrderSHA256"] != b["dataOrderSHA256"] or a["optimizerSteps"] != b["optimizerSteps"]:
                raise ValueError("P39 paired initialization/order/budget differs")
            result["pairedSeeds"].append({"seed": seed, "matchedInitialWeightsDataOrderAndSteps": True,
                "primaryBalancedAccuracyDeltaCaptureMinusJoint": b["final"]["validation"]["capture"]["balancedAccuracy"] - a["final"]["validation"]["capture"]["balancedAccuracy"],
                "primaryRocAucDeltaCaptureMinusJoint": b["final"]["validation"]["capture"]["rocAuc"] - a["final"]["validation"]["capture"]["rocAuc"]})
    return result


def publish(directory, protocol, summaries, verify=False):
    report = comparison(summaries); payload = {"comparison.json": text(report)}
    if report["complete"]:
        s = next(s for s in summaries if s["arm"] == "capture-only" and s["seed"] == PLAN["representativeSeed"])
        cp = "runs/capture-only-seed" + str(PLAN["representativeSeed"]) + "/best-capture.pt"
        payload["capture-candidate.json"] = text({"protocolSHA256": digest(protocol), "representativeSeedPredeclared": PLAN["representativeSeed"],
            "epoch": s["bestCaptureEpoch"], "checkpoint": cp, "checkpointSHA256": file_sha(directory / cp),
            "validOutputs": ["captureLogit", "captureScoreSigmoid"], "timePredictionTrained": False,
            "notAutomaticallySelectedForDeployment": True, "modelTestOpened": False, "formalTrainingEligible": False})
    h = digest(payload); target = directory / "reports" / h[:16]
    payload["output-manifest.json"] = text({"protocolSHA256": digest(protocol), "reportSHA256": h,
        "files": {name: hashlib.sha256(v.encode("utf8")).hexdigest() for name, v in payload.items()}})
    for name, value in payload.items():
        if verify:
            if (target / name).read_text(encoding="utf8") != value: raise ValueError("P39 frozen comparison mismatch")
        else: immutable(target / name, value)
    pointer = text({"reportDirectory": "reports/" + h[:16], "reportSHA256": h})
    if verify:
        if (directory / "latest-report.json").read_text(encoding="utf8") != pointer: raise ValueError("P39 report pointer mismatch")
    else:
        stage = directory / (uuid.uuid4().hex[:12] + ".tmp"); immutable(stage, pointer); os.replace(stage, directory / "latest-report.json")
    return {"reportDirectory": str(target), "comparison": report}


def run(directory, max_new=2, verify=False):
    if not isinstance(max_new, int) or isinstance(max_new, bool) or not 1 <= max_new <= 6: raise ValueError("P39 run cap1..6")
    directory, protocol, data = load_protocol(directory); summaries = []; executed = steps = 0
    lock = directory / "training.lock"; token = uuid.uuid4().hex
    if not verify:
        with lock.open("x", encoding="utf8") as handle: handle.write(text({"token": token, "pid": os.getpid()}))
    try:
        for seed in SEEDS:
            for arm in ARMS:
                rid = arm + "-seed" + str(seed); path = directory / "runs" / rid
                if (path / "output-manifest.json").exists():
                    summaries.append(verify_bundle(path, protocol, data, verify)); continue
                if verify: raise ValueError("P39 incomplete runs")
                if executed >= max_new: continue
                print("training " + rid, file=__import__("sys").stderr, flush=True)
                result = train_one(data, arm, seed, PLAN, directory / "work" / (rid + ".pt"), digest(protocol), protocol["historicalReferences"][str(seed)])
                summary = {k: v for k, v in result.items() if k not in ("finalState", "bestState", "finalPredictions", "bestPredictions", "history")}
                files = {"run-summary.json": text(summary), "history.json": text(result["history"]),
                    "final-predictions.jsonl": "".join(text(p) for p in result["finalPredictions"]), "bestCapture-predictions.jsonl": "".join(text(p) for p in result["bestPredictions"])}
                for filename, key, epoch in (("final.pt", "finalState", 60), ("best-capture.pt", "bestState", result["bestCaptureEpoch"])):
                    files[filename] = torch_bytes({"version": VERSION, "protocolSHA256": digest(protocol), "arm": arm, "seed": seed, "epoch": epoch,
                        "stateDict": result[key], "regressionHeadsTrained": arm == "joint", "formalTrainingEligible": False})
                for name, content in files.items(): immutable(path / name, content)
                immutable(path / "output-manifest.json", text({"protocolSHA256": digest(protocol), "files": {name: file_sha(path / name) for name in files}}))
                executed += 1; steps += result["optimizerStepsThisInvocation"]; summaries.append(summary)
                publish(directory, protocol, summaries)
                print("saved " + rid + " epochs=" + str(result["epochsCompleted"]), file=__import__("sys").stderr, flush=True)
        return {"output": str(directory), "executedRunsThisInvocation": executed, "optimizerStepsThisInvocation": steps, **publish(directory, protocol, summaries, verify)}
    finally:
        if not verify and lock.exists() and json.loads(lock.read_text(encoding="utf8"))["token"] == token: lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true"); mode.add_argument("--train", action="store_true"); mode.add_argument("--verify-only", action="store_true")
    parser.add_argument("--directory", type=Path); parser.add_argument("--max-new-runs", type=int, default=2)
    args = parser.parse_args()
    if args.prepare_only and args.directory or not args.prepare_only and args.directory is None: parser.error("directory required except prepare")
    print(json.dumps(prepare() if args.prepare_only else run(args.directory, args.max_new_runs, args.verify_only), ensure_ascii=False, indent=2, allow_nan=False))
