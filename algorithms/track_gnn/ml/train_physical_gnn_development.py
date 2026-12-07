"""P37 preregistered CPU development training, validation-only selection, no test reader."""
import argparse
import copy
import io
import json
import math
import os
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from physical_gnn_development import (ROOT, DATA, DATA_HASH, VERSION, SPEC, METHODS, SEEDS, stable, digest, file_sha, finite,
    load_development_inputs, label_review, loader, CompleteRouteModel, train_class_weights, losses, predictions,
    selection_score, evaluate, constant_baselines, tensor_state_hash)

OUTPUT_PARENT = ROOT / "ml/experiments/physical-gnn-development/p37-v1"
CODE_FILES = ("physical_gnn_development.py", "train_physical_gnn_development.py", "physical_multichannel_graph.py", "expanded_physical_graph.py")


def immutable(path, content):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = content.encode("utf8") if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("P37 immutable artifact differs: " + str(path))
        return
    # Keep staging names short enough for Windows' legacy 260-character limit.
    # open(x) still rejects a collision; the final content hash remains complete.
    stage = path.parent / ("." + uuid.uuid4().hex[:12] + ".tmp")
    with stage.open("xb") as handle:
        handle.write(payload); handle.flush(); os.fsync(handle.fileno())
    try:
        os.link(stage, path)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError("P37 concurrent conflicting artifact")
    finally:
        stage.unlink()


def text(value):
    return stable(value) + "\n"


def save_work(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.parent / (path.name + "." + uuid.uuid4().hex + ".stage")
    with stage.open("xb") as handle:
        torch.save(value, handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(stage, path)  # Only this new task's disposable work checkpoint.


def torch_bytes(value):
    buffer = io.BytesIO(); torch.save(value, buffer); return buffer.getvalue()


def configure_runtime():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def run_ids():
    return [method + "-seed" + str(seed) for seed in SEEDS for method in METHODS]


def prepare():
    configure_runtime(); data = load_development_inputs(); review = label_review(data)
    protocol = {"version": VERSION, "sourceGraphContextHash": DATA_HASH, "specification": copy.deepcopy(SPEC),
                "inputFileHashes": data["inputHashes"], "codeHashes": {f: file_sha(ROOT / "ml" / f) for f in CODE_FILES},
                "labelReviewSHA256": digest(review), "runOrder": run_ids(), "classWeightsTrainOnly": train_class_weights(data["train"]),
                "developmentCounts": {"train": 97, "validation": 36}, "readTestJsonl": False, "readP35P36SealedLabels": False,
                "sourceTrainingFlagsUnchanged": True, "sourceStatisticalReadinessNotOverridden": True,
                "notAuthorized": ["test-evaluation", "sealed-label-opening", "Rapier-runs", "search-integration", "web-model-replacement", "formal-paper-claims"],
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "device": "cpu"}, "formalTrainingEligible": False}
    context_hash = digest(protocol); output = OUTPUT_PARENT / context_hash[:16]
    auth = output / "authorization.json"
    frozen_at = json.loads(auth.read_text(encoding="utf8"))["frozenAtUtc"] if auth.exists() else datetime.now(timezone.utc).isoformat()
    files = {"protocol.json": text(protocol), "label-contract-review.json": text(review), "authorization.json": text({"protocolSHA256": context_hash,
             "frozenAtUtc": frozen_at, "authorizedRunIds": run_ids(), "maxEpochsPerRun": SPEC["maxEpochs"], "modelTestOpeningAuthorized": False,
             "developmentTrainingAuthorized": True, "formalTrainingEligible": False})}
    for name, content in files.items():
        immutable(output / name, content)
    immutable(output / "plan-manifest.json", text({"protocolSHA256": context_hash, "files": {f: hashlib_sha(s.encode("utf8")) for f, s in files.items()}}))
    return {"output": str(output), "protocolSHA256": context_hash, "authorizedRuns": 9, "optimizerStepsThisInvocation": 0,
            "testOrSealedLabelsRead": False, "formalTrainingEligible": False}


def hashlib_sha(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def load_protocol(directory):
    directory = Path(directory).resolve()
    if directory.parent != OUTPUT_PARENT.resolve():
        raise ValueError("P37 output outside versioned training directory")
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf8"))
    manifest = json.loads((directory / "plan-manifest.json").read_text(encoding="utf8"))
    context_hash = digest(protocol)
    if directory.name != context_hash[:16] or manifest["protocolSHA256"] != context_hash:
        raise ValueError("P37 protocol hash")
    for f, expected in manifest["files"].items():
        if file_sha(directory / f) != expected:
            raise ValueError("P37 frozen plan changed")
    if protocol["version"] != VERSION or protocol["specification"] != SPEC or protocol["runOrder"] != run_ids():
        raise ValueError("P37 training specification changed")
    if protocol["runtime"] != {"python": platform.python_version(), "torch": str(torch.__version__), "device": "cpu"}:
        raise ValueError("P37 runtime changed")
    for f, expected in protocol["codeHashes"].items():
        if file_sha(ROOT / "ml" / f) != expected:
            raise ValueError("P37 training/codec source changed")
    data = load_development_inputs()
    if data["inputHashes"] != protocol["inputFileHashes"] or digest(label_review(data)) != protocol["labelReviewSHA256"]:
        raise ValueError("P37 data or label-contract review changed")
    auth = json.loads((directory / "authorization.json").read_text(encoding="utf8"))
    if auth["protocolSHA256"] != context_hash or auth["authorizedRunIds"] != run_ids() or auth["modelTestOpeningAuthorized"] is not False:
        raise ValueError("P37 authorization mismatch")
    return directory, protocol, data


def train_one(data, method, seed, specification, work_path=None, protocol_hash="unit-fixture", interrupt_after_epoch=None):
    """Tests may use tiny fixture budgets. Production caller passes frozen SPEC only."""
    torch.manual_seed(seed)
    model = CompleteRouteModel(method, data["registry"], specification["hidden"], specification["messageRounds"]).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=specification["learningRate"], weight_decay=specification["weightDecay"])
    train_loader = loader(data["train"], "train", seed, specification["batchSize"])
    weights = train_class_weights(data["train"])
    history, best_state, best_score, best_epoch, stale, steps, start_epoch = [], None, float("inf"), 0, 0, 0, 1
    resumed_from = 0
    if work_path is not None and Path(work_path).exists():
        saved = torch.load(work_path, map_location="cpu", weights_only=True)
        if saved["protocolSHA256"] != protocol_hash or saved["method"] != method or saved["seed"] != seed:
            raise ValueError("P37 work checkpoint belongs to another run")
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torchRng"]); train_loader.generator.set_state(saved["loaderRng"])
        history, best_state, best_score, best_epoch = saved["history"], saved["bestState"], saved["bestScore"], saved["bestEpoch"]
        stale, steps, start_epoch = saved["stale"], saved["optimizerSteps"], saved["epoch"] + 1
        resumed_from = saved["epoch"]
    previous_steps = steps
    for epoch in range(start_epoch, specification["maxEpochs"] + 1):
        if stale >= specification["patience"]:
            break
        model.train(); weighted_loss, seen = 0., 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True); output = model(batch)
            loss, _ = losses(output, batch, weights)
            if not torch.isfinite(loss):
                raise ValueError("P37 nonfinite train loss")
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise ValueError("P37 nonfinite gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), specification["gradientClip"], error_if_nonfinite=True)
            optimizer.step(); steps += 1
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("P37 nonfinite model weight")
            count = len(batch["candidateId"]); weighted_loss += float(loss.detach()) * count; seen += count
        predicted = predictions(model, data["validation"], data["normalizer"], seed)
        val = selection_score(predicted, data["validation"], weights)
        history.append({"epoch": epoch, "trainLoss": weighted_loss / seen, "validationCriterion": val, "optimizerSteps": steps})
        if val["value"] < best_score - specification["minimumImprovement"]:
            best_score, best_epoch, best_state, stale = val["value"], epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if work_path is not None:
            save_work(work_path, {"protocolSHA256": protocol_hash, "method": method, "seed": seed, "epoch": epoch,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "torchRng": torch.get_rng_state(), "loaderRng": train_loader.generator.get_state(),
                "history": history, "bestState": best_state, "bestScore": best_score, "bestEpoch": best_epoch, "stale": stale, "optimizerSteps": steps})
        if interrupt_after_epoch == epoch:
            raise RuntimeError("P37 intentional unit-fixture interruption")
    if best_state is None:
        raise ValueError("P37 no finite completed training epoch")
    model.load_state_dict(best_state)
    predicted = predictions(model, data["validation"], data["normalizer"], seed)
    metrics = evaluate(predicted, data["validation"], weights)
    return {"method": method, "seed": seed, "bestEpoch": best_epoch, "epochsCompleted": len(history), "optimizerSteps": steps,
            "optimizerStepsThisInvocation": steps - previous_steps, "resumedFromEpoch": resumed_from,
            "history": history, "predictions": predicted, "metrics": metrics, "state": best_state,
            "tensorStateSHA256": tensor_state_hash(best_state), "parameterCount": sum(p.numel() for p in model.parameters()),
            "finiteLossesGradientsWeights": True, "formalTrainingEligible": False}


def verify_bundle(path, protocol, data, recompute=False):
    manifest = json.loads((path / "output-manifest.json").read_text(encoding="utf8"))
    if manifest["protocolSHA256"] != digest(protocol):
        raise ValueError("P37 run protocol mismatch")
    for f, expected in manifest["files"].items():
        if file_sha(path / f) != expected:
            raise ValueError("P37 run artifact hash changed")
    summary = json.loads((path / "run-summary.json").read_text(encoding="utf8"))
    if recompute:
        checkpoint = torch.load(path / "best-checkpoint.pt", map_location="cpu", weights_only=True)
        if checkpoint["protocolSHA256"] != digest(protocol) or tensor_state_hash(checkpoint["stateDict"]) != summary["tensorStateSHA256"]:
            raise ValueError("P37 checkpoint state hash")
        model = CompleteRouteModel(summary["method"], data["registry"], SPEC["hidden"], SPEC["messageRounds"])
        model.load_state_dict(checkpoint["stateDict"])
        pred = predictions(model, data["validation"], data["normalizer"], summary["seed"])
        if "".join(text(p) for p in pred) != (path / "validation-predictions.jsonl").read_text(encoding="utf8"):
            raise ValueError("P37 frozen predictions not reproducible")
        if stable(evaluate(pred, data["validation"], protocol["classWeightsTrainOnly"])) != stable(summary["metrics"]):
            raise ValueError("P37 frozen metrics not reproducible")
    return summary


def publish_comparison(directory, protocol, data, summaries, verify_only=False):
    baselines = constant_baselines(data)
    by_method = {}
    for method in METHODS:
        selected = [s for s in summaries if s["method"] == method]
        if selected:
            by_method[method] = {"runs": len(selected), "seeds": [s["seed"] for s in selected],
                "meanValidationCriterion": math.fsum(s["metrics"]["selectionCriterion"]["value"] for s in selected) / len(selected),
                "meanBalancedAccuracy": math.fsum(s["metrics"]["capture"]["balancedAccuracy"] for s in selected) / len(selected),
                "meanSuccessfulTimeMAE": math.fsum(s["metrics"]["successfulTime"]["mae"] for s in selected) / len(selected),
                "meanRegretSeconds": math.fsum(s["metrics"]["routeSelection"]["meanRegretSeconds"] for s in selected) / len(selected)}
    complete = len(summaries) == 9
    report = {"version": VERSION, "protocolSHA256": digest(protocol), "completedRuns": len(summaries), "plannedRuns": 9,
        "trainingComplete": complete, "validationGraphsPerRun": 36, "trainedGraphsPerRun": 97, "learnedMethods": by_method,
        "constantBaselines": {name: {k: v for k, v in b.items() if k != "predictions"} for name, b in baselines.items()},
        "validationModelSelectionOnly": True, "noIndependentTestMetrics": True, "newSealedLabelsRead": False,
        "webModelReplaced": False, "readyForTrustworthyGnnBenchmark": False, "formalTrainingEligible": False,
        "limitations": ["97 training graphs are related development candidates, not97 independent tasks",
            "train is general-observer only; flight/landing contracts occur only in validation",
            "few families and five validation negatives; no statistical-significance/algorithm-superiority claim",
            "this is complete-route scoring, not a trained prefix-search policy or deployment"]}
    selection = None
    if complete:
        key = lambda name: (by_method[name]["meanValidationCriterion"], name)
        best_learned = min(METHODS, key=key); best_gnn = min(("gnn-no-edge", "gnn-edge"), key=key)
        overall_values = {m: by_method[m]["meanValidationCriterion"] for m in METHODS}
        overall_values.update({name: b["metrics"]["selectionCriterion"]["value"] for name, b in baselines.items()})
        best_overall = min(overall_values, key=lambda name: (overall_values[name], name))
        selected = next(s for s in summaries if s["method"] == best_gnn and s["seed"] == SPEC["representativeSeed"])
        run_id = best_gnn + "-seed" + str(SPEC["representativeSeed"])
        selection = {"version": VERSION, "protocolSHA256": digest(protocol), "bestOverallIncludingConstants": best_overall,
            "bestLearnedMethod": best_learned, "selectedGnnArchitecture": best_gnn, "representativeSeedPredeclared": SPEC["representativeSeed"],
            "representativeCheckpointChosenByValidationWithinSeed": True, "bestEpoch": selected["bestEpoch"],
            "checkpoint": "runs/" + run_id + "/best-checkpoint.pt", "checkpointSHA256": file_sha(directory / "runs" / run_id / "best-checkpoint.pt"),
            "tensorStateSHA256": selected["tensorStateSHA256"], "seedNotSelectedByPerformance": True,
            "testOrSealedLabelsUsed": False, "modelTestOpened": False, "formalTrainingEligible": False}
    payload = {"validation-comparison.json": text(report)}
    if selection:
        payload["frozen-selection.json"] = text(selection)
    h = digest({f: hashlib_sha(s.encode("utf8")) for f, s in payload.items()}); output = directory / "reports" / h[:16]
    for f, content in payload.items():
        if verify_only and not (output / f).exists():
            raise ValueError("P37 missing frozen comparison")
        immutable(output / f, content)
    manifest = {"protocolSHA256": digest(protocol), "reportSHA256": h, "files": {f: file_sha(output / f) for f in payload}}
    immutable(output / "output-manifest.json", text(manifest))
    # Progress pointer only. Completed bundles and selection reports remain immutable.
    pointer = text({"reportDirectory": "reports/" + h[:16], "reportSHA256": h, "manifestSHA256": file_sha(output / "output-manifest.json")})
    target = directory / "latest-report.json"
    if verify_only:
        if target.read_text(encoding="utf8") != pointer:
            raise ValueError("P37 report pointer mismatch")
    elif not target.exists() or target.read_text(encoding="utf8") != pointer:
        stage = directory / ("report-" + uuid.uuid4().hex + ".stage"); immutable(stage, pointer); os.replace(stage, target)
    return {"reportDirectory": str(output), "comparison": report, "selection": selection}


def run(directory, max_new=3, verify_only=False):
    if not isinstance(max_new, int) or isinstance(max_new, bool) or not 1 <= max_new <= 9:
        raise ValueError("P37 run cap1..9")
    configure_runtime(); directory, protocol, data = load_protocol(directory)
    lock = directory / "training.lock"; token = uuid.uuid4().hex
    if not verify_only:
        with lock.open("x", encoding="utf8") as handle:
            handle.write(text({"protocolSHA256": digest(protocol), "pid": os.getpid(), "token": token}))
    executed, steps_now, summaries = 0, 0, []
    try:
        for seed in SEEDS:
            for method in METHODS:
                run_id = method + "-seed" + str(seed); path = directory / "runs" / run_id
                if (path / "output-manifest.json").exists():
                    summaries.append(verify_bundle(path, protocol, data, recompute=verify_only)); continue
                if verify_only:
                    raise ValueError("P37 incomplete run; no verification pretending complete")
                if executed >= max_new:
                    continue
                print("training " + run_id, flush=True, file=__import__("sys").stderr)
                result = train_one(data, method, seed, SPEC, directory / "work" / (run_id + ".pt"), digest(protocol))
                checkpoint = {"version": VERSION, "protocolSHA256": digest(protocol), "method": method, "seed": seed, "bestEpoch": result["bestEpoch"],
                              "stateDict": result["state"], "inputGraphContextHash": DATA_HASH, "formalTrainingEligible": False}
                summary = {k: v for k, v in result.items() if k not in ("state", "history", "predictions")}
                # Invocation/resume diagnostics are not model-selection inputs.
                files = {"run-summary.json": text(summary), "epoch-history.json": text(result["history"]),
                         "validation-predictions.jsonl": "".join(text(p) for p in result["predictions"]), "best-checkpoint.pt": torch_bytes(checkpoint)}
                for f, content in files.items():
                    immutable(path / f, content)
                immutable(path / "output-manifest.json", text({"protocolSHA256": digest(protocol), "files": {f: file_sha(path / f) for f in files}}))
                summaries.append(summary); executed += 1; steps_now += result["optimizerStepsThisInvocation"]
                publish_comparison(directory, protocol, data, summaries)
                print("saved " + run_id + " epoch=" + str(result["bestEpoch"]), flush=True, file=__import__("sys").stderr)
        report = publish_comparison(directory, protocol, data, summaries, verify_only)
        return {"output": str(directory), "executedRunsThisInvocation": executed, "optimizerStepsThisInvocation": steps_now,
                "completedRuns": len(summaries), "testOrSealedLabelsRead": False, **report}
    finally:
        if not verify_only and lock.exists() and json.loads(lock.read_text(encoding="utf8")).get("token") == token:
            lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true"); mode.add_argument("--train", action="store_true"); mode.add_argument("--verify-only", action="store_true")
    parser.add_argument("--directory", type=Path); parser.add_argument("--max-new-runs", type=int, default=3)
    args = parser.parse_args()
    if args.prepare_only and (args.directory is not None or args.max_new_runs != 3):
        parser.error("prepare does not accept run overrides")
    if not args.prepare_only and args.directory is None:
        parser.error("directory required")
    result = prepare() if args.prepare_only else run(args.directory, args.max_new_runs, args.verify_only)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
