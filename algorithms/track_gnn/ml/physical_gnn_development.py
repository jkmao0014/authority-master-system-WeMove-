"""P37: complete-route development models. No test or sealed physical-label reader."""
import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from physical_multichannel_graph import FEATURES, stable, digest, file_sha, finite, fit_normalization
from expanded_physical_graph import validate_expanded_graph, collate_expanded

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml/data/expanded-physical-multichannel-graph/p34-v1/ba7ceae06bf95469"
DATA_HASH = "ba7ceae06bf954691f849354f98db1fee99e676cfc106ab066bbcba07d80a8fa"
VERSION = "physical-complete-route-gnn-development-p37-v1"
METHODS = ("global-mlp", "gnn-no-edge", "gnn-edge")
SEEDS = (20261024, 20261025, 20261026)
SPEC = {"methods": list(METHODS), "seeds": list(SEEDS), "representativeSeed": SEEDS[0],
        "hidden": 32, "messageRounds": 2, "batchSize": 16, "maxEpochs": 60, "patience": 12,
        "learningRate": .001, "weightDecay": .0001, "gradientClip": 5., "minimumImprovement": 1e-8,
        "captureLoss": "train-frequency-class-balanced-BCE-with-logits", "timeLossWeight": 1., "lengthAuxWeight": .25,
        "checkpointCriterion": "validation-train-class-weighted-BCE-plus-successful-normalized-time-MSE",
        "architectureCriterion": "mean-best-validation-criterion-over-all-three-fixed-seeds",
        "classificationThreshold": .5, "ranking": "sigmoid-capture-score-times-max0-predicted-successful-time",
        "rankingDoesNotFilterGeometry": True, "dropout": 0., "device": "cpu",
        "developmentOnlyTrainingAuthorized": True, "formalTrainingEligible": False}
INPUT_NAMES = ("context-manifest.json", "dataset-split.json", "feature-schema.json", "vocabularies.json",
               "train-normalization.json", "train.jsonl", "validation.jsonl")
OBSERVER_SOURCES = ("GeneralOrderedBasinObserver.js", "IntermediateFlightObserver.js", "ReuseThenLandingObserver.js")


def load_development_inputs(directory=DATA):
    directory = Path(directory).resolve()
    if directory != DATA.resolve():
        raise ValueError("P37 fixed development source only; no test/sealed source")
    # Do not use the old Dataset constructor: it hashes every split file. Here
    # test.jsonl is not even opened. The manifest's expected hash is metadata only.
    manifest = json.loads((directory / "output-manifest.json").read_text(encoding="utf8"))
    if manifest["contextHash"] != DATA_HASH:
        raise ValueError("P37 source context")
    hashes = {name: file_sha(directory / name) for name in INPUT_NAMES}
    if any(hashes[name] != manifest["files"][name] for name in INPUT_NAMES):
        raise ValueError("P37 development input changed")
    decoded = {name: json.loads((directory / name).read_text(encoding="utf8")) for name in INPUT_NAMES if not name.endswith(".jsonl")}
    context = decoded["context-manifest.json"]
    if digest(context) != DATA_HASH:
        raise ValueError("P37 source context digest")
    for name, expected in context["codeHashes"].items():
        if file_sha(ROOT / "ml" / name) != expected:
            raise ValueError("P37 original tensor codec changed")
    split, normalizer, registry = decoded["dataset-split.json"], decoded["train-normalization.json"], decoded["vocabularies.json"]
    if split["counts"] != {"train": 97, "validation": 36, "test": 17} or registry["validationOrTestUsedToFit"] is not False:
        raise ValueError("P37 split/vocabulary provenance")
    data = {}
    owners = {}
    for role, expected in (("train", 97), ("validation", 36)):
        data[role] = [json.loads(line) for line in (directory / (role + ".jsonl")).read_text(encoding="utf8").splitlines() if line]
        if len(data[role]) != expected or len({g["candidateId"] for g in data[role]}) != expected:
            raise ValueError("P37 development count or duplicate")
        for g in data[role]:
            validate_expanded_graph(g)
            if g["split"] != role or split["assignments"].get(g["candidateId"]) != role or g["candidateId"].startswith("p35-"):
                raise ValueError("P37 test/sealed ID cannot enter development")
            for name in ("taskId", "taskFamilyId", "routeFamilyId", "routeLineageId"):
                for v in (g.get(name), (g.get("ancestry") or {}).get(name)):
                    if v and owners.setdefault(name + ":" + v, role) != role:
                        raise ValueError("P37 lineage leakage")
            if g["labels"]["classificationMask"] != [True, True] or g["unknownCategories"]:
                raise ValueError("P37 incomplete labels or unknown registry categories")
    expected_train = [g["candidateId"] for g in data["train"]]
    if normalizer["fitSplit"] != "train" or normalizer["validationOrTestUsedToFit"] is not False or normalizer["candidateIds"] != expected_train:
        raise ValueError("P37 normalization is not train-only")
    if stable(fit_normalization(data["train"])) != stable(normalizer):
        raise ValueError("P37 train-only normalization recomputation")
    data.update(registry=registry, normalizer=normalizer, inputHashes=hashes, split=split)
    return data


def label_review(data):
    contracts = {}
    for role in ("train", "validation"):
        counts = Counter((g["labelContract"]["observerVersion"], g["labelContract"]["labelVersion"]) for g in data[role])
        contracts[role] = [{"observerVersion": a, "labelVersion": b, "graphs": n} for (a, b), n in sorted(counts.items())]
    known = {"general-ordered-basin-observer-p23-v1", "ordered-intermediate-flight-observer-p25-v1", "ordered-reuse-before-lower-landing-p33-v1"}
    if any(g["labelContract"]["observerVersion"] not in known for role in ("train", "validation") for g in data[role]):
        raise ValueError("P37 unreviewed observer contract")
    return {"version": VERSION, "reviewedObserverSources": {name: file_sha(ROOT / "assets/vendor/motion-design" / name) for name in OBSERVER_SOURCES},
            "commonDevelopmentIntent": "all declared ordered visits/transfers then first qualified MK basin capture within60s",
            "regressionTarget": "successful effective motion time under EACH original frozen observer motion scope",
            "originalContractsIdentical": False, "originalLabelsRewritten": False,
            "reviewConclusion": "limited-development-joint-intent-only-not-proof-of-universal-identical-targets",
            "perContractValidationMandatory": True, "contracts": contracts,
            "failureTypeAuxiliaryTrained": False, "failureTypeReason": "train has captured/timeout only; preserve unseen validation wrong-order labels but do not pretend the class was trained",
            "observedFailureTimesUsedAsSuccessfulTargets": False, "scoreInvented": False,
            "statisticalReadinessGatesRemainFalse": True, "formalTrainingEligible": False}


class DevelopmentDataset(Dataset):
    def __init__(self, rows, role):
        if role not in ("train", "validation") or any(g["split"] != role for g in rows):
            raise ValueError("P37 development roles only")
        self.rows, self.split = rows, role

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def loader(rows, role, seed, batch_size=16):
    return DataLoader(DevelopmentDataset(rows, role), batch_size=batch_size, shuffle=role == "train", num_workers=0,
                      collate_fn=collate_expanded, generator=torch.Generator().manual_seed(seed + 101))


class CompleteRouteModel(nn.Module):
    def __init__(self, method, registry, hidden=32, rounds=2):
        super().__init__()
        if method not in METHODS:
            raise ValueError("P37 unknown fixed method")
        self.method, self.rounds = method, rounds
        if method == "global-mlp":
            self.global_network = nn.Sequential(nn.Linear(len(FEATURES["global"]), hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.head = nn.Linear(hidden, 3)
        else:
            self.model_embedding = nn.Embedding(len(registry["modelName"]), 8)
            self.mode_embedding = nn.Embedding(len(registry["modeId"]), 8)
            self.entity = nn.Linear(len(FEATURES["entity"]) + 8, hidden)
            self.channel = nn.Linear(len(FEATURES["channel"]) + 8 + hidden, hidden)
            self.visit = nn.Linear(len(FEATURES["visit"]) + hidden, hidden)
            if method == "gnn-edge":
                self.type_embedding = nn.Embedding(len(registry["connectionType"]), 4)
                self.edge = nn.Linear(len(FEATURES["edge"]) + 4, hidden)
            self.updates = nn.ModuleList(nn.Linear(hidden * 3, hidden) for _ in range(rounds))
            self.head = nn.Sequential(nn.Linear(hidden + len(FEATURES["global"]), hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, batch):
        if self.method == "global-mlp":
            y = self.head(self.global_network(batch["global_x"]))
        else:
            entity = torch.relu(self.entity(torch.cat([batch["entity_x"], self.model_embedding(batch["entity_model"])], 1)))
            channel = torch.relu(self.channel(torch.cat([batch["channel_x"], self.mode_embedding(batch["channel_mode"]), entity[batch["channel_entity"]]], 1)))
            visit = torch.relu(self.visit(torch.cat([batch["visit_x"], channel[batch["visit_channel"]]], 1)))
            src, dst = batch["edge_index"]
            edge = self.edge(torch.cat([batch["edge_x"], self.type_embedding(batch["edge_type"])], 1)) if self.method == "gnn-edge" else None
            for update in self.updates:
                adjacent = torch.zeros_like(visit)
                adjacent.index_add_(0, dst, visit[src] + edge if edge is not None else visit[src])
                shared = torch.zeros_like(entity); shared.index_add_(0, batch["visit_entity"], visit)
                count = torch.bincount(batch["visit_entity"], minlength=len(entity)).clamp_min(1).unsqueeze(1)
                visit = torch.relu(update(torch.cat([visit, adjacent, (shared / count)[batch["visit_entity"]]], 1)))
            n = len(batch["global_x"])
            pooled = visit.new_zeros((n, visit.shape[1])); pooled.index_add_(0, batch["visit_batch"], visit)
            counts = torch.bincount(batch["visit_batch"], minlength=n).clamp_min(1).unsqueeze(1)
            supports = entity.new_zeros((n, entity.shape[1])); supports.index_add_(0, batch["entity_batch"], entity)
            ec = torch.bincount(batch["entity_batch"], minlength=n).clamp_min(1).unsqueeze(1)
            y = self.head(torch.cat([pooled / counts + supports / ec, batch["global_x"]], 1))
        return {"capture": y[:, 0], "time": y[:, 1], "length": y[:, 2]}


def train_class_weights(rows):
    counts = Counter(g["labels"]["classification"][0] for g in rows)
    if not counts[0] or not counts[1] or any(g["split"] != "train" for g in rows):
        raise ValueError("P37 class weights require both TRAIN classes")
    return [len(rows) / (2 * counts[i]) for i in (0, 1)]


def losses(output, batch, weights, include_aux=True):
    valid = batch["classification_mask"][:, 0]
    targets = batch["classification"][:, 0].float()
    ce = nn.functional.binary_cross_entropy_with_logits(output["capture"], targets, reduction="none")
    sample_weights = torch.tensor(weights, dtype=ce.dtype)[targets.long()]
    capture = (ce * sample_weights)[valid].mean()
    mask = batch["regression_mask"][:, 0]
    time = ((output["time"][mask] - batch["regression"][mask, 0]) ** 2).mean() if mask.any() else output["time"].sum() * 0
    lm = batch["regression_mask"][:, 1]
    length = ((output["length"][lm] - batch["regression"][lm, 1]) ** 2).mean() if lm.any() else output["length"].sum() * 0
    return capture + time + (.25 * length if include_aux else 0), {"capture": capture, "time": time, "length": length}


def predictions(model, rows, normalizer, seed=SEEDS[0]):
    model.eval(); result = []; offset = 0
    with torch.no_grad():
        for batch in loader(rows, "validation", seed):
            output = model(batch)
            if not all(torch.isfinite(v).all() for v in output.values()):
                raise ValueError("P37 nonfinite prediction")
            probabilities = torch.sigmoid(output["capture"]).tolist()
            for i, probability in enumerate(probabilities):
                graph = rows[offset + i]
                t, length = float(output["time"][i]), float(output["length"][i])
                seconds = t * normalizer["regressions"][0]["std"][0] + normalizer["regressions"][0]["mean"][0]
                distance = length * normalizer["regressions"][1]["std"][0] + normalizer["regressions"][1]["mean"][0]
                result.append({"candidateId": graph["candidateId"], "taskId": graph["taskId"], "routeFamilyId": graph["routeFamilyId"],
                               "sourcePhase": graph["sourcePhase"], "labelContract": graph["labelContract"],
                               "captureLogit": float(output["capture"][i]), "captureScoreSigmoid": probability,
                               "predictedNormalizedTime": t, "predictedNormalizedLength": length,
                               "predictedSuccessfulMotionTime": seconds, "predictedSuccessfulTrajectoryLength": distance,
                               "rankingProxy": probability * max(0., seconds)})
            offset += len(probabilities)
    validate_predictions(result, rows)
    return result


def validate_predictions(predicted, rows):
    finite(predicted)
    if len(predicted) != len(rows) or len({p["candidateId"] for p in predicted}) != len(rows) or [p["candidateId"] for p in predicted] != [g["candidateId"] for g in rows]:
        raise ValueError("P37 prediction identity/order/coverage")
    if any(not 0 <= p["captureScoreSigmoid"] <= 1 for p in predicted):
        raise ValueError("P37 capture score range")
    return True


def selection_score(predicted, rows, weights):
    validate_predictions(predicted, rows)
    output = {"capture": torch.tensor([p["captureLogit"] for p in predicted], dtype=torch.float64),
              "time": torch.tensor([p["predictedNormalizedTime"] for p in predicted], dtype=torch.float64),
              "length": torch.tensor([p["predictedNormalizedLength"] for p in predicted], dtype=torch.float64)}
    batch = collate_expanded(rows)
    value, terms = losses(output, batch, weights, include_aux=False)
    return {"value": float(value), "capture": float(terms["capture"]), "time": float(terms["time"])}


def average_ranks(values):
    ordered = sorted(range(len(values)), key=lambda i: values[i]); result = [0.] * len(values); start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for i in ordered[start:end]:
            result[i] = (start + 1 + end) / 2
        start = end
    return result


def correlation(a, b):
    if len(a) < 2:
        return None
    am, bm = math.fsum(a) / len(a), math.fsum(b) / len(b)
    av, bv = math.fsum((v - am) ** 2 for v in a), math.fsum((v - bm) ** 2 for v in b)
    return math.fsum((x - am) * (y - bm) for x, y in zip(a, b)) / math.sqrt(av * bv) if av > 0 and bv > 0 else None


def capture_metrics(labels, scores, threshold=.5):
    pairs = list(zip(labels, scores)); n = len(pairs)
    tp = sum(y == 1 and p >= threshold for y, p in pairs); tn = sum(y == 0 and p < threshold for y, p in pairs)
    fp = sum(y == 0 and p >= threshold for y, p in pairs); fn = sum(y == 1 and p < threshold for y, p in pairs)
    positive, negative = tp + fn, tn + fp
    precision, recall = tp / (tp + fp) if tp + fp else 0., tp / positive if positive else None
    auc = sum((a > b) + .5 * (a == b) for y, a in pairs if y for z, b in pairs if not z) / (positive * negative) if positive and negative else None
    ap = None
    if positive:
        ap, prev_recall, seen, hits = 0., 0., 0, 0
        for value in sorted(set(scores), reverse=True):
            group = [y for y, p in pairs if p == value]; seen += len(group); hits += sum(group)
            current = hits / positive; ap += (current - prev_recall) * hits / seen; prev_recall = current
    return {"n": n, "positive": positive, "negative": negative, "threshold": threshold, "accuracy": (tp + tn) / n if n else None,
            "balancedAccuracy": .5 * (tp / positive + tn / negative) if positive and negative else None,
            "precision": precision, "recall": recall, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            "rocAuc": auc, "averagePrecisionTieGrouped": ap, "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            "sigmoidScoreIsNotCalibratedPhysicalProbability": True}


def regression_metrics(actual, predicted):
    if not actual:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None, "spearman": None}
    errors = [a - b for a, b in zip(actual, predicted)]
    return {"n": len(actual), "mae": math.fsum(abs(v) for v in errors) / len(errors),
            "rmse": math.sqrt(math.fsum(v * v for v in errors) / len(errors)), "pearson": correlation(actual, predicted),
            "spearman": correlation(average_ranks(actual), average_ranks(predicted))}


def route_selection(predicted, rows):
    grouped = defaultdict(list)
    for p, graph in zip(predicted, rows):
        raw = graph["labels"]["raw"]
        grouped[graph["taskId"]].append({"candidateId": p["candidateId"], "proxy": p["rankingProxy"], "captured": raw["captureLabel"],
                                        "utility": raw["effectiveMotionTime"] if raw["captureLabel"] else 0.})
    result = []
    for task, candidates in sorted(grouped.items()):
        ranked = sorted(candidates, key=lambda p: (-p["proxy"], p["candidateId"])); top = ranked[:3]
        oracle = max(p["utility"] for p in candidates); regret = oracle - ranked[0]["utility"]
        result.append({"taskId": task, "candidates": len(candidates), "topKActual": len(top), "top1Id": ranked[0]["candidateId"],
                       "top1Captured": bool(ranked[0]["captured"]), "top3AnyCaptured": any(p["captured"] for p in top),
                       "top1RealizedSuccessfulTime": ranked[0]["utility"], "top3BestRealizedSuccessfulTime": max(p["utility"] for p in top),
                       "oracleBestSuccessfulTimeWithinThisCandidatePool": oracle, "regretSeconds": regret,
                       "withinTaskSpearman": correlation(average_ranks([p["proxy"] for p in candidates]), average_ranks([p["utility"] for p in candidates]))})
    mean = lambda key: math.fsum(float(p[key]) for p in result) / len(result) if result else None
    return {"tasks": len(result), "top1CaptureRate": mean("top1Captured"), "top3AnyCaptureRate": mean("top3AnyCaptured"),
            "meanRegretSeconds": mean("regretSeconds"), "meanTop1RealizedSuccessfulTime": mean("top1RealizedSuccessfulTime"),
            "meanTop3BestRealizedSuccessfulTime": mean("top3BestRealizedSuccessfulTime"), "perTask": result,
            "utilityDefinition": "captured ? original effectiveMotionTime : 0; evaluation-only derived utility, not a replacement label",
            "noGlobalOptimalityClaim": True}


def evaluate(predicted, rows, weights):
    validate_predictions(predicted, rows)
    eligible = [(p, g) for p, g in zip(predicted, rows) if g["labels"]["regressionMask"][0]]
    result = {"capture": capture_metrics([g["labels"]["raw"]["captureLabel"] for g in rows], [p["captureScoreSigmoid"] for p in predicted]),
              "successfulTime": regression_metrics([g["labels"]["raw"]["effectiveMotionTime"] for p, g in eligible], [p["predictedSuccessfulMotionTime"] for p, g in eligible]),
              "successfulLength": regression_metrics([g["labels"]["raw"]["trajectoryLength"] for p, g in eligible], [p["predictedSuccessfulTrajectoryLength"] for p, g in eligible]),
              "selectionCriterion": selection_score(predicted, rows, weights), "routeSelection": route_selection(predicted, rows)}
    groups = defaultdict(list)
    for i, g in enumerate(rows):
        groups[g["labelContract"]["observerVersion"] + "|" + g["labelContract"]["labelVersion"]].append(i)
    result["perOriginalContract"] = {key: {"graphs": len(indices), "capture": capture_metrics([rows[i]["labels"]["raw"]["captureLabel"] for i in indices], [predicted[i]["captureScoreSigmoid"] for i in indices]),
        "successfulTime": regression_metrics([rows[i]["labels"]["raw"]["effectiveMotionTime"] for i in indices if rows[i]["labels"]["regressionMask"][0]],
                                              [predicted[i]["predictedSuccessfulMotionTime"] for i in indices if rows[i]["labels"]["regressionMask"][0]])} for key, indices in groups.items()}
    finite(result)
    return result


def constant_baselines(data):
    mean_time = data["normalizer"]["regressions"][0]["mean"][0]; mean_length = data["normalizer"]["regressions"][1]["mean"][0]
    weights = train_class_weights(data["train"])
    frequency = sum(g["labels"]["raw"]["captureLabel"] for g in data["train"]) / len(data["train"])
    result = {}
    for name, probability in (("train-frequency-mean", frequency), ("balanced-constant-mean", .5)):
        predicted = [{"candidateId": g["candidateId"], "taskId": g["taskId"], "captureLogit": math.log(probability / (1 - probability)),
                      "captureScoreSigmoid": probability, "predictedNormalizedTime": 0., "predictedNormalizedLength": 0.,
                      "predictedSuccessfulMotionTime": mean_time, "predictedSuccessfulTrajectoryLength": mean_length,
                      "rankingProxy": probability * max(0., mean_time)} for g in data["validation"]]
        result[name] = {"fitSplit": "train-only", "optimizerSteps": 0, "metrics": evaluate(predicted, data["validation"], weights), "predictions": predicted}
    return result


def tensor_state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous().clone()
        h.update(stable([name, str(tensor.dtype), list(tensor.shape)]).encode("utf8"))
        h.update(bytes(tensor.untyped_storage()))
    return h.hexdigest()
