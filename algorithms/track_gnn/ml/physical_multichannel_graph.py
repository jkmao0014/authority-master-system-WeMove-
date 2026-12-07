"""P30 development-only entity/channel/visit graphs. No training loop or Rapier invocation."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

VERSION = "physical-multichannel-graph-p30-v1"
SEED = 20261020
SPLITS = ("train", "validation", "test")
STOCK_MODELS = [f"{i}.glb" for i in range(1, 13)] + ["MK.glb"]
REGRESSIONS = ["successfulEffectiveMotionTime", "successfulTrajectoryLength", "observedEffectiveMotionTime", "observedTrajectoryLength"]
FEATURES = {
    "entity": ["x", "baseLayer", "z", "relativeX", "relativeY", "relativeZ", "sinRotation", "cosRotation", "isSupport", "isStartEntity", "isMK", "plannedVisitCount"],
    "channel": ["inputX", "inputHeight", "inputZ", "outputX", "outputHeight", "outputZ", "relativeInputX", "relativeInputY", "relativeInputZ", "sinRotation", "cosRotation", "inputDirX", "inputDirZ", "outputDirX", "outputDirZ", "hasOutput", "isMK"],
    "visit": ["sequenceIndex", "normalizedSequencePosition", "isStartVisit", "isMK", "entityVisitOrdinal", "entityVisitCount", "isReusedEntityVisit"],
    "edge": ["portDistance", "signedHeightDifference", "directionErrorDegrees", "hardConstraintKnown", "hardConstraintPassed", "isForwardSequence", "isContact", "isPassiveFlight"],
    "global": ["workspaceCols", "workspaceRows", "workspaceLayers"] + ["inventory:" + m for m in STOCK_MODELS] + ["used:" + m for m in STOCK_MODELS]
        + ["functionalEntities", "supportEntities", "visitsIncludingMK", "plannedReusedEntities", "functionalInventoryUtilization"]
        + ["gravity", "friction", "restitution", "mass", "radius", "initialSpeed", "timeStep", "maxTime"] + ["initialX", "initialY", "initialZ"],
}
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode("utf8")).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite graph or label")
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite(child)


def lineage_keys(candidate):
    return {name + ":" + value for name in ("taskFamilyId", "routeFamilyId", "routeLineageId")
            for value in (candidate.get(name), candidate.get("ancestry", {}).get(name)) if value}


def make_split(groups, candidate_ids, seed=SEED):
    """Size-only DP; neither outcomes nor model performance are accepted as arguments."""
    all_ids = [item for group in groups for item in group["candidateIds"]]
    if len(all_ids) != len(candidate_ids) or len(set(all_ids)) != len(all_ids) or set(all_ids) != set(candidate_ids):
        raise ValueError("invalid connected-group coverage")
    ordered = sorted(groups, key=lambda group: digest([seed, group["groupId"]]))
    states = {(0, 0): ()}
    for group in ordered:
        size = len(group["candidateIds"])
        following = {}
        for (train, val), assignment in states.items():
            for split, coordinates in enumerate(((train + size, val), (train, val + size), (train, val))):
                following.setdefault(coordinates, assignment + (split,))
        states = following
    target = (84, 18, 18)
    def objective(item):
        (train, val), assignment = item
        counts = (train, val, len(candidate_ids) - train - val)
        if min(counts) == 0:
            return (float("inf"), 0, 0, assignment)
        return (sum((a - b) ** 2 for a, b in zip(counts, target)), abs(train - target[0]), abs(val - target[1]), assignment)
    _, assignment = min(states.items(), key=objective)
    assignments = {candidate_id: SPLITS[index] for group, index in zip(ordered, assignment) for candidate_id in group["candidateIds"]}
    return {"version": VERSION, "seed": seed, "purpose": "already-observed-development-family-holdouts-not-independent-paper-test",
            "algorithm": "label-blind-connected-component-size-DP-70-15-15-v1", "targetCounts": dict(zip(SPLITS, target)),
            "counts": dict(Counter(assignments.values())), "assignments": assignments,
            "groups": [{"groupId": group["groupId"], "candidateIds": group["candidateIds"], "split": SPLITS[index]} for group, index in zip(ordered, assignment)],
            "physicalLabelsUsedForSelection": False, "formalTrainingEligible": False}


def validate_split(source, split):
    ids = [row["planning"]["candidate"]["candidateId"] for row in source["rows"]]
    if len(ids) != 120 or len(set(ids)) != 120 or set(split["assignments"]) != set(ids):
        raise ValueError("split candidate mismatch")
    owners = {}
    for row in source["rows"]:
        candidate = row["planning"]["candidate"]
        name = split["assignments"][candidate["candidateId"]]
        if name not in SPLITS:
            raise ValueError("unknown split")
        for key in lineage_keys(candidate) | {"taskId:" + candidate["taskId"]}:
            if owners.setdefault(key, name) != name:
                raise ValueError("lineage leakage: " + key)
    for group in source["groups"]:
        if len({split["assignments"][item] for item in group["candidateIds"]}) != 1:
            raise ValueError("connected-group leakage")
    return True


def lookup(value, vocabulary, unknowns, kind):
    if value in vocabulary:
        return vocabulary.index(value)
    unknowns.append({"kind": kind, "value": value})
    return 0


def graph_from_row(row, physics, registry, split_name):
    planning, label = row["planning"], row["label"]
    candidate = planning["candidate"]
    graph = candidate["graph"]
    entities = graph["entities"]
    entity_ids = [entity["instanceId"] for entity in entities]
    if len(set(entity_ids)) != len(entity_ids):
        raise ValueError("duplicate entity")
    by_channel = {node["channelId"]: node for node in graph["nodes"]}
    sequence = candidate["walk"] + [candidate["endChannelId"]]
    nodes = [by_channel[channel_id] for channel_id in sequence]
    if sum(entity["modelName"] == "MK.glb" for entity in entities) != 1 or not nodes[-1]["terminal"]:
        raise ValueError("MK must exist exactly once and terminate route")
    if len({node["physicalChannelId"] for node in nodes}) != len(nodes):
        raise ValueError("repeated physical hole")
    counts = Counter(node["instanceId"] for node in nodes)
    origin = entities[entity_ids.index(nodes[0]["instanceId"])]
    origin_point = nodes[0]["input"]
    unknowns = []
    x_entity, model_ids, used = [], [], Counter(entity["modelName"] for entity in entities)
    if dict(used) != graph["inventoryUsage"] or any(n > graph["inventory"].get(model, 0) for model, n in used.items()):
        raise ValueError("inventory not counted by physical entity")
    for entity in entities:
        x_entity.append([entity["col"] + .5, entity["layer"], entity["row"] + .5,
                         entity["col"] - origin["col"], entity["layer"] - origin["layer"], entity["row"] - origin["row"],
                         math.sin(entity["rotation"]), math.cos(entity["rotation"]), int(entity["modelName"] == "1.glb"),
                         int(entity["instanceId"] == nodes[0]["instanceId"]), int(entity["modelName"] == "MK.glb"), counts[entity["instanceId"]]])
        model_ids.append(lookup(entity["modelName"], registry["modelName"], unknowns, "modelName"))
    x_channel, mode_ids, channel_entity = [], [], []
    for node in nodes:
        input_point, output = node["input"], node.get("output") or node["input"]
        incoming = DIRS[node["mode"]["inputTravelDir"]]
        outgoing = DIRS[node["mode"]["outputDir"]] if node["mode"].get("outputDir") is not None else (0, 0)
        entity = entities[entity_ids.index(node["instanceId"])]
        x_channel.append([input_point["x"], input_point["y"], input_point["z"], output["x"], output["y"], output["z"],
                          input_point["x"] - origin_point["x"], input_point["y"] - origin_point["y"], input_point["z"] - origin_point["z"],
                          math.sin(entity["rotation"]), math.cos(entity["rotation"]), *incoming, *outgoing, int(node.get("output") is not None), int(node["terminal"])])
        mode_ids.append(lookup(node["modeId"], registry["modeId"], unknowns, "modeId"))
        channel_entity.append(entity_ids.index(node["instanceId"]))
    x_visit, ordinal = [], Counter()
    for index, node in enumerate(nodes):
        occurrence = ordinal[node["instanceId"]]
        x_visit.append([index, index / max(1, len(nodes) - 1), int(index == 0), int(node["terminal"]), occurrence, counts[node["instanceId"]], int(occurrence > 0)])
        ordinal[node["instanceId"]] += 1
    edges = {(edge["from"], edge["to"]): edge for edge in graph["edges"]}
    edge_index, x_edge, edge_types = [], [], []
    for index, (a, b) in enumerate(zip(nodes, nodes[1:])):
        edge = edges.get((a["channelId"], b["channelId"]))
        contact = edge is not None
        if not contact:
            registered = any(t["from"] == a["channelId"] and t["to"] == b["channelId"] for t in candidate.get("intermediateTransfers", []))
            registered |= index == len(nodes) - 2 and candidate["terminalTransfer"]["type"] == "passive-flight"
            if not registered:
                raise ValueError("unregistered transfer")
        kind = "port-contact" if contact else "passive-flight"
        out = a["output"]
        distance = math.dist([out[k] for k in ("x", "y", "z")], [b["input"][k] for k in ("x", "y", "z")])
        delta = abs(a["mode"]["outputDir"] - b["mode"]["inputTravelDir"])
        hard = edge["geometry"]["hardConstraintPassed"] if contact else None
        if contact and hard is not True:
            raise ValueError("invalid hard contact")
        x_edge.append([distance, b["input"]["y"] - out["y"], min(delta, 4 - delta) * 90, int(hard is not None), int(hard is True), 1, int(contact), int(not contact)])
        edge_index.append([index, index + 1])
        edge_types.append(lookup(kind, registry["connectionType"], unknowns, "connectionType"))
    inventory = graph["inventory"]
    functional = sum(entity["modelName"] != "1.glb" for entity in entities)
    denominator = sum(inventory.get(name, 0) for name in STOCK_MODELS if name != "1.glb")
    global_x = [graph["workspace"][key] for key in ("cols", "rows", "layers")] + [inventory.get(name, 0) for name in STOCK_MODELS] + [used[name] for name in STOCK_MODELS]
    global_x += [functional, used["1.glb"], len(nodes), sum(count > 1 for count in counts.values()), functional / max(1, denominator)]
    global_x += [physics[key] for key in ("gravityCells", "friction", "restitution", "mass", "radiusCells", "initialSpeedCells", "timeStep", "maxTime")]
    global_x += [planning["release"]["initialPosition"][key] for key in ("x", "y", "z")]
    evaluation = label.get("evaluation") or {}
    valid = label["runStatus"] == "completed" and evaluation.get("labelMask") is True
    captured = valid and evaluation["captured"]
    termination = evaluation.get("termination")
    failure_id = lookup(termination, registry["failureType"], unknowns, "failureType") if valid else 0
    effective, length = evaluation.get("effectiveMotionTime"), evaluation.get("trajectoryLength")
    regression = [effective, length, effective, length] if valid else [None] * 4
    regression_mask = [bool(captured), bool(captured), bool(valid), bool(valid)]
    result = {"version": VERSION, "candidateId": candidate["candidateId"], "taskId": candidate["taskId"],
              "taskFamilyId": candidate["taskFamilyId"], "routeFamilyId": candidate["routeFamilyId"], "routeLineageId": candidate["routeLineageId"],
              "ancestry": candidate["ancestry"], "split": split_name, "sourcePhysicalContextHash": label["physicalContextHash"],
              "sourceEnvelope": label["sourceEnvelope"], "sourceEnvelopeSHA256": label["sourceEnvelopeSHA256"],
              "entityIds": entity_ids, "channelIds": sequence, "physicalChannelIds": [node["physicalChannelId"] for node in nodes],
              "x_raw": {"entity": x_entity, "channel": x_channel, "visit": x_visit, "edge": x_edge, "global": global_x},
              "entity_model": model_ids, "channel_mode": mode_ids, "channel_entity": channel_entity,
              "visit_channel": list(range(len(nodes))), "visit_entity": channel_entity, "edge_index": edge_index, "edge_type": edge_types,
              "labels": {"raw": {"captureLabel": evaluation.get("captureLabel") if valid else None, "effectiveMotionTime": effective, "trajectoryLength": length,
                                  "elapsedTime": evaluation.get("elapsedTime"), "termination": termination, "runStatus": label["runStatus"],
                                  "effectiveMotionTimeCensored": evaluation.get("effectiveMotionTimeCensored", False)},
                         "classification": [int(captured), failure_id], "classificationMask": [bool(valid), bool(valid and failure_id != 0)],
                         "regressionRaw": regression, "regressionMask": regression_mask},
              "unknownCategories": unknowns, "formalTrainingEligible": False}
    validate_graph(result)
    return result


def validate_graph(graph):
    finite(graph)
    if graph.get("version") != VERSION:
        raise ValueError("graph schema version")
    for kind, names in FEATURES.items():
        values = graph["x_raw"][kind]
        if kind == "global":
            if len(values) != len(names):
                raise ValueError("global feature dimension")
        elif not values or any(len(row) != len(names) for row in values):
            raise ValueError("node/edge feature dimension: " + kind)
    ne, nc, nv = [len(graph["x_raw"][kind]) for kind in ("entity", "channel", "visit")]
    if len(graph["edge_index"]) != nv - 1 or nc != nv or len(graph["channel_entity"]) != nc:
        raise ValueError("entity/channel/visit counts")
    for key, count in (("entityIds", ne), ("entity_model", ne), ("channelIds", nc), ("physicalChannelIds", nc),
                       ("channel_mode", nc), ("visit_entity", nv), ("visit_channel", nv), ("edge_type", nv - 1)):
        if len(graph[key]) != count:
            raise ValueError("relation or categorical count: " + key)
    for key, count in (("channel_entity", ne), ("visit_entity", ne), ("visit_channel", nc)):
        if any(not isinstance(index, int) or not 0 <= index < count for index in graph[key]):
            raise ValueError("membership index")
    if graph["edge_index"] != [[i, i + 1] for i in range(nv - 1)] or len(set(graph["physicalChannelIds"])) != nc:
        raise ValueError("sequence edge or repeated hole")
    if any(graph["channel_entity"][channel] != entity for channel, entity in zip(graph["visit_channel"], graph["visit_entity"])):
        raise ValueError("inconsistent visit ownership")
    if sum(row[9] for row in graph["x_raw"]["entity"]) != 1 or sum(row[10] for row in graph["x_raw"]["entity"]) != 1:
        raise ValueError("unique start/MK")
    labels = graph["labels"]
    if len(labels["classification"]) != 2 or len(labels["classificationMask"]) != 2 or len(labels["regressionRaw"]) != 4 or len(labels["regressionMask"]) != 4:
        raise ValueError("label dimensions")
    if labels["raw"]["runStatus"] != "completed" and (any(labels["classificationMask"]) or any(labels["regressionMask"])):
        raise ValueError("unmasked non-result")
    if labels["raw"]["effectiveMotionTimeCensored"] and any(labels["regressionMask"][:2]):
        raise ValueError("timeout used as successful time")
    return True


def moments(rows, dimension):
    if not rows:
        raise ValueError("empty train-only normalization fit")
    means = [math.fsum(row[i] for row in rows) / len(rows) for i in range(dimension)]
    stds = [math.sqrt(math.fsum((row[i] - means[i]) ** 2 for row in rows) / len(rows)) for i in range(dimension)]
    return {"count": len(rows), "mean": means, "std": [std if std > 1e-12 else 1. for std in stds]}


def fit_normalization(graphs):
    if not graphs or any(graph["split"] != "train" for graph in graphs):
        raise ValueError("normalization requires train only")
    features = {}
    for kind, names in FEATURES.items():
        rows = [graph["x_raw"][kind] for graph in graphs] if kind == "global" else [row for graph in graphs for row in graph["x_raw"][kind]]
        features[kind] = moments(rows, len(names))
    labels = []
    for i in range(4):
        labels.append(moments([[graph["labels"]["regressionRaw"][i]] for graph in graphs if graph["labels"]["regressionMask"][i]], 1))
    return {"fitSplit": "train", "candidateIds": [graph["candidateId"] for graph in graphs], "features": features, "regressions": labels,
            "validationOrTestUsedToFit": False}


def normalize(graph, parameters):
    result = json.loads(stable(graph))
    def transform(row, stats):
        return [(value - mean) / std for value, mean, std in zip(row, stats["mean"], stats["std"])]
    result["x"] = {kind: transform(result["x_raw"][kind], parameters["features"][kind]) if kind == "global"
                   else [transform(row, parameters["features"][kind]) for row in result["x_raw"][kind]] for kind in FEATURES}
    result["labels"]["regressionNormalized"] = [((value - stats["mean"][0]) / stats["std"][0]) if mask else 0.
        for value, mask, stats in zip(result["labels"]["regressionRaw"], result["labels"]["regressionMask"], parameters["regressions"])]
    finite(result)
    return result


class PhysicalGraphDataset(Dataset):
    def __init__(self, directory, split):
        if split not in SPLITS:
            raise ValueError("unknown split")
        self.directory, self.split = Path(directory), split
        manifest = json.loads((self.directory / "output-manifest.json").read_text(encoding="utf8"))
        for name, expected in manifest["files"].items():
            if file_sha(self.directory / name) != expected:
                raise ValueError("dataset hash mismatch: " + name)
        context = json.loads((self.directory / "context-manifest.json").read_text(encoding="utf8"))
        if digest(context) != manifest["contextHash"]:
            raise ValueError("dataset context mismatch")
        filename = split + ".jsonl"
        if file_sha(self.directory / filename) != manifest["files"][filename]:
            raise ValueError("dataset hash mismatch")
        self.rows = [json.loads(line) for line in (self.directory / filename).read_text(encoding="utf8").splitlines() if line]
        for row in self.rows:
            validate_graph(row)
            if row["split"] != split:
                raise ValueError("dataset split mismatch")
        registry = json.loads((self.directory / "vocabularies.json").read_text(encoding="utf8"))
        for row in self.rows:
            for key, vocabulary in (("entity_model", "modelName"), ("channel_mode", "modeId"), ("edge_type", "connectionType")):
                if any(not isinstance(index, int) or not 0 <= index < len(registry[vocabulary]) for index in row[key]):
                    raise ValueError("categorical encoding out of bounds")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate_graphs(rows):
    result = {"candidateId": [r["candidateId"] for r in rows], "taskId": [r["taskId"] for r in rows], "routeFamilyId": [r["routeFamilyId"] for r in rows]}
    chunks = {key: [] for key in ("entity", "channel", "visit", "edge")}
    memberships = {key: [] for key in ("channel_entity", "visit_entity", "visit_channel")}
    batches = {key: [] for key in ("entity", "channel", "visit")}
    edge_indices, offsets = [], {key: 0 for key in ("entity", "channel", "visit")}
    entity_ptr = [0]
    for batch_index, row in enumerate(rows):
        validate_graph(row)
        for kind in chunks:
            chunks[kind].extend(row["x"][kind])
        for key, kind in (("channel_entity", "entity"), ("visit_entity", "entity"), ("visit_channel", "channel")):
            memberships[key].extend(index + offsets[kind] for index in row[key])
        edge_indices.extend([[a + offsets["visit"], b + offsets["visit"]] for a, b in row["edge_index"]])
        for kind in offsets:
            count = len(row["x"][kind])
            batches[kind].extend([batch_index] * count)
            offsets[kind] += count
        entity_ptr.append(offsets["entity"])
    result.update({kind + "_x": torch.tensor(values, dtype=torch.float32) for kind, values in chunks.items()})
    result.update({key: torch.tensor(values, dtype=torch.long) for key, values in memberships.items()})
    result.update({kind + "_batch": torch.tensor(values, dtype=torch.long) for kind, values in batches.items()})
    for key in ("entity_model", "channel_mode", "edge_type"):
        result[key] = torch.tensor([value for row in rows for value in row[key]], dtype=torch.long)
    result["edge_index"] = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    result["global_x"] = torch.tensor([row["x"]["global"] for row in rows], dtype=torch.float32)
    result["classification"] = torch.tensor([row["labels"]["classification"] for row in rows], dtype=torch.long)
    result["classification_mask"] = torch.tensor([row["labels"]["classificationMask"] for row in rows], dtype=torch.bool)
    result["regression"] = torch.tensor([row["labels"]["regressionNormalized"] for row in rows], dtype=torch.float32)
    result["regression_mask"] = torch.tensor([row["labels"]["regressionMask"] for row in rows], dtype=torch.bool)
    result["entity_ptr"] = torch.tensor(entity_ptr, dtype=torch.long)
    return result


def make_loader(dataset, batch_size=4, shuffle=None, seed=SEED):
    if shuffle is None:
        shuffle = dataset.split == "train"
    if dataset.split != "train" and shuffle:
        raise ValueError("validation/test order must stay fixed")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_graphs, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


class PhysicalInterfaceSmokeGNN(nn.Module):
    def __init__(self, registry, hidden=24):
        super().__init__()
        self.model_embedding = nn.Embedding(len(registry["modelName"]), 8)
        self.mode_embedding = nn.Embedding(len(registry["modeId"]), 8)
        self.entity = nn.Linear(len(FEATURES["entity"]) + 8, hidden)
        self.channel = nn.Linear(len(FEATURES["channel"]) + 8 + hidden, hidden)
        self.visit = nn.Linear(len(FEATURES["visit"]) + hidden, hidden)
        self.edge = nn.Linear(len(FEATURES["edge"]), hidden)
        self.message = nn.Linear(hidden * 3, hidden)
        self.capture = nn.Linear(hidden + len(FEATURES["global"]), 1)
        self.regression = nn.Linear(hidden + len(FEATURES["global"]), 4)
        self.failure = nn.Linear(hidden + len(FEATURES["global"]), len(registry["failureType"]))

    def forward(self, batch):
        entity = torch.relu(self.entity(torch.cat([batch["entity_x"], self.model_embedding(batch["entity_model"])], dim=1)))
        channel = torch.relu(self.channel(torch.cat([batch["channel_x"], self.mode_embedding(batch["channel_mode"]), entity[batch["channel_entity"]]], dim=1)))
        visit = torch.relu(self.visit(torch.cat([batch["visit_x"], channel[batch["visit_channel"]]], dim=1)))
        aggregate = torch.zeros_like(visit)
        src, dst = batch["edge_index"]
        aggregate.index_add_(0, dst, visit[src] + self.edge(batch["edge_x"]))
        by_entity = torch.zeros_like(entity)
        by_entity.index_add_(0, batch["visit_entity"], visit)
        visit = torch.relu(self.message(torch.cat([visit, aggregate, by_entity[batch["visit_entity"]]], dim=1)))
        size = batch["global_x"].shape[0]
        pooled = visit.new_zeros((size, visit.shape[1]))
        pooled.index_add_(0, batch["visit_batch"], visit)
        counts = torch.bincount(batch["visit_batch"], minlength=size).clamp_min(1).unsqueeze(1)
        # Include support entities too, even though they do not contain a planned channel.
        entity_pooled = entity.new_zeros((size, entity.shape[1]))
        entity_pooled.index_add_(0, batch["entity_batch"], entity)
        entity_counts = torch.bincount(batch["entity_batch"], minlength=size).clamp_min(1).unsqueeze(1)
        combined = torch.cat([pooled / counts + entity_pooled / entity_counts, batch["global_x"]], dim=1)
        return {"capture": self.capture(combined).squeeze(1), "regression": self.regression(combined), "failure": self.failure(combined)}


def masked_multitask_loss(output, batch):
    terms = []
    capture_mask, failure_mask = batch["classification_mask"].unbind(1)
    if capture_mask.any():
        terms.append(nn.functional.binary_cross_entropy_with_logits(output["capture"][capture_mask], batch["classification"][capture_mask, 0].float()))
    if failure_mask.any():
        terms.append(nn.functional.cross_entropy(output["failure"][failure_mask], batch["classification"][failure_mask, 1]))
    mask = batch["regression_mask"]
    if mask.any():
        terms.append(((output["regression"] - batch["regression"])[mask] ** 2).mean())
    if not terms:
        raise ValueError("no valid labels")
    return sum(terms)
