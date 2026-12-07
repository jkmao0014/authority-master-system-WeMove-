"""P34 immutable development adapter. P30 tensor codec is reused, never rewritten."""
import json
from collections import Counter
from pathlib import Path

from physical_multichannel_graph import (
    VERSION as CODEC_VERSION, SPLITS, FEATURES, finite, stable, digest, file_sha,
    graph_from_row, validate_graph, PhysicalGraphDataset, make_loader, collate_graphs,
    PhysicalInterfaceSmokeGNN, masked_multitask_loss, fit_normalization, normalize,
)

VERSION = "expanded-physical-multichannel-graph-p34-v1"
SEED = 20261021
ROOT = Path(__file__).resolve().parents[1]
SOURCE_VERSION = "expanded-physical-multichannel-source-p34-v1"
EXPECTED_COUNTS = {"train": 97, "validation": 36, "test": 17}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def inherited_split(source):
    """No RNG, DP, labels or new role selection. Copy the P33 reservation verbatim."""
    assignments = source["assignments"]
    split = {"version": VERSION, "assignments": assignments.copy(), "groups": source["groups"],
             "counts": dict(Counter(assignments.values())), "roleProvenance": source["roleProvenance"],
             "algorithm": "inherit-frozen-development-component-roles-no-resplit",
             "purpose": "observed-development-holdouts-not-independent-paper-test",
             "physicalLabelsUsedForSelection": False, "formalTrainingEligible": False}
    validate_inherited_split(source, split)
    return split


def validate_inherited_split(source, split):
    rows = source["rows"]
    ids = [row["planning"]["candidate"]["candidateId"] for row in rows]
    assignments = split["assignments"]
    if len(ids) != 150 or len(set(ids)) != 150 or set(ids) != set(assignments):
        raise ValueError("exact150 candidate correspondence")
    if assignments != source["assignments"]:
        raise ValueError("inherited roles changed; no resplit")
    if split["groups"] != source["groups"]:
        raise ValueError("inherited components changed")
    if dict(Counter(assignments.values())) != EXPECTED_COUNTS or split["counts"] != EXPECTED_COUNTS:
        raise ValueError("inherited counts changed")
    if any(assignments.get(k) != v for k, v in source["previousAssignments"].items()):
        raise ValueError("P30 roles changed")
    owners = {}
    for row in rows:
        c = row["planning"]["candidate"]
        role = assignments[c["candidateId"]]
        ancestry = c.get("ancestry") or {}
        keys = {name + ":" + value for name in ("taskFamilyId", "routeFamilyId", "routeLineageId")
                for value in (c.get(name), ancestry.get(name)) if value}
        for key in keys | {"taskId:" + c["taskId"]}:
            if owners.setdefault(key, role) != role:
                raise ValueError("lineage leakage: " + key)
        parent = ancestry.get("candidateId")
        if parent in assignments and assignments[parent] != role:
            raise ValueError("parent candidate crosses split")
    grouped = [item for group in source["groups"] for item in group["candidateIds"]]
    if len(grouped) != 150 or len(set(grouped)) != 150 or set(grouped) != set(ids):
        raise ValueError("component coverage")
    for group in source["groups"]:
        if len({assignments[i] for i in group["candidateIds"]}) != 1 or any(assignments[i] != group["split"] for i in group["candidateIds"]):
            raise ValueError("connected group leakage")
    return True


def load_source(directory):
    directory = Path(directory).resolve()
    allowed = (ROOT / "output/expanded-physical-graph-source/p34-v1").resolve()
    if directory.parent != allowed:
        raise ValueError("source outside versioned directory")
    manifest, context = read(directory / "output-manifest.json"), read(directory / "context-manifest.json")
    h = file_sha(directory / "context-manifest.json")
    if manifest["contextHash"] != h or directory.name != h[:16]:
        raise ValueError("source context hash")
    if set(manifest["files"]) != {"graph-source.json", "context-manifest.json"}:
        raise ValueError("source manifest scope")
    for name, expected in manifest["files"].items():
        if file_sha(directory / name) != expected:
            raise ValueError("source file hash: " + name)
    if file_sha(directory / "graph-source.json") != context["sourceSHA256"]:
        raise ValueError("source content hash")
    source = read(directory / "graph-source.json")
    finite(source)
    if source["version"] != SOURCE_VERSION or source["formalTrainingEligible"] is not False or source["physicalTrialsExecuted"] != 0:
        raise ValueError("source version or purpose")
    for filename, expected in context["sourceHashes"].items():
        if file_sha(ROOT / filename) != expected:
            raise ValueError("source exporter changed: " + filename)
    for directory_name, files in context["oldArtifacts"].items():
        for filename, expected in files.items():
            if file_sha(ROOT / directory_name / filename) != expected:
                raise ValueError("protected artifact changed: " + filename)
    registry = read(ROOT / "output/physical-multichannel-graph-source/p30-v1/e981a448cc49d611/graph-source.json")["registry"]
    if source["registry"] != registry or registry["validationOrTestUsedToFit"] is not False:
        raise ValueError("registry must remain frozen from geometry, not heldout data")
    provenance = source["roleProvenance"]
    if file_sha(ROOT / provenance["source"]) != provenance["sha256"]:
        raise ValueError("inherited reservation hash")
    if file_sha(ROOT / provenance["p30Graph"] / "dataset-split.json") != provenance["p30SplitSHA256"]:
        raise ValueError("old split hash")
    for row in source["rows"]:
        label, candidate = row["label"], row["planning"]["candidate"]
        path = ROOT / label["sourceEnvelope"]
        if file_sha(path) != label["sourceEnvelopeSHA256"]:
            raise ValueError("original result hash")
        envelope = read(path)
        record = envelope["record"]
        if record["candidateId"] != candidate["candidateId"] or record["physicalContextHash"] != label["physicalContextHash"]:
            raise ValueError("physical identity or context mismatch")
        if record["evaluation"] != label["evaluation"] or record["runStatus"] != label["runStatus"] or record["physics"] != source["physics"]:
            raise ValueError("physical label or physics mismatch")
        if record["evaluation"]["observerVersion"] != label["observerVersion"] or record["evaluation"]["labelVersion"] != label["labelVersion"]:
            raise ValueError("original observer/label contract changed")
        if record["runStatus"] != "completed" or record["evaluation"]["labelMask"] is not True:
            raise ValueError("incomplete source; preserve and diagnose, do not silently filter")
    inherited_split(source)
    return source, manifest


def expanded_graph(row, physics, registry, role):
    # Frozen P30 allowlist excludes evaluation/trajectory/actual reuse outcomes from input.
    result = graph_from_row(row, physics, registry, role)
    label = row["label"]
    result.update(datasetVersion=VERSION, sourcePhase=row["phase"], labelContract={
        "observerVersion": label["observerVersion"], "labelVersion": label["labelVersion"],
        "metadataOnlyNotInputFeature": True, "originalLabelsRetained": True,
    })
    result["trainingEligible"] = False
    validate_expanded_graph(result)
    return result


def validate_expanded_graph(graph):
    validate_graph(graph)
    if graph.get("datasetVersion") != VERSION or graph["version"] != CODEC_VERSION:
        raise ValueError("expanded dataset/codec version")
    if not graph["labelContract"].get("observerVersion") or not graph["labelContract"].get("labelVersion"):
        raise ValueError("missing original label contract")
    labels = graph["labels"]
    valid = labels["classificationMask"][0]
    captured = labels["raw"]["captureLabel"]
    if valid and (captured not in (0, 1) or labels["classification"][0] != captured or (captured == 1) != (labels["raw"]["termination"] == "captured")):
        raise ValueError("capture/termination inconsistency")
    if valid and labels["regressionMask"] != [bool(captured), bool(captured), True, True]:
        raise ValueError("successful regression mask")
    if graph["formalTrainingEligible"] is not False or graph["trainingEligible"] is not False:
        raise ValueError("development data only")
    return True


class ExpandedPhysicalDataset(PhysicalGraphDataset):
    def __init__(self, directory, split):
        super().__init__(directory, split)
        if read(self.directory / "context-manifest.json")["version"] != VERSION:
            raise ValueError("P34 dataset context version")
        for row in self.rows:
            validate_expanded_graph(row)


def collate_expanded(rows):
    for row in rows:
        validate_expanded_graph(row)
    batch = collate_graphs(rows)
    # Non-tensor trace metadata only. The model forward never consumes these fields.
    for key in ("taskFamilyId", "routeLineageId", "sourcePhase", "labelContract", "sourceEnvelopeSHA256"):
        batch[key] = [r[key] for r in rows]
    return batch


def expanded_loader(dataset, batch_size=4, shuffle=None, seed=SEED):
    loader = make_loader(dataset, batch_size=batch_size, shuffle=shuffle, seed=seed)
    loader.collate_fn = collate_expanded
    return loader
