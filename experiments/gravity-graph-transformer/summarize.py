"""Summarize paired Bullet searches and audit their inventory overlap."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


ARCHITECTURES = ("gcn", "graph-transformer")
LAYERS = ("2", "3")
MODELS = [str(i) for i in range(1, 13)] + ["MK"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph_inventory(graph):
    # Context gives remaining inventory divided by four. Kind-zero nodes
    # represent already placed bodies once, including support blocks.
    inventory = [round(count * 4) for count in graph["context"][:-1]]
    for node in graph["nodes"]:
        if node[0] == 1:
            inventory[node[4:17].index(1)] += 1
    return tuple(inventory)


def paired_row(results, groups_by_inventory):
    reference, transformer = results
    for key in ("stock", "settings", "completionVersion", "physicsRevision", "physicsProfile"):
        if reference[key] != transformer[key]:
            raise ValueError(f"search setting mismatch: {key}")
    inventory = reference["settings"]["inventory"]
    count = groups_by_inventory.get(tuple(inventory.get(m + ".glb", 0) for m in MODELS), 0)
    return {
        "stock": reference["stock"], "inventory": inventory, "trainingGraphsWithInventory": count,
        "byModel": {
            result["architecture"]: {
                "byLayer": result["byLayer"], "scoring": result["ranking"],
            }
            for result in results
        },
    }


def totals(rows, architecture):
    layers = [v for row in rows for v in row["byModel"][architecture]["byLayer"].values()]
    best = [v["best"] for v in layers if v["best"] is not None]
    average_time = statistics.mean(row["label"]["captureTime_s"] for row in best) if best else None
    return {
        "casesWithPass": len(best), "meanBestSuccessfulTime_s": average_time,
        "trials": sum(row["trials"] for row in layers), "passes": sum(row["passes"] for row in layers),
    }


def paired_metric(rows, metric):
    wins = {architecture: 0 for architecture in ARCHITECTURES}
    wins["tied"] = 0
    for row in rows:
        for layer in LAYERS:
            a, b = (metric(row["byModel"][name]["byLayer"][layer]) for name in ARCHITECTURES)
            key = "tied" if abs(a - b) < 1e-8 else ARCHITECTURES[int(b > a)]
            wins[key] += 1
    return wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = args.original / "output"
    protocol = read(archive / "gravity-start-gcn-6238-v1/protocol.json")
    dataset = archive / protocol["dataDirectory"]
    groups = {split: read_lines(dataset / (split + ".jsonl")) for split in protocol["dataSha256"]}
    counts = {}
    for row in groups["train"]:
        stock = graph_inventory(row["graph"])
        counts[stock] = counts.get(stock, 0) + 1
    training_parent_keys = {row["parentKey"] for row in groups["train"] if "parentKey" in row}
    training_graphs = {json.dumps(row["graph"], sort_keys=True) for row in groups["train"]}
    audit = {
        split: {
            "groups": len(rows), "labels": sum(y is not None for row in rows for y in row["labels"]),
            "groupsWithParentKeys": sum("parentKey" in row for row in rows),
            "matchingTrainingParentKeys": sum(row.get("parentKey") in training_parent_keys for row in rows),
            "matchingTrainingGraphs": sum(json.dumps(row["graph"], sort_keys=True) in training_graphs for row in rows),
        }
        for split, rows in groups.items()
    }
    training = {}
    for architecture in ARCHITECTURES:
        path = args.output / architecture
        run = read(path / "training-result.json")
        training[architecture] = {
            **{k: run[k] for k in ("trainingSeed", "parameters", "bestEpoch", "metrics")},
            "checkpointSha256": sha256(path / "model.pt"),
        }

    reference_path = args.output / "reference-verification.json"
    reference = read(reference_path) if reference_path.exists() else None
    if reference and (
        not reference["identicalParameters"]
        or reference["retrainedSha256"] != training["gcn"]["checkpointSha256"]
    ):
        raise ValueError("platform reference has not been verified against the retrained GCN")
    gcn_dir = args.output / "platform-reference/gcn" if reference else args.output / "gcn"
    cases = []
    for index in range(1, 5):
        paths = [base / f"case-{index}" / "result.json"
                 for base in (gcn_dir, args.output / "graph-transformer")]
        results = [read(path) for path in paths]
        for result in results:
            expected = training[result["architecture"]]["checkpointSha256"]
            if reference and result["architecture"] == "gcn":
                expected = reference["platformSha256"]
            if result["checkpointSha256"] != expected:
                raise ValueError("search did not use the reported weights")
        cases.append(paired_row(results, counts))

    summary = {
        "protocol": protocol, "splitAudit": audit, "training": training, "cases": cases,
        "pairedBestTime": paired_metric(
            cases, lambda row: row["best"]["label"]["captureTime_s"] if row["best"] else 0,
        ),
        "pairedMaxPiecesInReplay": paired_metric(cases, lambda row: row["maxPieces"]),
        "overall": {name: totals(cases, name) for name in ARCHITECTURES},
        "unseenInventory": {
            name: totals([row for row in cases if row["trainingGraphsWithInventory"] == 0], name)
            for name in ARCHITECTURES
        },
        "platformGcnReferenceVerification": reference,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    for row in cases:
        for layer in LAYERS:
            cells = [row["byModel"][name]["byLayer"][layer] for name in ARCHITECTURES]
            print(row["stock"], layer, [
                (v["best"]["label"]["captureTime_s"], v["best"]["totalEntities"], v["maxPieces"], v["passes"], v["trials"])
                if v["best"] else (None, 0, 0, 0, v["trials"]) for v in cells
            ])
    print(json.dumps({k: summary[k] for k in (
        "splitAudit", "pairedBestTime", "pairedMaxPiecesInReplay", "overall",
        "unseenInventory", "platformGcnReferenceVerification",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
