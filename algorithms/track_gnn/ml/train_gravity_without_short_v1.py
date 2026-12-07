"""Run the matched GCN ablation that removes 2–3 block samples."""
import hashlib
import json
from pathlib import Path

import torch

from compare_gravity_gcn_v2 import selection_metrics
from gravity_joint_gnn_v1 import GravityGCN, assess, read_split, train


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    output = Path(__file__).resolve().parents[3] / "output"
    source = output / "gravity-start-success-supplement-v1"
    full = output / "gravity-start-gcn-full-v1"
    out = output / "gravity-start-short-ablation-v1"
    frozen = output / "gravity-start-gcn-v2-ablation" / "evaluation"
    dataset = out / "data"
    dataset.mkdir(parents=True, exist_ok=True)
    report = read_json(full / "evaluation-result.json")
    fixed = report["protocol"]
    full_ckpt = full / "model.pt"
    assert digest(full_ckpt.read_bytes()) == report["checkpointSha256"]

    for name, expected in fixed["dataSha256"].items():
        assert digest((source / (name + ".jsonl")).read_bytes()) == expected
    kept, removed = [], []
    for line in (source / "train.jsonl").read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        labels = [y for y in row["labels"] if y is not None]
        short = [y for y in labels if y.get("blocks") in (2, 3)]
        if short:
            assert len(short) == len(labels), "Mixed candidate group cannot be removed as a whole"
            removed.extend(short)
        else:
            kept.append(line)
    assert len(removed) == fixed["counts"]["short"] == 206
    kept_labels = [y for line in kept for y in json.loads(line)["labels"] if y is not None]
    assert len(kept_labels) == fixed["counts"]["train"] - len(removed) == 2380
    (dataset / "train.jsonl").write_bytes(b"".join(kept))
    for name in ("test", "validation"):
        (dataset / (name + ".jsonl")).write_bytes((source / (name + ".jsonl")).read_bytes())

    configured = {
        "architecture": fixed["architecture"], "version": fixed["version"], "seed": fixed["seed"],
        "epochs": fixed["epochs"], "classWeight": fixed["classWeight"],
        "fullActions": fixed["counts"]["train"], "withoutShortActions": len(kept_labels),
        "removed": {str(n): sum(y["blocks"] == n for y in removed) for n in (2, 3)},
        "dataSha256": {k: digest((dataset / (k + ".jsonl")).read_bytes()) for k in ("train", "validation", "test")},
        "fullCheckpointSha256": report["checkpointSha256"],
    }
    save_json(out / "training-protocol.json", configured)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(dataset, "gcn", fixed["seed"], out / "without-short", class_weight=fixed["classWeight"])

    path = out / "without-short" / "model.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert saved["version"] == fixed["version"] and saved["trainingSeed"] == fixed["seed"]
    assert saved["architecture"] == "gcn"
    net = GravityGCN(version=saved["version"]).eval()
    net.load_state_dict(saved["model"], strict=True)
    result = {}
    for layer in ("two", "three"):
        data = read_split(frozen / (layer + "-test.jsonl"), saved["version"])
        result[layer] = {**assess(net, data, fixed["classWeight"]), **selection_metrics(net, data)}
    trained = read_json(out / "without-short" / "training-result.json")
    assert len(trained["history"]) == fixed["epochs"]
    assert trained["parameters"] == read_json(full / "training-result.json")["parameters"]
    metrics = {"full": report["full"], "withoutShort": result,
               "withoutShortCheckpointSha256": digest(path.read_bytes()), "protocol": configured}
    save_json(out / "offline-evaluation.json", metrics)
    print(json.dumps(metrics, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

