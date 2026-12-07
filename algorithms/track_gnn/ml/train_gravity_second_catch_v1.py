"""Train the matched GCN with the additional second-catch action labels."""
import hashlib
import json
from pathlib import Path

import torch

from compare_gravity_gcn_v2 import selection_metrics
from gravity_joint_gnn_v1 import GravityGCN, assess, read_split, train


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    root = Path(__file__).resolve().parents[3] / "output"
    baseline = root / "gravity-start-gcn-full-v1"
    old_data = root / "gravity-start-success-supplement-v1"
    dataset = root / "gravity-start-second-catch-supplement-v1"
    evaluation = root / "gravity-start-gcn-v2-ablation" / "evaluation"
    out = root / "gravity-start-gcn-second-catch-v1"
    out.mkdir(parents=True, exist_ok=True)
    before = read_json(baseline / "evaluation-result.json")
    previous = before["protocol"]
    supplement = read_json(dataset / "dataset-summary.json")
    assert supplement["trainBefore"] == previous["counts"]["train"] == 2586
    assert supplement["trainAfter"] == 2826
    assert digest(baseline / "model.pt") == before["checkpointSha256"]
    assert (dataset / "train.jsonl").read_bytes().startswith((old_data / "train.jsonl").read_bytes())
    for split, expected in supplement["files"].items():
        assert digest(dataset / (split + ".jsonl")) == expected
        if split != "train":
            assert expected == previous["dataSha256"][split]
    with (dataset / "train.jsonl").open(encoding="utf-8") as source:
        assert sum(label is not None for line in source for label in json.loads(line)["labels"]) == 2826

    recipe = {k: previous[k] for k in ("architecture", "version", "epochs", "seed", "classWeight")}
    recipe.update({"before": 2586, "after": 2826, "dataSha256": supplement["files"],
                   "beforeCheckpointSha256": before["checkpointSha256"]})
    write_json(out / "training-protocol.json", recipe)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(dataset, "gcn", recipe["seed"], out / "model", class_weight=recipe["classWeight"])

    checkpoint = out / "model" / "model.pt"
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert saved["architecture"] == "gcn" and saved["version"] == recipe["version"]
    assert saved["trainingSeed"] == recipe["seed"]
    net = GravityGCN(version=saved["version"]).eval()
    net.load_state_dict(saved["model"], strict=True)
    metrics = {}
    for layer in ("two", "three"):
        data = read_split(evaluation / (layer + "-test.jsonl"), saved["version"])
        metrics[layer] = {**assess(net, data, recipe["classWeight"]), **selection_metrics(net, data)}
    fitted = read_json(out / "model" / "training-result.json")
    assert len(fitted["history"]) == recipe["epochs"]
    assert fitted["parameters"] == read_json(baseline / "training-result.json")["parameters"]
    result = {"protocol": recipe, "before": before["full"], "after": metrics,
              "bestEpoch": fitted["bestEpoch"], "afterCheckpointSha256": digest(checkpoint)}
    write_json(out / "offline-evaluation.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

