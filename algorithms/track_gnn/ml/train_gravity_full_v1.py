"""Train the full gravity dataset and evaluate against the frozen baseline."""
import hashlib
import json
from pathlib import Path

import torch

from compare_gravity_gcn_v2 import selection_metrics
from gravity_joint_gnn_v1 import GravityGCN, MULTIDROP_VERSION, assess, read_split, train


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def show_pct(number):
    return "—" if number is None else f"{number:.1%}"


def main():
    root = Path(__file__).resolve().parents[3]
    output = root / "output"
    dataset = output / "gravity-start-success-supplement-v1"
    prior = output / "gravity-start-gcn-opening-v1"
    ablation = output / "gravity-start-gcn-v2-ablation"
    destination = output / "gravity-start-gcn-full-v1"
    destination.mkdir(parents=True, exist_ok=True)

    data = load_json(dataset / "dataset-summary.json")
    training = load_json(ablation / "evaluation-result.json")
    evaluation = ablation / "evaluation"
    old_model = prior / "model" / "model.pt"
    old_metrics = load_json(prior / "frozen-tests.json")["after"]
    for split, expected in data["files"].items():
        assert digest(dataset / (split + ".jsonl")) == expected
    for split in ("validation", "test"):
        combined = b"".join((evaluation / (layer + "-" + split + ".jsonl")).read_bytes()
                            for layer in ("two", "three"))
        assert (dataset / (split + ".jsonl")).read_bytes() == combined

    with (dataset / "train.jsonl").open(encoding="utf-8") as source:
        labels = [label for line in source for label in json.loads(line)["labels"] if label is not None]
    assert len(labels) == data["after"] == 2586
    shorts = sum(label.get("blocks") in (2, 3) for label in labels)
    assert shorts == 206

    protocol = {
        "architecture": "gcn",
        "version": MULTIDROP_VERSION,
        "seed": training["seed"],
        "classWeight": training["classWeight"],
        "epochs": 50,
        "counts": {"train": len(labels), "short": shorts,
                   "terminalLabels": sum(y["reached"] is not None for y in labels)},
        "dataSha256": data["files"],
        "previousCheckpointSha256": digest(old_model),
    }
    write_json(destination / "protocol.json", protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(dataset, "gcn", protocol["seed"], destination, class_weight=protocol["classWeight"])

    model_path = destination / "model.pt"
    metadata = torch.load(model_path, weights_only=True, map_location="cpu")
    assert metadata["architecture"] == "gcn" and metadata["version"] == MULTIDROP_VERSION
    assert metadata["trainingSeed"] == protocol["seed"]
    assert digest(old_model) == protocol["previousCheckpointSha256"]
    net = GravityGCN(version=metadata["version"]).eval()
    net.load_state_dict(metadata["model"], strict=True)
    metrics = {}
    for layer in ("two", "three"):
        inputs = read_split(evaluation / (layer + "-test.jsonl"), metadata["version"])
        metrics[layer] = {**assess(net, inputs, protocol["classWeight"]), **selection_metrics(net, inputs)}
    result = {
        "protocol": protocol,
        "checkpointSha256": digest(model_path),
        "before": old_metrics,
        "full": metrics,
    }
    write_json(destination / "evaluation-result.json", result)
    checkpoint = load_json(destination / "training-result.json")
    lines = [
        "# 全量样本 GCN 重训",
        "",
        f"训练使用 {len(labels):,} 条带标签动作，其中 2～3 块样本 {shorts} 条。"
        f"固定标准 GCN、种子 {protocol['seed']}、{protocol['epochs']} 轮和原验证集。"
        f"根据验证损失选取第 {checkpoint['bestEpoch']} 轮权重。",
        "",
        "| 原测试集 | 指标 | 上一版（1,892 条） | 全量版（2,586 条） |",
        "|---|---|---:|---:|",
    ]
    for layer, title in (("two", "两层"), ("three", "三层")):
        a, b = old_metrics[layer], metrics[layer]
        lines.extend([
            f"| {title} | 跑通判定平衡准确率 | {show_pct(a['balancedAccuracy'])} | {show_pct(b['balancedAccuracy'])} |",
            f"| {title} | 组内排序准确率 | {show_pct(a['observedPairAccuracy'])} | {show_pct(b['observedPairAccuracy'])} |",
            f"| {title} | 组内首选跑通 | {a['top1SuccessCount']}/{a['eligibleGroups']} | {b['top1SuccessCount']}/{b['eligibleGroups']} |",
            f"| {title} | 成功时长预测误差 | {a['successTimeMAE_s']:.3f} 秒 | {b['successTimeMAE_s']:.3f} 秒 |",
        ])
    lines.extend([
        "",
        "原测试集衡量已给定候选的打分表现。本次全量权重作为后续去掉短轨道实验的对照。",
        "",
        "[全量模型权重](model.pt) · [训练记录](training-result.json) · [分层结果](evaluation-result.json)",
    ])
    (destination / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"full": metrics, "previous": old_metrics}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

