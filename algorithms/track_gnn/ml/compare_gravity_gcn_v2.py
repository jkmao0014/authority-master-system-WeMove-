"""Train two matched gravity GCNs and compare on the frozen layer-specific tests."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from gravity_joint_gnn_v1 import GravityGCN, assess, batch, priority, read_split, train


ARMS = ("two-only", "joint")
TESTS = ("two", "three")


def configure_torch():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_arm(root, arm, seed, weight):
    configure_torch()
    train(root / "data" / arm, "gcn", seed, root / "models" / arm, class_weight=weight)


@torch.no_grad()
def selection_metrics(model, data):
    rounds = []
    for graph, labels in data:
        known = [i for i, label in enumerate(labels) if label is not None]
        if len(known) < 2 or not any(labels[i]["reached"] for i in known):
            continue
        scores = priority(model(batch([graph])))
        top = labels[max(known, key=lambda i: scores[i].item())]
        best_time = max(labels[i]["time"] or 0.0 for i in known)
        chosen_time = top["time"] or 0.0
        rounds.append((top["reached"], chosen_time, best_time - chosen_time))
    return {
        "eligibleGroups": len(rounds),
        "top1SuccessCount": sum(row[0] for row in rounds),
        "top1MeanTime_s": mean(row[1] for row in rounds) if rounds else None,
        "meanTimeShortfall_s": mean(row[2] for row in rounds) if rounds else None,
    }


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def seconds(value):
    return "—" if value is None else f"{value:.3f}"


def report(root, manifest, results, seed, weight):
    two_count = manifest["source"]["two"]["train"]["labeledActions"]
    three_count = manifest["source"]["three"]["train"]["labeledActions"]
    test_sizes = {layer: manifest["source"][layer]["test"]["labeledActions"] for layer in TESTS}
    lines = [
        "# 两层与三层零初速 GCN 对照",
        "",
        f"两组使用同一版标准 GCN，种子 {seed}，各跑 50 轮，",
        f"采用同一成功类别权重 {weight:.4f} 和同一份混合验证集选择权重。",
        f"训练组分别使用 {two_count:,} 条两层样本和 {two_count + three_count:,} 条两层加三层样本。",
        f"测试按原划分分别评估，两层 {test_sizes['two']} 条，三层 {test_sizes['three']} 条。",
        "",
        "| 测试集 | 训练数据 | 跑通判定平衡准确率 | 组内排序准确率（可比较对数） | 成功时长误差 / 秒 |",
        "|---|---|---:|---:|---:|",
    ]
    titles = {"two": "两层", "three": "三层", "two-only": "仅两层", "joint": "两层 + 三层"}
    for layer in TESTS:
        for arm in ARMS:
            v = results[arm]["perLayer"][layer]
            lines.append(f"| {titles[layer]} | {titles[arm]} | {pct(v['balancedAccuracy'])} | "
                         f"{pct(v['observedPairAccuracy'])}（{v['observedPairs']}） | "
                         f"{seconds(v['successTimeMAE_s'])} |")
    lines.extend([
        "",
        "组内首选以模型得分最高的已标注候选为准。只统计至少有两个带标签候选、且至少一个跑通的组。",
        "首选失败的用时按 0 秒计入平均值。",
        "",
        "| 测试集 | 训练数据 | 首选跑通次数 / 组数 | 首选平均用时 / 秒 | 与组内实测最长的平均差 / 秒 |",
        "|---|---|---:|---:|---:|",
    ])
    for layer in TESTS:
        for arm in ARMS:
            v = results[arm]["perLayer"][layer]
            lines.append(f"| {titles[layer]} | {titles[arm]} | {v['top1SuccessCount']}/{v['eligibleGroups']} | "
                         f"{seconds(v['top1MeanTime_s'])} | {seconds(v['meanTimeShortfall_s'])} |")
    lines.extend([
        "",
        "本结果来自单个匹配种子，衡量留出数据上的候选选择。三层按未见跨层接法划分，库存与开发集有重叠。",
        "",
        "[原始指标](evaluation-result.json) · [源数据校验值](data-manifest.json) · "
        "[两层权重](models/two-only/model.pt) · [联合权重](models/joint/model.pt)",
    ])
    (root / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(root, seed):
    manifest = json.loads((root / "data-manifest.json").read_text(encoding="utf-8"))
    for path, expected in manifest["files"].items():
        actual = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"dataset changed after assembly: {path}")
    training = manifest["source"]["two"]["train"]
    weight = min(4.0, (training["labeledActions"] - training["successes"]) / training["successes"])
    with ProcessPoolExecutor(max_workers=len(ARMS)) as pool:
        jobs = [pool.submit(fit_arm, root, arm, seed, weight) for arm in ARMS]
        for job in jobs:
            job.result()

    configure_torch()
    test_sets = {layer: read_split(root / "evaluation" / (layer + "-test.jsonl"), manifest["version"])
                 for layer in TESTS}
    results = {}
    for arm in ARMS:
        folder = root / "models" / arm
        saved = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
        assert saved["version"] == manifest["version"] and saved["architecture"] == "gcn"
        assert saved["trainingSeed"] == seed
        model = GravityGCN(version=saved["version"]).eval()
        model.load_state_dict(saved["model"])
        training_result = json.loads((folder / "training-result.json").read_text(encoding="utf-8"))
        results[arm] = {
            "bestEpoch": training_result["bestEpoch"],
            "parameters": training_result["parameters"],
            "perLayer": {
                layer: {**assess(model, data, weight), **selection_metrics(model, data)}
                for layer, data in test_sets.items()
            },
        }
    assert results["two-only"]["parameters"] == results["joint"]["parameters"]
    raw = {"seed": seed, "classWeight": weight, "models": results}
    (root / "evaluation-result.json").write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report(root, manifest, results, seed, weight)
    print(json.dumps(raw, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()
    run(args.root.resolve(), args.seed)

