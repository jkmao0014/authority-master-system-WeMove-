# 轨道候选排序的 Graph Transformer 对照实验

Graph Transformer 接收与 GCN 相同的候选图、零件与位姿特征和库存信息。模型有两层注意力、四个头、36 维隐藏表示，按有向边类型给注意力加偏置。模型使用原平台的三项训练目标和候选优先级公式。

训练采用原 6238 标签协议，种子 27，训练 50 轮，按验证集损失保存权重。搜索采用正式 `v7` 入口，零速、12 号直立开局、12 × 12 拼搭区域、beam 6、搜索种子 27、每层预算 72 次 Bullet 仿真。实验分别记录两层和三层搜索，并用平台候选比较入口复测保留的方案。

搜索套装包括随机 01、随机 05、库存 10-10-10 和 10-11-11。后两套的完整零件数量向量在本次训练集各图中没有匹配项。原测试集的 123 个图中有 8 个已记录的前缀键也出现在训练集。实验只覆盖一个训练种子和一个搜索种子。

## 2026-12-07 实测

| 库存 | 层数 | GCN 用时最久 | Graph Transformer 用时最久 | 最多块数（GCN / Graph Transformer） |
|---|---:|---:|---:|---:|
| 随机 01 | 2 | 1.575 秒，12 块 | 1.792 秒，10 块 | 12 / 13 |
| 随机 01 | 3 | 1.033 秒，10 块 | 1.025 秒，10 块 | 10 / 10 |
| 随机 05 | 2 | 1.796 秒，14 块 | 1.446 秒，12 块 | 14 / 12 |
| 随机 05 | 3 | 1.442 秒，9 块 | 1.188 秒，14 块 | 10 / 14 |
| 10-10-10 | 2 | 1.567 秒，13 块 | 2.083 秒，14 块 | 13 / 14 |
| 10-10-10 | 3 | 1.442 秒，9 块 | 1.154 秒，14 块 | 10 / 14 |
| 10-11-11 | 2 | 1.792 秒，14 块 | 1.250 秒，12 块 | 14 / 12 |
| 10-11-11 | 3 | 0.833 秒，10 块 | 1.083 秒，10 块 | 10 / 10 |

- **块数与通行时间。** 随机 01 的 Graph Transformer 两层结果里，13 块方案用时 1.675 秒，10 块方案用时 1.792 秒。Graph Transformer 在四组中复测到更多块数的方案，在三组中找到通行时间更久的方案。
- **仿真通过数。** 两组模型在八个场景中均找到完整通过的轨道。按实际仿真次数统计，GCN 通过 234/575，Graph Transformer 通过 256/572。八组最久通行时间的平均值分别为 1.435 秒和 1.378 秒。
- **离线测试集。** 两模型参数量分别为 26,669 和 26,455。GCN 最佳权重取第 11 轮，Graph Transformer 取第 4 轮。对已标注且观察时长可区分的动作对，两模型排序准确率分别为 70.2% 和 75.4%，通过分类的平衡准确率分别为 72.9% 和 69.2%。去除已知训练前缀重合的八个图后，52 对候选的排序准确率分别为 69.2% 和 73.1%。
- **平台应用判断。** 以最久通行时间作为平台默认目标时，本轮结果支持继续使用 GCN。Graph Transformer 在随机 05 和 10-10-10 的三层都复测到了 14 块方案，适合继续验证按块数优化时的效果。

## 复现

在含 `v7` 搜索代码和项目 Python 环境的平台副本根目录运行。把 `$original` 指向含 6238 标签、基准输入和配对库存计划的原项目。

```powershell
$original = 'C:\path\to\wemove-platform'
$data = Join-Path $original 'output/gravity-catch-pruning-expanded-v1'
$protocol = Join-Path $original 'output/gravity-start-gcn-6238-v1/protocol.json'
$experiment = 'experiments/gravity-graph-transformer'
$out = 'output/gravity-graph-transformer-v1-reproduction'
$env:PYTHONDONTWRITEBYTECODE = '1'

foreach ($architecture in @('gcn', 'graph-transformer')) {
    & .\.venv-gnn\Scripts\python.exe -X utf8 "$experiment/ranker.py" train $data --protocol $protocol --architecture $architecture --output "$out/$architecture"
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $architecture" }
    node "$experiment/compare-search.mjs" $original $out $architecture
    if ($LASTEXITCODE -ne 0) { throw "Search failed: $architecture" }
}
& .\.venv-gnn\Scripts\python.exe -X utf8 "$experiment/summarize.py" $original $out
```

`summary.json` 汇总指标和数据摘要，`training-result.json` 记录完整训练曲线，`case-*/result.json` 保存各层和复测候选的结果。时长取 Bullet 实测从释放到完整进入 MK 的有效运行时间，块数包含支撑块。按时长排序的最优方案和复测候选里块数最多的方案可以是不同轨道。

本次记录中的 GCN 搜索使用平台现有权重。重训完成后，比对确认九个权重张量逐项相等，校验记录为 `reference-verification.json`。运行环境为 Windows、Node.js 22.14.0 和 Panda3D 1.10.16，PyTorch 使用 CPU 单线程。
