# 待办

以下为有证据支撑的候选工作，按用户当前授权执行。已完成的工作写回 [PROGRESS.md](PROGRESS.md)。

| 优先级 | 待确认事项 | 完成标准 |
|---|---|---|
| 高 | 扩大续搭的独立验证和测试 | 以库存和结构前缀分组留出，覆盖二层、三层及不同开局。有足够多的同开局双成功对照，单独记录预算内未找到和待确认。当前基线见 [补样统计](../output/gravity-upright12-matched-continuations-v3/summary.json)。 |
| 高 | 验证二层仿真预算按深度分配 | 将随机 01、05 的等预算对照扩展到其余库存和多个种子，记录最长通过时间、实际经过块数、总用块、完整通过候选数和失败率。[初步对照](../output/gravity-gcn-split-targets-v1/depth-diagnosis-random01.json) |
| 高 | 扩大三层分阶段预算验证 | 在其余库存和多个种子比较默认组、仅压缩首轮第二次落球与同时压缩底层的方案，按通行时间、实际经过块数、通过候选数和失败率判断。[随机 01 对照](../output/gravity-gcn-split-targets-v1/three-layer-depth-random01.json) · [随机 05 对照](../output/gravity-gcn-split-targets-v1/three-layer-depth-random05.json) |
| 高 | 核对更新副本在用户桌面正常启动 | 从更新副本启动完整平台后检查 `http://127.0.0.1:5273` 的模型元数据、训练浏览与轨道方案导入。本会话的 Windows 回环连接受限，正常浏览器链路有待实测。 |
| 中 | 再扩大不同架构的公平对照 | 用冻结的数据划分和多个种子，在代表库存及留出库存比较完整搜索结果，报告通过率、最长时间和用块情况。若进行关系建模消融，同步记录参数量和时间成本。[MPNN 单种子对照](../output/gravity-mpnn-continuation-v1/comparison.json) · [Graph Transformer 单种子对照](../experiments/gravity-graph-transformer/README.md) |
| 按需 | 更新平台权重和训练浏览快照 | 模型经过对照并获授权上线时，核对权重摘要、运行元数据和设计到仿真的完整链路。训练数据更新后，重新导出索引，核对筛选、三维预览与 JSON 导入。 |
