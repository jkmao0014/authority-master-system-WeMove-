# 已确认的决策

| 范围 | 当前约定与依据 |
|---|---|
| 物理基线 | 当前自动设计与手动仿真使用 Bullet。自动设计固定重力 9.81 m/s²、12 号正放、零初速。保留历史 Rapier 和其他起始姿态数据供复现。证据见 [Bullet 工作进程](../packages/marble-physics/bullet_worker.py) 和 [在线搜索配置](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs)。 |
| 库存与方案 | 套装由积木中心提供，自动设计校验已登记套装及版本。支撑、终点与参与通行的积木统一按物理实例扣减。同一实体被重复访问时只计一次。方案以现行 JSON 契约在平台间交换。依据 [套装文档](../docs/block-kits.md)、[套装 API](../services/api/wemove/gnn_kits.py) 与 [共享契约](../packages/track-core/core.ts)。 |
| 图表示 | 保留实例位置、朝向、进出端口、通道访问顺序及下降关系。通道访问节点和积木实体节点分别编码。同一块允许有多次访问记录。标准 GCN 与利用有向边类型的 MPNN 对照使用同一图格式。依据 [图构建源码](../algorithms/track_gnn/scripts/lib/gravity-action-graph-v1.mjs) 和 [训练源码](../algorithms/track_gnn/ml/gravity_joint_gnn_v1.py)。 |
| 训练标签 | 区分直接接 MK 的结果与同一步继续搭建后的结果。续搭在给定探测预算内找到的完成用时属于已观察值。“预算内未找到”和“结果待确认”分别保存，训练时保留未知终点标签。依据 [明确标签的数据集](../output/gravity-catch-pruning-upright12-explicit-labels-v1/summary.json)。 |
| 对照公平 | 用同库存、同前缀、同探测预算比较候选动作。留出库存和完整布局做续搭评估，记录设定来源和块数口径。架构实验共享训练数据与搜索条件。依据 [等预算补样协议](../output/gravity-upright12-matched-continuations-v3/protocol.json) 和 [架构对照结果](../output/gravity-mpnn-continuation-v1/comparison.json)。 |
| 上线判断 | 当前平台采用 6,238 版 GCN。续搭 GCN 与 MPNN 保留在离线实验，整体选法表现仍需扩大有控制的搜索验证。依据 [平台注册](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs) 和 [最新对照](../output/gravity-mpnn-continuation-v1/comparison.json)。 |
| 仿真预算分配 | 更新副本的 6238 版入口采用二层从第 3 轮起每轮最多 6 次、三层首轮第二次落球每批最多 6 次的预算策略。综合入口沿用同一组策略，名额仍按二、三层原有规则拆分。策略依据为随机 01、05 的同预算对照。更广库存与多个种子的收益仍需验证。见 [平台配置](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs)。 |
