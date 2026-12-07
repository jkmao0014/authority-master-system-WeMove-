# 当前进度

## 最近核对

- **2026-12-07** 完成 Graph Transformer 与平台 GCN 的 6238 标签离线对照。重训 GCN 的九个张量与现行权重逐项相等。沿用 `v7` 搜索、每层 72 次预算、种子 27，完成四套库存的二层及三层搜索和 Bullet 复算，其中两套完整库存未出现在该训练集。GCN 在 5/8 组的最长通过时间领先，Graph Transformer 在 4/8 组复测到更多块数。网页端默认模型仍为 GCN。[实验与复现](../experiments/gravity-graph-transformer/README.md) · [实测数据](../output/gravity-graph-transformer-v1/summary.json)
- **2026-12-06** 已将分阶段预算接入工作区内的可运行平台副本，桌面原安装目录超出会话写权限。通过平台 GNN 请求处理器验证模型、综合设计、Bullet 候选复算和方案获取，并核对 2,006 项运行文件摘要。Windows 回环连接受会话限制，完整浏览器链路待用户桌面实测。[集成验证记录](../output/gravity-gcn-split-targets-v1/platform-budget-update-verification.json)
- **2026-12-06** 完成 6238 版三层搜索的 72 次等预算对照。随机 01、05 的默认组均复现历史模型权重、物理版本、仿真次数、通过数和最长时间。另测试首轮第二次落球探测和底层续搭各自减半及同时减半，结果适用于这两套库存和种子 27 的离线搜索。
- **2026-12-06** 复核 6238 版二层搜索的候选评分、预算消耗和方案选择，并使用固定的 72 次预算做开局保留与预算分配对照。两组控制均复现历史结果。结果适用于随机 01、05 的离线二层搜索。
- **2026-12-06** 核对平台模型注册、待办与搜索源码，从源码交付包在工作区副本完成续搭 GCN 路线复盘。三组离线搜索的实际仿真次数和最长通过时间均复现原记录。交付包没有 Git 元数据，运行时模型接口复核受本机连接权限限制。下列平台验证记录保留原先的实测范围。
- **2026-12-06** 建立项目记忆。本地模型接口 `/api/v1/gnn/model` 和训练索引 `/training-data/index.json` 均返回 HTTP 200。模型 ID、搜索默认值和样本统计已与源码、实验报告核对。

## 已上线与已验证

- 平台当前模型为 **`rendered-kit16-gravity-gcn-6238-v1`**，二层与三层共享权重。[模型注册代码](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs) · [权重和协议核对](../output/gravity-start-gcn-6238-v1/protocol.json)
- 正式搜索固定 12 号正放，零初速。当前球半径 8 mm、摩擦 0.2、恢复系数 0.05。默认单层数预算 72 次，二层＋三层综合预算 144 次，束宽 6，种子 27。[搜索配置](../algorithms/track_gnn/scripts/lib/gravity-start-search-v1.mjs) · [组合配置](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs)
- **训练集浏览**已接入左侧导航和虚拟搭建工具栏。当前快照含 4,337 个训练动作、169 个验证动作、214 个测试动作。4,219 条记录可关联完整方案，其余可以预览当前搭建动作。浏览器中已验证筛选、三维预览及下载方案的重新导入。[静态索引](../apps/web/public/training-data/index.json) · [浏览器截图](../output/playwright/training-browser/training-browser.png)

## 工作区平台更新

- 6238 版二层搜索从第 3 轮起每轮最多仿真 6 条，三层仅将首轮第二次落球每批限制为 6 条，综合入口使用同一策略。版本标识与运行文件摘要已同步。启动副本使用 [Windows 启动入口](../start-wemove.cmd)，为避开原安装占用的端口，副本页面使用 `http://127.0.0.1:5273`。副本使用原安装数据库和附件的本地快照。[策略配置](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs) · [集成验证记录](../output/gravity-gcn-split-targets-v1/platform-budget-update-verification.json)
- 综合设计实测，随机 01 的二、三层分别为 12 块 1.575 秒、10 块 1.033 秒，共 143 次搜索仿真。随机 05 分别为 14 块 1.796 秒、9 块 1.442 秒，共 144 次。两套库存均复核了 Bullet 对比与最佳方案获取。

## 数据与离线实验

- 从原 6,238 个训练动作中筛掉 12 号非正放起点的 2,023 个动作，得到 4,215 个动作，其中 500 个来自其他起点。[清理记录](../output/gravity-catch-pruning-upright12-filtered-v1/summary.json)
- 将直接接 MK 与继续搭建后的结果分别标注。随后补入 122 个同开局等预算对照动作，得到 4,337 个训练动作，其中 3,551 个直接接 MK、786 个续搭。新续搭评估包括 7 组验证和 6 组测试，使用旧训练未覆盖的库存。[标注统计](../output/gravity-catch-pruning-upright12-explicit-labels-v1/summary.json) · [补样统计](../output/gravity-upright12-matched-continuations-v3/summary.json)
- 离线分别训练了直接接 MK 模型与续搭 GCN。续搭 GCN 处于对照实验阶段。在相同搜索预算下，随机01从 1.038 秒（8 块）到 1.279 秒（6 块），随机05从 0.900 秒（8 块）到 1.404 秒（6 块）。留出测试的 5 个有成功选项的组中，线上基线首选命中 5 组，续搭 GCN 命中 2 组。[离线评估](../output/gravity-gcn-split-targets-v1/evaluation.json) · [随机01](../output/gravity-gcn-split-targets-v1/search-random01.json) · [随机05](../output/gravity-gcn-split-targets-v1/search-random05.json)
- MPNN 与续搭 GCN 用相同 786 个动作、种子 27、各训练 50 轮。在已测四套库存中，续搭 GCN 的最长通过时间均更长。该对照涵盖两套留出库存与一个种子。MPNN 权重仅用于离线实验。[架构对照](../output/gravity-mpnn-continuation-v1/comparison.json)
- Graph Transformer 与完整 GCN 用相同 6238 标签各训练 50 轮。随机 01 二层实测的最多块数从 12 增至 13，最长时间从 1.575 秒增至 1.792 秒，且分别由不同方案实现。三层在随机 05 和 10-10-10 中各复测到 14 块，两个场景的最长通行时间均低于 GCN。八组实验平均最长时间分别为 1.378 秒和 1.435 秒，当前证据为单种子试验。[完整对照](../experiments/gravity-graph-transformer/README.md)
- 已导出并复算二层和三层的 15、16 块训练样例。结果证明这些布局在记录的 Bullet 条件下可以跑通。[四条样例](../output/gravity-training-long-track-examples/verified-examples.json)
- 已定位续搭 GCN 搜索遗漏的 11～12 块参考路线。固定库存、12 号正放零初速、Bullet 版本、束宽 6、种子 27 和每组 72 次仿真。随机 01、05 的二层共复算 14 条参考记录，均通过，均首次丢在 `12 → 4 → 5` 对应的仿真前分组筛选。两套库存的该动作在各自组内分别排第 5、第 4，当步 18 次仿真分别覆盖 18 个组，两套的目标组各获 1 个名额。最长参考分别为 1.404 秒（12 块）和 1.250 秒（11 块），原搜索最长分别复现为 1.279 秒和 1.404 秒。[二层随机 01](../output/gravity-gcn-split-targets-v1/route-loss-random01.json) · [二层随机 05](../output/gravity-gcn-split-targets-v1/route-loss-random05.json)
- 随机 05 的三层另复算 14 条长路线，均通过。其中 13 条第一次在中层扩展落选，共用的 3 号动作排第 144/180、组内第 14，束宽为 6。另一条 0.975 秒参考的 10 号接球开局未进入开局候选池。本轮三层搜索最长复现为 0.942 秒。随机 01 的参考记录中无 11～12 块三层样例。[三层随机 05](../output/gravity-gcn-split-targets-v1/route-loss-random05-three-layer.json) · [可复跑入口](../algorithms/track_gnn/scripts/audit-gravity-continuation-route-loss.mjs)
- 6238 版二层基线在随机 01、05 各用 72 次仿真、推进 5 轮，最大全部用块均为 8，最长时间分别为 1.038、0.900 秒。`12 → 4 → 5` 在全池的总分排名分别为第 126/226、96/144，两组均未获该步的 18 个仿真名额。仅用 1 个现有名额强制保留此动作，参考前缀获仿真但无后继参考前缀获仿真，两组最大全部用块和最长时间仍同基线。只将第 3 轮起单轮仿真上限从 18 降到 6 时，两组分别推进 10、11 轮，使用 71、72 次预算，最大全部用块达到 12、14，参与通行的不同积木最多为 11、13，最长时间分别为 1.575、1.796 秒，完整通过候选数分别从 43 降到 35、45 降到 37。这两条长轨道是新布局。叠加开局保留得到相同的最终时间与块数。[随机 01 对照](../output/gravity-gcn-split-targets-v1/depth-diagnosis-random01.json) · [随机 05 对照](../output/gravity-gcn-split-targets-v1/depth-diagnosis-random05.json) · [复跑脚本](../diagnose-two-layer-depth.mjs)
- 6238 版三层对照在随机 01、05 的八组搜索中各使用 72 次仿真。默认组最长分别为 0.729、0.658 秒，两条都用 8 块，其中通行 5 块。只将首轮第二次落球的三个探测批次各由 12 次降至 6 次，底层和回补接球的单批上限沿用默认值。两套库存的最长时间提高至 1.033 秒（10 块）和 1.442 秒（9 块），通过候选分别从 11、14 条增至 25 条，回补分支从续搭一轮延长至三轮。只压缩底层续搭的最长时间为 0.825、0.975 秒，两处都压缩则为 1.204 秒（11 块）和 0.975 秒（10 块）。后者将回补分支推进至六轮，随机 05 在第 4～6 轮均无完整通过结果。三层有早期预算过宽的问题，具体分配仍有库存差异。[随机 01 对照](../output/gravity-gcn-split-targets-v1/three-layer-depth-random01.json) · [随机 05 对照](../output/gravity-gcn-split-targets-v1/three-layer-depth-random05.json) · [复跑脚本](../diagnose-three-layer-depth.mjs)
