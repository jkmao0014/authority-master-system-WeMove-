# 可复用的实验与排障经验

## 搜索诊断

- 复盘已知能跑通的长轨道时，记录第一处丢失的动作。依次核对候选是否生成、是否可直接封到 MK、是否通过打分筛选、是否获准仿真、是否因物理失败或预算用尽停止。
- 随机01、05的二层案例里，生成器提出了 `12 → 4 → 5` 的关键接法，早期筛选之后未进入仿真。当时分别只用了 5 次和 4 次仿真预算。对应 12 块和 11 块参考轨道实际分别跑通 1.404 秒和 1.250 秒。详见 [随机01复盘](../output/gravity-start-gcn-4215-upright12-v1/route-loss-audit/audit1.json) 和 [随机05复盘](../output/gravity-start-gcn-4215-upright12-v1/route-loss-audit/audit5.json)。
- 同一步接完 MK 的 0.367 秒和继续搭成 12 块后的 3.400 秒都是有效观测，所回答的问题不同。该案例也有同一完成布局在多个库存上下文重复出现。统计时按布局去重，训练时保留标签来源和条件。[标签与评分复查](../output/gravity-start-gcn-4215-upright12-v1/route-loss-audit/opening-label-diagnosis.json)
- 离线排名、搜索保留率、最后通过率和最长运动时间分别测量。增加块数也会增加支撑占比，块多和用时长分别记录。用相同策略小规模枚举时，核对枚举覆盖再报告是否找到真值。
- 二层仿真前按开局、末块型号和出口方向分组轮选。在随机 01、05 的续搭 GCN 复盘中，总分排第 5、第 4 的 `12 → 4 → 5` 动作分别在同组排第 5、第 4，当步该组各只获 1 个仿真名额。诊断保留率时同时记录全池排名、组内排名、当步仿真名额和每组实际入选数。[二层随机 01](../output/gravity-gcn-split-targets-v1/route-loss-random01.json) · [二层随机 05](../output/gravity-gcn-split-targets-v1/route-loss-random05.json)
- 二层搜索应同时记录总预算、每轮实测次数和最终推进轮数。随机 01、05 的 6238 基线在第 5 轮用尽预算，每轮尝试更多候选会压缩后续扩展深度。保持开局、模型和 72 次上限时，第 3 轮起每轮最多仿真 6 条可在两份库存中找到更长的新路线，同时会减少通过候选的总数。仅保护一个已知开局动作未改善这两次搜索的最终块数和时间。[随机 01 对照](../output/gravity-gcn-split-targets-v1/depth-diagnosis-random01.json) · [随机 05 对照](../output/gravity-gcn-split-targets-v1/depth-diagnosis-random05.json)
- 三层把首轮第二次落球、回补接球和底层续搭的预算分别记录。随机 01、05 的默认首轮接球各测 36 条，当阶段均未直接得到完整通过结果。只压缩这部分可以让两套库存的回补分支从续搭一轮延长至三轮，并把通过候选均增至 25 条。同时压缩底层可以走得更深，最佳通行时间的变化仍取决于库存。[随机 01 对照](../output/gravity-gcn-split-targets-v1/three-layer-depth-random01.json) · [随机 05 对照](../output/gravity-gcn-split-targets-v1/three-layer-depth-random05.json)

## 运行与维护

- Windows 启动用项目虚拟环境和 UTF-8 模式。PowerShell 和 CMD 的环境变量写法不同。端口占用先确认进程与项目路径，若已经运行则直接访问，排障先读本地日志。
- 导入与当前套装不匹配的方案会受库存约束，需要在「虚拟搭建」切到自由选材，或先载入与方案兼容的套装。
- 变更被固定摘要的 GNN 文件时，同步核对部署清单。改了源码后用模型接口验证实际运行版本和搜索方式。训练集浏览使用静态快照，索引也需要按新数据重新导出。[运行服务](../algorithms/track_gnn/service.mjs) · [浏览数据导出脚本](../scripts/export_training_browser.mjs)
