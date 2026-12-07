# 架构与开发入口

| 部分 | 技术与主要入口 |
|---|---|
| Web | Vue 3、TypeScript、JavaScript 工作台控制器，原生 WebGL2 与 CPU 后备。页面在 [app.ts](../apps/web/src/app.ts) 和 [template.html](../apps/web/src/template.html)，虚拟搭建在 [track-ui.js](../apps/web/src/track-ui.js)，训练浏览在 [training-browser.ts](../apps/web/src/training-browser.ts)。 |
| 数据契约 | [track-core](../packages/track-core) 维护方案、位姿、端口、贴合和库存等共享逻辑。[source-code](../packages/source-code) 维护原生编码、规则和点位。方案采用米制坐标和四元数，显示以毫米计，世界坐标 Z 向上。 |
| API 与持久化 | FastAPI、SQLAlchemy、Alembic。[main.py](../services/api/wemove/main.py) 注册接口，[db.py](../services/api/wemove/db.py) 默认用本地 SQLite。[track_routes.py](../services/api/wemove/track_routes.py) 管理方案和仿真任务，[gnn_routes.py](../services/api/wemove/gnn_routes.py) 校验套装并转发设计请求。 |
| 几何与物理 | [几何服务](../services/geometry-worker/server.cjs) 使用 Node。[bullet.mjs](../packages/marble-physics/bullet.mjs) 启动 [bullet_worker.py](../packages/marble-physics/bullet_worker.py)，后者使用 Python Panda3D Bullet。当前重力为 9.81 m/s² 向下，Bullet 求解时间步为 1/3840 秒。历史 Rapier 源码和报告仍在项目中，参数以所用引擎为准。 |
| GNN | [service.mjs](../algorithms/track_gnn/service.mjs) 内置于平台，校验 [运行文件摘要](../algorithms/track_gnn/runtime-manifest.json)。[gravity-gcn-platform-v1.mjs](../algorithms/track_gnn/scripts/lib/gravity-gcn-platform-v1.mjs) 选择模型及二、三层组合。[二层搜索](../algorithms/track_gnn/scripts/lib/gravity-start-search-v1.mjs) 和 [三层搜索](../algorithms/track_gnn/scripts/lib/gravity-three-layer-search-v1.mjs) 实现候选扩展和物理复核。 |
| 图和训练 | [图构建](../algorithms/track_gnn/scripts/lib/gravity-action-graph-v1.mjs) 编码积木实体、通道访问和候选动作。特征包含位置、朝向、进出端口及剩余库存，图关系区分连接方向和下降类型。[训练与推理](../algorithms/track_gnn/ml/gravity_joint_gnn_v1.py) 使用 CPU PyTorch，训练和推理均有 Python 入口。 |

## 自动搭建与训练浏览

- 自动搭建通过同源 `/api/v1/gnn/` 访问 FastAPI，再转发至内置 GNN 服务。模型给下一步打分，搜索负责剪枝，Bullet 给出完整候选的物理结果。方案可返回虚拟搭建。
- 训练集浏览 `/#/training` 从 [静态索引](../apps/web/public/training-data/index.json) 和分片读取快照。有历史完整方案时可预览和下载方案 JSON，其余记录提供当前动作视图。更新数据集后可用 [导出脚本](../scripts/export_training_browser.mjs) 生成对应索引和分片。
- 日常运行读取已构建的 `apps/web/public/`。修改前端时改 `apps/web/src/`，用 [build_web.py](../scripts/build_web.py) 重建。Windows 可使用 `.\.venv\Scripts\python.exe -X utf8 scripts/build_web.py --ui-only`，源码构建需要 TypeScript 编译器。

## Windows 本地运行

- 从项目根目录执行 `.\.venv\Scripts\python.exe -X utf8 scripts/start_local.py`。入口由 [start_local.py](../scripts/start_local.py) 负责。GNN Python 环境是 `.venv-gnn`，依赖见 [requirements-gnn.txt](../requirements-gnn.txt)。
- 默认端口为 Web 5173、API 8000、几何服务 8011、机器人测试网关 8012、GNN 8091。前端 `http://127.0.0.1:5173`，API 文档 `http://127.0.0.1:8000/docs`。
- `.local-data/` 保存本地数据库、日志和缓存。启动失败先看 `.local-data/logs/`。回归入口见 [package.json](../package.json) 和 [Makefile](../Makefile)，按修改范围选择 Node、Python 或浏览器验证。
