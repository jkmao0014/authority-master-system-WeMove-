# GNN 套装库存绑定 v1

后续状态：第二步已接入12套原始渲染版模型和12号，见 [渲染版套装支持](gnn-rendered-kit-support-v1.md)。下文记录第一步完成时的边界与证据。

2026-11-04：完成套装库存接线与结果库存校验。生成器、模型权重、物理引擎均未修改。

## 使用方式

积木中心 → 类型与套装 → 用于搭建 → 载入套装 → 虚拟搭建 → GNN自动设计。

GNN窗口显示该套装的冻结版本和完整库存，使用整套库存重新设计，而不是续搭当前草稿。套装模式仅使用逐步GNN、自动块数；不要求用尽库存。普通支撑同样从套装扣除，不提供额外72块库存。原有自由选材模式仍可明确切换使用。

## 数据流与校验

- 套装模式的设计请求只发送 `kit: {id, version, project_id}` 及搜索参数，不发送自填库存、支撑或固定块数。
- API从已登记的项目套装历史版本读取冻结库存，检查型号、来源GLB哈希与GNN服务一致。拒绝套装模式下的额外库存覆盖以及旧整轨排序模型。
- API将搜索ID、候选ID和冻结套装保存在 `gnn-kit-searches` 资源中，不依赖浏览器或单进程内存。
- 载入候选时，API恢复套装并调用已有 `WTrack.validate` / `assertStock` 校验。支撑、功能实体均计入消耗，重复通道访问不新增实体。
- `base/base` 与 `edited/1` 的来源GLB哈希一致时，支撑定义恢复成套装实际采用的型号身份，避免库存键不匹配。
- 切换或退出套装会清除旧GNN结果；载入结果保留套装，继续受到编辑、保存、仿真的既有库存约束。

## 本步的边界

12套随机套装使用 `rendered/1` 至 `rendered/12` 和 `rendered/MK`。当前生成器只接入 `edited/2` 至 `edited/11`、`edited/MK` 与普通支撑。因此这12套的库存可以显示，但自动设计被前后端明确拦截。不会按数字编号换成edited版本，也不会忽略12号。接入这些实际模型属于下一步。

## 验证

命令（平台目录，UTF-8与既有Python环境）：

```powershell
$env:PYTHONPATH='services/api;packages/wemove-codes;packages/python-sdk;.'
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests/python -p 'test_gnn*_unittest.py' -v
.\.venv\Scripts\python.exe -X utf8 scripts/build_web.py --ui-only
```

10项专项测试通过，覆盖原接口兼容、库存覆盖拒绝、版本及项目隔离、候选归属、模型及哈希拒绝、支撑身份、超库存拦截，以及新router从数据库恢复套装。

实际调用当前GNN服务，在隔离的临时套装登记库中使用16块edited模型库存（其中仅1块普通支撑），64主展开预算、1–2层范围，得到4条候选。载入后分别使用4、6、2、3块，均保留冻结套装、无超库存、无额外支撑。证据：`output/gnn-kit-binding/v1/supported-kit-native-smoke.json`。该检查未运行物理仿真、未生成训练标签、未训练模型，不证明候选能完整通过。

实际平台API对随机01渲染版套装返回422及模型未接入说明。Playwright从积木中心载入随机01后，确认GNN窗口显示16块的全部型号和数量、无额外支撑输入、无随机库存按钮、固定为自动块数，未接入模型时禁用生成。截图：`output/playwright/gnn-kit-stock-bound.png`。浏览器初始阶段仍有既有 `local-project` 的3个422请求和WebGL性能警告，后续本流程无新增错误。
