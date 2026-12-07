# 类型、套装与库存

## 数据含义

积木中心管理几何定义；类型管理一次装箱的组合与数量。相同几何可在多种类型中复用，每种类型独立设置数量。例如一套 16 块由 A×4、B×6、C×1、D×5 组成，搭建时只能使用这份清单。统计按完整几何定义，而非显示名称、列表序号或放置朝向。

标准类型 01–13 是容量为 16 的待配置模板，不包含推测的实体装箱数据。`kit-learning-16` 是可直接加载的组合示例。类型数量不限制为 13，可继续新增。

## 配置流程

“类型与套装”页新建类型，填写名称、总数和描述，从积木中心选择形状并设置正整数数量。重复选择同一形状会增加其数量。总量不超过容量时可以保存草稿，恰好配齐后才允许载入搭建。名称、说明和数量均可编辑；修改生成新版本，已有方案保持冻结版本。

载入时显式选择“保留结构并检查库存”或“清空结构，开始搭建”。前者逐定义核对现有实例，不满足时保留原场景；后者清空结构及编辑历史，使用新套装开始。切换“自由选材”明确解除当前方案的物料限制，不用于表示一个完整套装的使用情况。

## 用量规则

放置、复制、方案导入和 AI 草稿都检查单种数量与总量。删除归还相应形状；旋转、移动、锁定、隐藏均不改变数量。撤销和重做从实际实例重算，不累加独立计数器。无剩余时禁用该形状。一次方案编辑代表使用一套，多个方案之间不共享扣减；实体仓库预留不是此清单的职责。

方案导入按当前套装检查，省略文件中的套装字段不会解除已载入的物料边界。API 校验定义哈希、套装内容摘要、项目归属和已登记版本。修改明细后重新计算的摘要也必须匹配服务器已登记版本。

## 契约

```json
{
  "schema_version": "block-kit@1",
  "capacity": 16,
  "description": "研究组配套积木",
  "items": [
    {"definition": {"kind": "catalog", "model_id": "edited/2", "model_sha256": "<模型实际摘要>"}, "name": "直轨", "quantity": 16}
  ]
}
```

`block-kit@1` 只保存可声明的数据，无可执行脚本。API 记录外层包含 `id`、`name`、`version`、`status`。`freezeKit` 要求类型处于 active 且数量配齐，输出 `id`、`name`、`version`、规范 `data` 和 SHA-256，存入方案 `kit` 字段。导出的套装文件格式为 `block-kit-file@1`，包含名称和 data；可跨项目登记为新的类型。

## REST

| 接口 | 作用 |
|---|---|
| GET /api/v1/block-kits?project_id=… | 查询类型，按项目初始化模板，支持分页 |
| POST /api/v1/block-kits | 新增类型 |
| GET /api/v1/block-kits/{id} | 类型详情 |
| PATCH /api/v1/block-kits/{id} | expected_version 乐观锁编辑 |
| GET /api/v1/block-kits/{id}/versions | 版本历史 |
| POST /api/v1/block-kits/{id}/snapshot | 创建可用于方案的冻结引用 |
| DELETE /api/v1/block-kits/{id}?expected_version=… | 归档类型 |
| POST /api/v1/block-kits/{id}/restore | 按版本恢复 |

Python SDK 通过 `client.block_kits` 提供 create、list、update、snapshot、versions、archive、restore。前端和后台都使用 `packages/track-core/kits.ts` 的规范化与用量检查；服务器持久化在 `services/api/wemove/block_kits.py`。现有项目资源表即可保存套装及版本，不另行复制模型网格。
