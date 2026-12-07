# 轨道方案交换

主格式为 wemove-track-scheme@1。文件保存 scheme_id/name/category/revision、world_frame=world、unit=m、definitions、instances、connections、build_order、start、finish、ball。

定义二选一：catalog 对应 model_id/model_sha256；code 对应 geometry_code/rule_sha256。实例保存独立id、definition_ref、position_m和quaternion_xyzw。每个四元数须有限且归一化；锁定、隐藏和材质是独立属性。

起终点引用 instance_id 与 port_id。球参数为 radius_m、initial_speed_mps、friction、restitution。连接关系由当前几何重新计算；导入的连接记录不能绕过校验。

导入限制2MB、1000实例和200定义；拒绝悬空引用、重复顺序、摘要冲突、非单位四元数及内嵌网格/像素/手绘路径。导入失败保持原草稿。轨迹在独立仿真报告，不是方案运动指令。示例文件见 sample_data/schemes。

草稿允许断连，便于继续编辑。正式服务器版本与轨道计划要求同项目且方案摘要一致的成功仿真；改变任何输入后需要重新计算。

## 套装约束

方案的可选 `kit` 保存冻结的类型 ID、版本、规范明细和 SHA-256。明细以完整几何定义归并数量。导入时从全部放置实例重算库存，超量或套装外积木使导入整体失败；不改变原草稿。正在使用一套积木时，导入内容不能通过省略 `kit` 解除限制，须显式切换为自由选材。服务端另外核对同项目已登记的套装版本。
