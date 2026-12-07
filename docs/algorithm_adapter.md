# 算法适配

实际运行入口：algorithms/mock/provider.py 的 DemoProvider；任务领域输入校验由 validate 执行，run 接收 request 与 context。context提供progress、artifact、json_artifact、resource；进度/产物阶段检查取消。元数据和结果明确execution_mode。

演示任务：geometry.generate、texture.generate、assembly.plan、simulation.validate、perception.detect、pose.estimate、grasp.plan、benchmark.run。workflow.demo是后台粗粒度任务链，停止于审核，不执行机器人。

algorithms/remote_rest/provider.py 是HTTPS白名单远程适配示例，默认不注册，不会未经授权调用外部接口。接入实际算法需要增加专属Pydantic输入输出schema、登记版本/权重/坐标/支持规则、选择Provider、契约测试与取消/超时策略。当前不能仅在页面写一个任意模型名就运行真实推理；未知algorithm_version_id被拒绝。

任务输出不能只是一张渲染图；原始预测、位姿、候选、失败样本应保存JSON与artifact。GPU推理环境、模型权重和正式数据不在本交付中。
