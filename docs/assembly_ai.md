# AI 搭建接口

接口：POST /api/v1/assembly-ai-jobs。输入 assembly-ai-request@1，字段包括 project_id、prompt、seed、initial_scheme、catalog、target、constraints、output_schema。返回202与job身份，通用任务接口提供状态、错误、进度、取消和结果。

实际 Provider 通过后台环境配置 ASSEMBLY_AI_URL、ASSEMBLY_AI_ALLOWED_HOSTS 和 ASSEMBLY_AI_TOKEN。只允许固定主机、禁止重定向，限制响应大小和运行预算；密钥不下发浏览器。无配置时明确返回503/AI_PROVIDER_NOT_CONFIGURED。

服务接受平台请求 JSON，返回完整 wemove-track-scheme@1 或 `{"scheme": {...}}`。约束包含整数毫米位置、正交旋转、允许多层与自由下落。模型必须来自冻结的资源目录；源代码或可执行脚本不是合法结果。返回内容先经过方案、摘要、引用、姿态和结构校验。结果作为草稿载入，继续运行实际滚珠仿真；AI 返回的成功字段不会作为验收依据。

```python
from pathlib import Path
import json, os
from wemove_sdk import WemoveClient
client = WemoveClient(base_url=os.environ['WEMOVE_API_URL'], token=os.environ.get('WEMOVE_TOKEN', ''))
project = client.projects.create(name='轨道方案研究')
scheme = json.loads(Path('sample_data/schemes/flat-three.json').read_text())
record = client.track_schemes.create(project_id=project.id, name=scheme['name'], data=scheme)
job = client.marbles.simulate(project_id=project.id, scheme=scheme)
result = client.jobs.wait(job.id, timeout_s=120)
print(result.result.outputs.simulation.reached)
```

Python SDK 包位于 packages/python-sdk。实际AI服务配置后使用 client.assembly_ai.generate；未配置时仍可从页面导出请求JSON，导入外部算法返回的标准方案进行校验。模型质量、物理可行性与真实机器人执行分别验收。

## 类型和数量

`inventory.kit` 是冻结套装，`inventory.remaining` 保存各定义的剩余数量。`initial_scheme.kit` 与 `constraints.enforce_inventory` 表示本次任务使用的物料边界。`catalog` 取完整套装定义，不受页面搜索筛选影响。服务器将输出绑定到请求的冻结套装，再校验每种形状及总数量；AI 不能通过省略套装字段、更换摘要或宣称成功跳过这些检查。更换类型应先在项目中建立并加载对应清单。
