from __future__ import annotations
import os
from urllib.parse import urlsplit
import httpx
from .contracts import AlgorithmResult
from .track_service import BULLET_ALGORITHM, shared
from .db import Session
from .block_kits import require_scheme_kit
from wemove_codes import CodeError

class TrackProvider:
    def metadata(self):
        return {'algorithm_id': 'track-engine', 'version': '3.1', 'task_types': ['marble.simulate', 'assembly.ai_plan'], 'capabilities': ['source_mesh_contacts', 'scheme_validation', 'goal_events', 'post_goal_dynamics'], 'execution_mode': 'simulation'}

    def validate(self, request):
        if request.job_type == 'marble.simulate':
            if request.algorithm_version_id != BULLET_ALGORITHM:
                raise CodeError('UNSUPPORTED_ALGORITHM', '滚珠仿真使用已登记的 Bullet 版本')
            scheme = shared('validate', scheme=request.inputs.get('scheme'))
            with Session() as db:
                require_scheme_kit(db, scheme, request.project_id)
            ready = shared('simulation-ready', scheme=scheme)
            if not ready['ready']:
                raise CodeError('SIMULATION_INPUT_INVALID', ready['reason'])
        elif request.job_type == 'assembly.ai_plan':
            if request.algorithm_version_id != 'assembly-ai@1':
                raise CodeError('UNSUPPORTED_ALGORITHM', 'AI 搭建 Provider 版本无效')
            endpoint = os.getenv('ASSEMBLY_AI_URL', '')
            if not endpoint:
                raise CodeError('AI_PROVIDER_NOT_CONFIGURED', '尚未配置 AI 搭建服务；可导出请求 JSON 对接算法')
            url = urlsplit(endpoint)
            allowed = [x.strip() for x in os.getenv('ASSEMBLY_AI_ALLOWED_HOSTS', '').split(',') if x.strip()]
            if url.scheme not in ['http', 'https'] or url.username or url.password or url.hostname not in allowed:
                raise CodeError('AI_ENDPOINT_DENIED', 'AI 服务地址不在管理员配置的主机白名单中')
            initial = shared('validate', scheme=request.inputs.get('initial_scheme'))
            with Session() as db:
                require_scheme_kit(db, initial, request.project_id)

    def run(self, request, context):
        self.validate(request)
        context.progress(10, '已冻结方案、模型版本与参数')
        if request.job_type == 'marble.simulate':
            context.progress(25, '三角网格碰撞与重力刚体仿真')
            result = shared('simulate', scheme=request.inputs['scheme'])
            context.progress(90, '保存滚珠接触、到达结果与实际轨迹')
            artifact = context.json_artifact(result, 'marble-simulation.json')
            record = context.resource('track-simulations', '滚珠物理仿真', result, 'published')
            return AlgorithmResult(execution_mode='simulation', outputs={'simulation': result, 'simulation_id': record['id']}, artifacts=[artifact], metrics={'goal_reached': int(result['reached']), 'elapsed_s': result['elapsed_s']})
        context.progress(20, '请求已配置的 AI 搭建服务')
        headers = {'Content-Type': 'application/json'}
        token = os.getenv('ASSEMBLY_AI_TOKEN', '')
        if token:
            headers['Authorization'] = 'Bearer ' + token
        try:
            with httpx.Client(timeout=90, trust_env=False, follow_redirects=False) as client:
                with client.stream('POST', os.environ['ASSEMBLY_AI_URL'], json={**request.inputs, 'seed': request.seed}, headers=headers) as response:
                    response.raise_for_status()
                    body = b''
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) > 2_000_000:
                            raise CodeError('AI_OUTPUT_LIMIT', 'AI 返回方案超过 2 MB')
            import json
            output = json.loads(body)
        except (httpx.HTTPError, ValueError) as exc:
            raise CodeError('AI_PROVIDER_ERROR', 'AI 服务响应失败或 JSON 不合法') from exc
        if not isinstance(output, dict):
            raise CodeError('AI_OUTPUT_INVALID', 'AI 输出须为方案 JSON 对象')
        raw = output.get('scheme', output)
        if not isinstance(raw, dict):
            raise CodeError('AI_OUTPUT_INVALID', 'scheme 须为方案 JSON 对象')
        if request.inputs.get('initial_scheme', {}).get('kit'):
            raw['kit'] = request.inputs['initial_scheme']['kit']
        scheme = shared('validate', scheme=raw)
        with Session() as db:
            require_scheme_kit(db, scheme, request.project_id)
        check = shared('check', scheme=scheme)
        context.progress(90, 'AI 草稿完成模型、位姿和端口校验')
        artifact = context.json_artifact({'scheme': scheme, 'geometry_check': check}, 'ai-assembly-draft.json')
        record = context.resource('track-schemes', scheme['name'], scheme, 'draft')
        return AlgorithmResult(execution_mode='real', outputs={'scheme': scheme, 'record_id': record['id'], 'geometry_check': check, 'provider_scope': 'configured_remote_algorithm', 'hardware_execution': False}, artifacts=[artifact], warnings=['AI 输出为方案草稿；须通过滚珠仿真与执行审核'])

PROVIDER = TrackProvider()
