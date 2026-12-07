from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException, Header, Query
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from .db import Session, Resource, Job, dump, uid, now, event
from .contracts import JobInput
from .jobs import create_job
from .track_service import BULLET_ALGORITHM, shared, CATALOG, SOURCE_RULES
from wemove_codes import CodeError
from .block_kits import require_scheme_kit

class SchemeInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    project_id: str
    data: dict
class SchemePatch(BaseModel):
    expected_version: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=120)
    data: dict
class SourceInput(BaseModel):
    value: str = Field(min_length=1, max_length=904)
    body: str = 'full'

def create_router(auth, wrap):
    router = APIRouter(prefix='/api/v1', dependencies=[Depends(auth)])
    def project(db, pid):
        p = db.get(Resource, pid)
        if not p or p.kind != 'projects': raise CodeError('PROJECT_NOT_FOUND', '项目不存在')
    def resource(db, rid):
        r = db.get(Resource, rid)
        if not r or r.kind != 'track-schemes': raise HTTPException(404, '方案不存在')
        return r

    @router.get('/block-catalog')
    def catalog(): return wrap(CATALOG)
    @router.get('/source-rules')
    def source_rules(): return wrap(SOURCE_RULES)
    @router.post('/source-codes/decode')
    def decode_source(body: SourceInput): return wrap(shared('decode', value=body.value, body=body.body))
    @router.post('/source-codes/encode')
    def encode_source(body: dict): return wrap(shared('encode', spec=body))
    @router.post('/source-codes/six-bit')
    def six_source(body: dict): return wrap(shared('six', value=body.get('value'), representation=body.get('representation', 'binary')))
    @router.get('/source-rules/point-statistics')
    def statistics(body: str = 'full'):
        if body not in SOURCE_RULES['bodies']:
            raise CodeError('UNKNOWN_BODY', '基础形状不存在')
        return wrap(shared('point-statistics', body=body))
    @router.get('/track-examples')
    def examples(): return wrap(shared('examples'))
    @router.get('/track-schemes')
    def schemes(project_id: str, page: int = Query(1, ge=1), page_size: int = Query(100, ge=1, le=100)):
        with Session() as db:
            project(db, project_id)
            query = select(Resource).where(Resource.kind == 'track-schemes', Resource.project_id == project_id, Resource.status != 'archived').order_by(Resource.updated_at.desc()).offset((page-1)*page_size).limit(page_size)
            return wrap([dump(r) for r in db.scalars(query)], page=page, page_size=page_size)
    @router.post('/track-schemes', status_code=201)
    def create(body: SchemeInput):
        data = shared('validate', scheme=body.data)
        with Session.begin() as db:
            project(db, body.project_id)
            require_scheme_kit(db, data, body.project_id)
            r = Resource(kind='track-schemes', project_id=body.project_id, name=body.name, data=data, status='draft'); db.add(r); db.flush()
            event(db, 'track-scheme.created', r.id, {'name': r.name}, 'track-scheme')
            return wrap(dump(r))
    @router.get('/track-schemes/{rid}')
    def get(rid: str):
        with Session() as db: return wrap(dump(resource(db, rid)))
    @router.patch('/track-schemes/{rid}')
    def patch(rid: str, body: SchemePatch):
        data = shared('validate', scheme=body.data)
        with Session.begin() as db:
            r = resource(db, rid)
            require_scheme_kit(db, data, r.project_id)
            if r.status == 'published': raise CodeError('VERSION_IMMUTABLE', '已发布方案不能覆盖，请另存新草稿')
            changed = db.execute(update(Resource).where(Resource.id == rid, Resource.version == body.expected_version, Resource.status == 'draft').values(data=data, name=body.name, version=body.expected_version+1, updated_at=now())).rowcount
            if not changed: raise CodeError('VERSION_CONFLICT', '方案已被其他编辑修改，请重新载入')
            db.expire_all(); event(db, 'track-scheme.saved', rid, {'version': body.expected_version+1}, 'track-scheme')
            return wrap(dump(resource(db, rid)))
    @router.post('/track-schemes/validate')
    def validate(body: dict):
        scheme = shared('validate', scheme=body.get('scheme', body))
        return wrap({'scheme': scheme, 'geometry_check': shared('check', scheme=scheme)})
    @router.post('/track-schemes/{rid}/versions', status_code=201)
    def publish(rid: str, body: dict):
        with Session.begin() as db:
            r = resource(db, rid)
            require_scheme_kit(db, r.data, r.project_id)
            issues = shared('structural-issues', scheme=r.data)
            if issues: raise CodeError('INVALID_PLACEMENT', '；'.join(issues))
            job = db.get(Job, body.get('simulation_job_id', ''))
            if not job or job.project_id != r.project_id or job.job_type != 'marble.simulate' or job.status != 'succeeded': raise CodeError('SIMULATION_REQUIRED', '需要本项目已完成的服务器滚珠仿真')
            if job.request.get('algorithm_version_id') != BULLET_ALGORITHM: raise CodeError('SIMULATION_STALE', '请使用当前 Bullet 引擎重新运行仿真')
            result = job.result['outputs']['simulation']
            check = shared('check', scheme=r.data)
            if not result.get('reached') or result['scheme_hash'] != check['scheme_hash']: raise CodeError('SIMULATION_STALE', '方案未通过仿真或仿真输入版本已失效')
            version = Resource(kind='track-scheme-versions', project_id=r.project_id, name=r.name, status='published', data={'scheme': r.data, 'simulation_job_id': job.id, 'parent_id': rid, 'parent_version': r.version})
            db.add(version); db.flush(); event(db, 'track-scheme.published', version.id, {'source_id': rid}, 'track-scheme')
            return wrap(dump(version))
    @router.post('/marble-simulation-jobs', status_code=202)
    def simulate(body: dict, idempotency_key: str | None = Header(default=None)):
        request = JobInput(job_type='marble.simulate', project_id=body['project_id'], algorithm_version_id=BULLET_ALGORITHM, inputs={'scheme': body['scheme']})
        return wrap(create_job(request, idempotency_key))
    @router.post('/assembly-ai-jobs', status_code=202)
    def ai(body: dict, idempotency_key: str | None = Header(default=None)):
        request = JobInput(job_type='assembly.ai_plan', project_id=body['project_id'], algorithm_version_id='assembly-ai@1', seed=body.get('seed', 42), inputs=body)
        return wrap(create_job(request, idempotency_key))
    @router.post('/track-simulation-records', status_code=201)
    def client_record(body: dict):
        scheme = shared('validate', scheme=body['scheme'])
        with Session.begin() as db:
            project(db, body['project_id'])
            result = dict(body['result']); result['provenance'] = 'browser_reported'; result['server_verified'] = False
            r = Resource(kind='track-client-reports', project_id=body['project_id'], name='浏览器滚珠仿真报告', data={'scheme': scheme, 'result': result})
            db.add(r); db.flush(); return wrap(dump(r))
    @router.post('/track-build-plans', status_code=201)
    def plan(body: dict):
        scheme = shared('validate', scheme=body['scheme']); check = shared('check', scheme=scheme)
        issues = shared('structural-issues', scheme=scheme)
        if issues: raise CodeError('INVALID_PLACEMENT', '；'.join(issues))
        with Session.begin() as db:
            project(db, body['project_id'])
            require_scheme_kit(db, scheme, body['project_id'])
            job = db.get(Job, body.get('simulation_job_id', ''))
            if not job or job.status != 'succeeded' or job.job_type != 'marble.simulate' or job.project_id != body['project_id']: raise CodeError('SIMULATION_REQUIRED', '需要服务器滚珠仿真结果')
            if job.request.get('algorithm_version_id') != BULLET_ALGORITHM: raise CodeError('SIMULATION_STALE', '请使用当前 Bullet 引擎重新运行仿真')
            result = job.result['outputs']['simulation']
            if not result['reached'] or result['scheme_hash'] != check['scheme_hash']: raise CodeError('SIMULATION_STALE', '仿真未通过或输入版本不一致')
            plan = shared('plan', scheme=scheme); plan['simulation_job_id'] = job.id
            r = Resource(kind='track-build-plans', project_id=body['project_id'], name=scheme['name'], data=plan, status='draft'); db.add(r); db.flush()
            event(db, 'track-build-plan.created', r.id, {'simulation_job_id': job.id}, 'build-plan'); return wrap(dump(r))
    return router
