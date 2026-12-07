from __future__ import annotations
import os,json,asyncio,hashlib,secrets,time
from contextlib import asynccontextmanager
from fastapi import FastAPI,Request,Depends,Header,HTTPException,UploadFile,File,Query
from fastapi.responses import JSONResponse,Response,StreamingResponse,FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from sqlalchemy import select,func
from .db import Session,Resource,Job,Event,dump,init,uid,event,now,ROOT
from .contracts import CodeInput,ProjectInput,JobInput,VersionPatch,ExecutionInput
from .jobs import create_job,recover,PROVIDER
from .seed import seed
from .storage import store
from .domain import validate_structure
from .robotics import new_execution,session_action,get_resource
from wemove_codes import RULE,decode,encode,block_ref,validate,legacy_decode,CodeError,canonical,sha256
@asynccontextmanager
async def lifespan(app):
    init();seed()
    if os.getenv('WEMOVE_RECOVER','1')=='1':recover()
    yield
app=FastAPI(title='浙江工业大学数学与智能应用研究院 · 模块化 Sim2Real',version='0.3.0',lifespan=lifespan,description='48 mm 模块化搭建、原生编码与滚珠物理仿真；真实机器人入口关闭。')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(','),allow_methods=['GET','POST','PATCH','DELETE'],allow_headers=['Authorization','Content-Type','Idempotency-Key','Last-Event-ID'])
def wrap(data,**meta):return {'data':data,'meta':{'trace_id':uid(),**meta}}
async def auth(request:Request):
    token=os.getenv('WEMOVE_ADMIN_TOKEN','')
    if token and not secrets.compare_digest(request.headers.get('authorization',''),'Bearer '+token):raise HTTPException(401,'需要登录：请在设置中填写部署管理员 Token')
    return 'admin' if token else 'local-demo-user'
@app.exception_handler(CodeError)
async def code_error(request,exc):return JSONResponse(status_code=503 if exc.code=='AI_PROVIDER_NOT_CONFIGURED' else 409 if any(k in exc.code for k in ['CONFLICT','BUSY','LOCKED']) else 422,content={'error':{'code':exc.code,'message':str(exc),'details':{'path':exc.path},'trace_id':uid()}})
@app.exception_handler(RequestValidationError)
async def validation_error(request,exc):return JSONResponse(status_code=422,content={'error':{'code':'VALIDATION_ERROR','message':'请求字段校验失败','details':json.loads(exc.json()) if hasattr(exc,'json') else str(exc),'trace_id':uid()}})
@app.exception_handler(HTTPException)
async def http_error(request,exc):return JSONResponse(status_code=exc.status_code,content={'error':{'code':'HTTP_'+str(exc.status_code),'message':str(exc.detail),'details':{},'trace_id':uid()}})
@app.get('/api/v1/health')
def health():
    with Session() as db:db.execute(select(1))
    return wrap({'status':'ok','mode':'mock','database':'ok','worker':os.getenv('TASK_MODE','local'),'real_execution_enabled':False,'auth_mode':'token' if os.getenv('WEMOVE_ADMIN_TOKEN') else 'open-local-demo','rule_pack':RULE['code']})
@app.get('/api/v1/bootstrap',dependencies=[Depends(auth)])
def bootstrap():
    with Session() as db:
        resources=[dump(r) for r in db.scalars(select(Resource).where(Resource.status!='archived').order_by(Resource.created_at))]
        jobs=[dump(j) for j in db.scalars(select(Job).order_by(Job.created_at.desc()).limit(100))]
        return wrap({'resources':resources,'jobs':jobs,'rule_pack':RULE,'mode':'server-mock'})
@app.post('/api/v1/block-codes/decode',dependencies=[Depends(auth)])
def decode_code(source:CodeInput):
    s=decode(source.value) if source.scheme=='numeric_v1' else legacy_decode(source.scheme,source.value,source.representation,source.rule_pack_id,source.body_kind,source.profile_id)
    if source.rule_pack_id and source.rule_pack_id!=s['rule_pack_id'] or source.body_kind and source.body_kind!=s['body_kind']:raise CodeError('INPUT_VERSION_MISMATCH','额外上下文与完整编码冲突')
    return wrap({'canonical_code':encode(s),'spec':s,'block_ref':block_ref(s),'validation':{'valid':True},'dependencies':[{'code':RULE['code'],'sha256':RULE['sha256']}],'geometry_status':'not_requested','rule_source':RULE['source']})
@app.post('/api/v1/block-codes/encode',dependencies=[Depends(auth)])
def encode_code(spec:dict):return wrap({'canonical_code':encode(spec),'spec':validate(spec),'block_ref':block_ref(spec)})
@app.post('/api/v1/block-codes/validate',dependencies=[Depends(auth)])
def validate_code(source:CodeInput):return decode_code(source)
@app.post('/api/v1/block-codes/resolve-batch',dependencies=[Depends(auth)])
def resolve_batch(body:dict):
    sources=body.get('sources',[])
    if len(sources)>100:raise CodeError('BATCH_LIMIT','批量最多 100 个')
    results=[]
    for source in sources:
        try:results.append({'ok':True,**decode_code(CodeInput.model_validate(source))['data']})
        except CodeError as exc:results.append({'ok':False,'error':{'code':exc.code,'message':str(exc)}})
    if body.get('strict') and any(not r['ok'] for r in results):raise CodeError('BATCH_FAILED','严格模式含无效项，未写入数据')
    return wrap(results)
@app.get('/api/v1/rule-packs',dependencies=[Depends(auth)])
def rule_list():return wrap([RULE])
@app.get('/api/v1/rule-packs/{rid}',dependencies=[Depends(auth)])
def rule_get(rid:str):
    if rid!=RULE['code']:raise CodeError('UNKNOWN_RULE_PACK','规则未提供')
    return wrap(RULE)
@app.post('/api/v1/rule-packs/import',dependencies=[Depends(auth)])
def rule_import(body:dict):
    if body.get('code')==RULE['code'] and body!=RULE:raise CodeError('RULE_PACK_CONFLICT','同编号规则不可改变')
    if body!=RULE:raise CodeError('UNSUPPORTED_RULE_PACK','新规则发布器尚未开放；需先接入并通过几何回归测试')
    return wrap(RULE)
@app.get('/api/v1/projects',dependencies=[Depends(auth)])
def projects():return list_kind('projects')
@app.post('/api/v1/projects',status_code=201,dependencies=[Depends(auth)])
def project_create(req:ProjectInput):
    with Session.begin() as db:
        r=Resource(kind='projects',name=req.name,status='active',data={'description':req.description,'execution_mode':'mock','coordinate':'Z-up · 米 · xyzw'});db.add(r);db.flush();return wrap(dump(r))
@app.post('/api/v1/jobs',status_code=202,dependencies=[Depends(auth)])
def submit(req:JobInput,idempotency_key:str|None=Header(default=None)):
    return wrap(create_job(req,idempotency_key))
@app.get('/api/v1/jobs',dependencies=[Depends(auth)])
def jobs_list(project_id:str|None=None,status:str|None=None,job_type:str|None=None,page:int=Query(1,ge=1),page_size:int=Query(50,ge=1,le=100)):
    with Session() as db:
        q=select(Job)
        if project_id:q=q.where(Job.project_id==project_id)
        if status:q=q.where(Job.status==status)
        if job_type:q=q.where(Job.job_type==job_type)
        count=db.scalar(select(func.count()).select_from(q.subquery()));return wrap([dump(j) for j in db.scalars(q.order_by(Job.created_at.desc()).offset((page-1)*page_size).limit(page_size))],total=count,page=page,page_size=page_size)
@app.get('/api/v1/jobs/{jid}',dependencies=[Depends(auth)])
def job_get(jid:str):
    with Session() as db:
        j=db.get(Job,jid)
        if not j:raise HTTPException(404,'任务不存在')
        result=dump(j);result['events']=[dump(e) for e in db.scalars(select(Event).where(Event.resource_id==jid).order_by(Event.event_id))];return wrap(result)
@app.post('/api/v1/jobs/{jid}/cancel',dependencies=[Depends(auth)])
def cancel_job(jid:str):
    with Session.begin() as db:
        j=db.get(Job,jid)
        if not j:raise HTTPException(404,'任务不存在')
        if j.status in ['queued','running']:
            j.cancel_requested=1
            if j.status=='queued':j.status='canceled';j.finished_at=now()
            event(db,'job.cancel_requested',jid,{'message':'取消请求已记录；等待可取消阶段确认'})
        return wrap(dump(j))
@app.post('/api/v1/jobs/{jid}/retry',status_code=202,dependencies=[Depends(auth)])
def retry_job(jid:str,body:dict|None=None):
    with Session() as db:
        j=db.get(Job,jid)
        if not j:raise HTTPException(404,'任务不存在')
        if j.status not in ['failed','canceled'] or j.job_type.startswith('robot.'):raise CodeError('RETRY_FORBIDDEN','只有失败或取消的计算任务可派生重试；机器人动作不重试')
        req=JobInput.model_validate(j.request)
        if body and body.get('clear_injected_failure'):req.parameters={**req.parameters,'inject_failure':False}
    return wrap(create_job(req))
@app.get('/api/v1/events/stream',dependencies=[Depends(auth)])
async def events(request:Request,last_event_id:int=0):
    start=max(last_event_id,int(request.headers.get('last-event-id','0')))
    async def stream():
        cursor=start
        while not await request.is_disconnected():
            with Session() as db:rows=[dump(e) for e in db.scalars(select(Event).where(Event.event_id>cursor).order_by(Event.event_id).limit(100))]
            for e in rows:
                cursor=e['event_id'];yield f'id: {cursor}\nevent: update\ndata: {json.dumps(e,ensure_ascii=False)}\n\n'
            if not rows:yield ': keepalive\n\n'
            await asyncio.sleep(.5)
    return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})
@app.post('/api/v1/structure-imports/validate',dependencies=[Depends(auth)])
def validate_import(body:dict):return wrap({'valid':True,'structure':validate_structure(body),'missing_dependencies':[],'size_bytes':len(json.dumps(body).encode())})
@app.post('/api/v1/structure-imports',status_code=201,dependencies=[Depends(auth)])
def import_structure(body:dict):
    structure=validate_structure(body['structure'])
    with Session.begin() as db:
        get_resource(db,body['project_id'],'projects');r=Resource(kind='structures',project_id=body['project_id'],name=body.get('name','导入结构'),data=structure);db.add(r);db.flush();return wrap(dump(r))
@app.post('/api/v1/geometry/ensure',dependencies=[Depends(auth)])
def ensure_geometry(body:dict,idempotency_key:str|None=Header(None)):
    code=body.get('geometry_code') or body.get('block',{}).get('geometry_code');s=decode(code);profile=body.get('output_profile','standard');key=sha256(block_ref(s)['definition_hash']+RULE['generator_version']+profile)
    with Session() as db:
        r=db.scalar(select(Resource).where(Resource.kind=='geometry-manifests',Resource.name==key,Resource.status=='published'))
        if r:return wrap({'status':'ready','manifest_id':r.id,'manifest':r.data,'cache_hit':True})
    req=JobInput(job_type='geometry.generate',project_id=body['project_id'],inputs={'geometry_code':code},parameters={'output_profile':profile})
    result=create_job(req,'geometry:'+key)
    # Failed computations can be explicitly retried via /jobs/{id}/retry; never count as a cache hit.
    return JSONResponse(status_code=202,content=wrap({'status':result['status'],'job_id':result['id'],'cache_hit':False}))
@app.post('/api/v1/artifacts/uploads',status_code=201,dependencies=[Depends(auth)])
async def upload(file:UploadFile=File(...),project_id:str=Query(...)):
    allowed={'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.json':'application/json','.ply':'application/octet-stream','.npy':'application/octet-stream','.glb':'model/gltf-binary'}
    from pathlib import Path
    ext=Path(file.filename or '').suffix.lower()
    if ext not in allowed:raise CodeError('UNSUPPORTED_MEDIA','仅允许 PNG/JPEG/JSON/PLY/NPY/GLB')
    content=await file.read(20*1024*1024+1)
    if len(content)>20*1024*1024:raise CodeError('UPLOAD_LIMIT','单文件最大 20 MB')
    if ext in ['.png','.jpg','.jpeg']:
        from PIL import Image
        from io import BytesIO
        try:
            im=Image.open(BytesIO(content));im.verify()
        except Exception:raise CodeError('INVALID_IMAGE','图片内容无效')
    if ext=='.json':
        try:json.loads(content)
        except Exception:raise CodeError('INVALID_JSON','JSON 内容无效')
    with Session.begin() as db:
        get_resource(db,project_id,'projects');art=store().put(db,content,allowed[ext],Path(file.filename or 'upload').name,project_id)
    return wrap(art)
@app.get('/api/v1/artifacts/{rid}/download',dependencies=[Depends(auth)])
def download_artifact(rid:str):
    with Session() as db:r=get_resource(db,rid,'artifacts');data=r.data;name=r.name
    content=store().get(data['object_key'])
    from urllib.parse import quote
    return Response(content,media_type=data['media_type'],headers={'Content-Disposition':f"attachment; filename*=UTF-8''{quote(name)}",'X-Content-Type-Options':'nosniff','Content-Security-Policy':"sandbox"})
@app.post('/api/v1/robot-executions',status_code=201,dependencies=[Depends(auth)])
def exec_create(req:ExecutionInput):return wrap(new_execution(req))
@app.post('/api/v1/robot-executions/{rid}/{action}',dependencies=[Depends(auth)])
def exec_action(rid:str,action:str,body:dict|None=None,idempotency_key:str|None=Header(None)):
    return wrap(session_action(rid,action,idempotency_key,bool(body and body.get('acknowledged'))))
@app.get('/api/v1/robot-cells',dependencies=[Depends(auth)])
def cells():
    import httpx
    try:
        with httpx.Client(timeout=1,trust_env=False) as c:r=c.get(os.getenv('GATEWAY_URL','http://127.0.0.1:8012')+'/health');r.raise_for_status();state=r.json()
    except Exception:state={'status':'disconnected'}
    return wrap([{'id':'mock-cell','name':'Mock 机器人工作站','mode':'mock','real_execution_enabled':False,'state':state}])
@app.get('/api/v1/benchmark-runs/compare',dependencies=[Depends(auth)])
def compare(ids:str):
    rr=ids.split(',')
    if not 2<=len(rr)<=5:raise CodeError('COMPARE_LIMIT','请比较 2–5 次运行')
    with Session() as db:runs=[dump(get_resource(db,rid,'benchmark-runs')) for rid in rr]
    fields=['benchmark_type','dataset_version','evaluator_version','budget','execution_mode'];base=runs[0]['data']['run_manifest'];diff=[k for k in fields if any(r['data']['run_manifest'].get(k)!=base.get(k) for r in runs[1:])];return wrap({'comparable':not diff,'incompatible_fields':diff,'runs':runs})
# Versioned resources share the same repository; published records are immutable.
def list_kind(kind,project_id=None,page=1,page_size=50):
    with Session() as db:
        q=select(Resource).where(Resource.kind==kind)
        if project_id:q=q.where(Resource.project_id==project_id)
        return wrap([dump(r) for r in db.scalars(q.order_by(Resource.created_at.desc()).offset((page-1)*page_size).limit(page_size))])
KINDS=['projects','block-definitions','block-types','structures','build-plans','texture-assets','geometry-manifests','perception-snapshots','algorithm-versions','benchmarks','dataset-versions','benchmark-runs','robot-executions','artifacts','workflow-runs']
def register_kind(kind):
    def listing(project_id:str|None=None,page:int=Query(1,ge=1),page_size:int=Query(50,ge=1,le=100)):return list_kind(kind,project_id,page,page_size)
    def get(rid:str):
        with Session() as db:return wrap(dump(get_resource(db,rid,kind)))
    def make(body:dict):
        if kind in ['geometry-manifests','artifacts','benchmark-runs','robot-executions']:raise CodeError('MANAGED_RESOURCE','请通过对应任务或会话端点创建此资源')
        data=body.get('data',{})
        if kind=='structures':validate_structure(data)
        if kind=='block-definitions':data={**data,**block_ref(decode(data['geometry_code'])),'spec':decode(data['geometry_code']),'geometry_status':'not_generated'}
        with Session.begin() as db:
            if body.get('project_id'):get_resource(db,body['project_id'],'projects')
            r=Resource(kind=kind,project_id=body.get('project_id'),name=str(body.get('name','未命名'))[:180],data=data);db.add(r);db.flush();event(db,kind+'.created',r.id,{},kind);return wrap(dump(r))
    def patch(rid:str,req:VersionPatch):
        if kind in ['robot-executions','artifacts','geometry-manifests','benchmark-runs','perception-snapshots']:raise CodeError('MANAGED_RESOURCE','受管资源只允许通过任务或会话状态机变更')
        with Session.begin() as db:
            r=get_resource(db,rid,kind)
            if r.status in ['published','succeeded']:raise CodeError('IMMUTABLE_VERSION','已发布记录不能原地修改，请派生版本')
            if r.version!=req.expected_version:raise CodeError('VERSION_CONFLICT','版本已变化，请刷新后重试')
            if kind=='structures':validate_structure(req.data)
            if kind=='block-definitions':req.data={**req.data,**block_ref(decode(req.data.get('geometry_code'))),'spec':decode(req.data.get('geometry_code'))}
            if kind=='build-plans':
                active=db.scalars(select(Resource).where(Resource.kind=='robot-executions')).all()
                if any(x.data.get('plan_id')==rid and x.status not in ['COMPLETED','CANCELED'] for x in active):raise CodeError('PLAN_LOCKED','执行中的计划只读')
            r.data=req.data;r.version+=1;r.updated_at=now();event(db,kind+'.updated',r.id,{'version':r.version},kind);return wrap(dump(r))
    def publish(rid:str):
        if kind in ['robot-executions','artifacts','geometry-manifests','benchmark-runs','perception-snapshots']:raise CodeError('MANAGED_RESOURCE','受管资源不能手动发布')
        with Session.begin() as db:
            r=get_resource(db,rid,kind)
            if kind=='block-definitions':
                ref=block_ref(decode(r.data['geometry_code']));found=db.scalars(select(Resource).where(Resource.kind=='geometry-manifests',Resource.status=='published')).all()
                if not any(m.data.get('block_ref',{}).get('definition_hash')==ref['definition_hash'] for m in found):raise CodeError('GEOMETRY_NOT_READY','正式演示几何尚未生成，不能发布')
            if kind=='structures':validate_structure(r.data)
            r.status='published';event(db,kind+'.published',rid,{'version':r.version},kind);return wrap(dump(r))
    if kind!='projects':app.add_api_route('/api/v1/'+kind,listing,methods=['GET'],dependencies=[Depends(auth)],name='list_'+kind)
    if kind not in ['projects','robot-executions','artifacts']:app.add_api_route('/api/v1/'+kind,make,methods=['POST'],status_code=201,dependencies=[Depends(auth)],name='create_'+kind)
    app.add_api_route('/api/v1/'+kind+'/{rid}',get,methods=['GET'],dependencies=[Depends(auth)],name='get_'+kind)
    if kind in ['projects','structures','build-plans','block-definitions']:app.add_api_route('/api/v1/'+kind+'/{rid}',patch,methods=['PATCH'],dependencies=[Depends(auth)],name='patch_'+kind)
    if kind in ['block-definitions','structures','build-plans','texture-assets']:app.add_api_route('/api/v1/'+kind+'/{rid}/publish',publish,methods=['POST'],dependencies=[Depends(auth)],name='publish_'+kind)
for k in KINDS:register_kind(k)

from .track_routes import create_router as create_track_router
app.include_router(create_track_router(auth, wrap))

from .block_center import create_router as create_center_router
app.include_router(create_center_router(auth, wrap))

from .block_kits import create_router as create_kit_router
app.include_router(create_kit_router(auth, wrap))

from .gnn_routes import create_router as create_gnn_router
app.include_router(create_gnn_router(auth, wrap))
