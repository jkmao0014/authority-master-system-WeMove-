from __future__ import annotations
import json,threading,time,os,traceback
from concurrent.futures import ThreadPoolExecutor
from sqlalchemy import select,update
from .db import Session,Job,Resource,Outbox,event,dump,now,uid
from .contracts import JobInput,AlgorithmResult
from .storage import store
from wemove_codes import CodeError,canonical,sha256,create,block_ref
from algorithms.mock.provider import DemoProvider,Canceled
POOL=ThreadPoolExecutor(max_workers=2,thread_name_prefix='wemove-job');PROVIDER=DemoProvider()
class Context:
    def __init__(self,job_id:str):self.job_id=job_id
    def progress(self,value:int,message:str):
        with Session.begin() as db:
            job=db.get(Job,self.job_id)
            if job.cancel_requested:raise Canceled()
            job.progress=max(job.progress,min(99,value));event(db,'job.progress',job.id,{'progress':job.progress,'message':message})
        time.sleep(float(os.getenv('MOCK_STAGE_DELAY','0.08')))
    def artifact(self,content:bytes,media:str,name:str):
        with Session.begin() as db:
            job=db.get(Job,self.job_id)
            if job.cancel_requested:raise Canceled()
            return store().put(db,content,media,name,job.project_id,job.id)
    def json_artifact(self,obj,name):return self.artifact(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2).encode(),'application/json',name)
    def resource(self,kind,name,data,status='draft'):
        with Session.begin() as db:
            job=db.get(Job,self.job_id)
            if job.cancel_requested:raise Canceled()
            res=Resource(kind=kind,project_id=job.project_id,name=name,data={**data,'source_job_id':job.id},status=status);db.add(res);db.flush();event(db,kind+'.created',res.id,{'source_job_id':job.id},kind);return dump(res)

def provider_for(req):
    if req.job_type in ['marble.simulate','assembly.ai_plan']:
        from .track_provider import PROVIDER as track_provider
        return track_provider
    return PROVIDER

def create_job(req:JobInput,key:str|None=None,dispatch_now=True):
    provider_for(req).validate(req) if req.job_type!='workflow.demo' else None
    fullkey=f'{req.project_id}:{key}' if key else None
    with Session.begin() as db:
        p=db.get(Resource,req.project_id)
        if not p or p.kind!='projects':raise CodeError('PROJECT_NOT_FOUND','项目不存在')
        if fullkey:
            old=db.scalar(select(Job).where(Job.idempotency_key==fullkey))
            if old:
                if old.request!=req.model_dump():raise CodeError('IDEMPOTENCY_CONFLICT','同一幂等键不能提交不同任务')
                return dump(old)
        job=Job(project_id=req.project_id,job_type=req.job_type,request=req.model_dump(),idempotency_key=fullkey);db.add(job);db.flush();db.add(Outbox(job_id=job.id));event(db,'job.queued',job.id,{'job_type':req.job_type});result=dump(job)
    if dispatch_now:dispatch(result['id'])
    return result

def dispatch(job_id:str):
    if os.getenv('TASK_MODE','local')=='celery':
        from celery import Celery
        app=Celery('wemove',broker=os.environ['REDIS_URL']);app.send_task('wemove.execute',args=[job_id],queue='cpu')
    else:POOL.submit(execute,job_id)
    with Session.begin() as db:
        out=db.get(Outbox,job_id)
        if out:out.dispatched=1

def execute(job_id:str):
    with Session.begin() as db:
        job=db.get(Job,job_id)
        if not job or job.status!='queued':return
        changed=db.execute(update(Job).where(Job.id==job_id,Job.status=='queued').values(status='running',started_at=now())).rowcount
        if not changed:return
        req=JobInput.model_validate(job.request);event(db,'job.running',job_id,{'message':'任务开始','execution_mode':'mock'})
    ctx=Context(job_id)
    try:
        if req.job_type=='workflow.demo':
            from .seed import structure_demo
            ctx.progress(5,'创建端到端演示：真实编码 / 几何 + Mock 算法')
            outputs={};arts=[];s=req.inputs.get('structure') or structure_demo();code=next(iter(s['definitions'].values()))['geometry_code']
            stages=[('geometry.generate',{'geometry_code':code},{}),('texture.generate',{'geometry_code':code},{}),('assembly.plan',{'structure':s},{}),('simulation.validate',{'structure':s},{}),('perception.detect',{},{}),('benchmark.run',{}, {'benchmark_type':'recognition_2d'})]
            class StageContext:
                def __init__(self,base,index,total):self.base,self.index,self.total=base,index,total
                def progress(self,v,m):self.base.progress(5+int((self.index+v/100)*85/self.total),m)
                def artifact(self,*a):return self.base.artifact(*a)
                def json_artifact(self,*a):return self.base.json_artifact(*a)
                def resource(self,*a):return self.base.resource(*a)
            for i,(task,inputs,params) in enumerate(stages):
                result=PROVIDER.run(req.model_copy(update={'job_type':task,'inputs':inputs,'parameters':params}),StageContext(ctx,i,len(stages)));outputs[task]=result.model_dump();arts.extend(result.artifacts)
            snap=outputs['perception.detect']['outputs'];g=PROVIDER.run(req.model_copy(update={'job_type':'grasp.plan','inputs':{'snapshot_id':snap['snapshot_id'],'object':snap['objects'][0]},'parameters':{}}),StageContext(ctx,5,6));outputs['grasp.plan']=g.model_dump();arts.extend(g.artifacts)
            result=AlgorithmResult(outputs={'stages':outputs,'workflow_state':'EXECUTION_REVIEW','next_action':'进入机器人控制台，人工审核、干运行并逐步执行；不会自动越过确认点'},artifacts=arts)
        else:result=provider_for(req).run(req,ctx)
        with Session.begin() as db:
            job=db.get(Job,job_id)
            if job.cancel_requested:job.status='canceled';job.result=None
            else:job.status='succeeded';job.progress=100;job.result=result.model_dump()
            job.finished_at=now();event(db,'job.'+job.status,job.id,{'progress':job.progress,'message':'任务完成' if job.status=='succeeded' else '已取消'})
    except Canceled:
        with Session.begin() as db:
            job=db.get(Job,job_id);job.status='canceled';job.finished_at=now();event(db,'job.canceled',job.id,{'message':'Worker 已确认取消'})
    except Exception as exc:
        with Session.begin() as db:
            job=db.get(Job,job_id);job.status='failed';job.error={'code':getattr(exc,'code','PROVIDER_ERROR'),'message':str(exc)[:1000],'retryable':not req.job_type.startswith('robot.'),'trace_id':job.id};job.finished_at=now();event(db,'job.failed',job.id,job.error)

def recover():
    # Local executor cannot resume interrupted in-process computation. Never call it succeeded.
    with Session.begin() as db:
        for job in db.scalars(select(Job).where(Job.status=='running')):
            if os.getenv('TASK_MODE','local')=='celery':continue
            job.status='failed';job.error={'code':'WORKER_INTERRUPTED','message':'Worker 重启，原任务中断；请显式派生重试','retryable':not job.job_type.startswith('robot.')};job.finished_at=now();event(db,'job.failed',job.id,job.error)
        queued=[j.id for j in db.scalars(select(Job).where(Job.status=='queued'))]
    for jid in queued:dispatch(jid)
