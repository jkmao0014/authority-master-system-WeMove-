"""Simulation-only session state, bindings and persistent command idempotency.
No real driver is implemented or enabled; hardware safety cannot be inferred here.
"""
from __future__ import annotations
import os,time,threading,json
import httpx
from sqlalchemy import select
from .db import Session,Resource,Command,Reservation,event,dump,uid,now
from .contracts import ExecutionInput,PoseSE3
from wemove_codes import CodeError,sha256,canonical,RULE
LOCK=threading.RLock()

def get_resource(db,rid,kind=None):
    r=db.get(Resource,rid)
    if not r or kind and r.kind!=kind:raise CodeError('NOT_FOUND','资源不存在')
    return r

def binding(d):return sha256(canonical({k:d[k] for k in ['plan_id','plan_version','plan_hash','snapshot_id','calibration_id','selected_grasp_id','current_step']}))
def new_execution(req:ExecutionInput):
    if req.mode=='real':raise CodeError('REAL_EXECUTION_DISABLED','真实机器人执行未实现且不可开启。浏览器不能绕过独立网关与本地联锁')
    with LOCK,Session.begin() as db:
        p=get_resource(db,req.plan_id,'build-plans');snap=get_resource(db,req.snapshot_id,'perception-snapshots')
        if p.project_id!=req.project_id or snap.project_id!=req.project_id:raise CodeError('PROJECT_MISMATCH','计划与快照必须属于同一项目')
        if not p.data.get('steps'):raise CodeError('EMPTY_PLAN','计划无可执行步骤')
        active=db.scalar(select(Reservation).where(Reservation.key=='cell:mock-cell'))
        if active:raise CodeError('CELL_BUSY','工作站已有执行会话，请先安全取消或完成原会话')
        d={**req.model_dump(),'plan_version':p.version,'plan_hash':sha256(canonical(p.data)),'current_step':0,'steps':[{'step_id':s['step_id'],'status':'PENDING'} for s in p.data['steps']],'approval':None,'dry_run_passed':False,'snapshot_created_at':time.time(),'logs':[],'execution_mode':'mock','state':'EXECUTION_REVIEW'}
        r=Resource(kind='robot-executions',project_id=req.project_id,name='Mock 逐步搭建会话',status='EXECUTION_REVIEW',data=d);db.add(r);db.flush();db.add(Reservation(key='cell:mock-cell',execution_id=r.id));event(db,'execution.created',r.id,{'mode':'mock'},'robot-executions');return dump(r)
def session_action(rid,action,key=None,ack=False):
    with LOCK,Session.begin() as db:
        r=get_resource(db,rid,'robot-executions');d=json.loads(json.dumps(r.data));p=get_resource(db,d['plan_id'],'build-plans')
        if action in ['cancel','pause']:
            d['state']='CANCELED' if action=='cancel' else 'PAUSED';d['approval']=None
            if action=='cancel':
                lease=db.get(Reservation,'cell:mock-cell')
                if lease and lease.execution_id==rid:db.delete(lease)
        elif action=='validate':
            if sha256(canonical(p.data))!=d['plan_hash'] or p.version!=d['plan_version']:raise CodeError('INPUT_VERSION_MISMATCH','计划版本已变化，必须创建新会话')
            for step in p.data['steps']:
                pose=PoseSE3(**step['target_pose'])
                if any(abs(x)>.7 for x in pose.position_m[:2]) or not 0<=pose.position_m[2]<=.6:raise CodeError('OUTSIDE_WORKSPACE','目标超出 Mock 工作空间')
            d['validated']=True;d['checks']={'schema':'passed','workspace':'passed','calibration':'demo_only','hardware_collision':'not_run','hardware_interlocks':'not_run'}
        elif action=='approve':
            if not ack:raise CodeError('CONFIRMATION_REQUIRED','需要人工确认 Mock 审核范围')
            if not d.get('validated'):raise CodeError('PLAN_NOT_VALIDATED','请先校验计划')
            if d['state'] in ['CANCELED','COMPLETED','FAILED','STATE_UNKNOWN']:raise CodeError('INVALID_EXECUTION_STATE','会话不能继续审核')
            d['approval']={'digest':binding(d),'expires_at':time.time()+300,'operator':'demo-operator','execution_scope':'mock_only'};d['state']='EXECUTION_REVIEW'
        elif action=='dry-run':
            if not d.get('approval') or d['approval']['digest']!=binding(d):raise CodeError('APPROVAL_REQUIRED','请先审核当前输入')
            d['dry_run_passed']=True;d['state']='DRY_RUN_PASSED';d['motion_sent']=False
        elif action=='execute-next':
            if not key:raise CodeError('IDEMPOTENCY_KEY_REQUIRED','执行命令必须带 Idempotency-Key')
            old=db.get(Command,key)
            if old:
                if old.execution_id!=rid:raise CodeError('COMMAND_CONFLICT','命令 ID 已被其他会话使用')
                return {'id':rid,**dump(r),'command':old.result,'idempotent_replay':True}
            if d['state']!='DRY_RUN_PASSED' or not d.get('dry_run_passed'):raise CodeError('DRY_RUN_REQUIRED','请先完成当前步骤的审核与干运行')
            if p.version!=d['plan_version'] or sha256(canonical(p.data))!=d['plan_hash']:raise CodeError('INPUT_VERSION_MISMATCH','计划已变化，原审核失效')
            approval=d.get('approval')
            if not approval or approval['expires_at']<time.time():raise CodeError('APPROVAL_EXPIRED','审核过期')
            if approval['digest']!=binding(d):raise CodeError('INPUT_VERSION_MISMATCH','输入已改变，必须重新审核')
            if time.time()-d['snapshot_created_at']>300:raise CodeError('STALE_SNAPSHOT','感知快照过期，请重新感知并创建新会话')
            i=d['current_step'];step=p.data['steps'][i];pose=PoseSE3(**step['target_pose'])
            command={'command_id':key,'execution_id':rid,'step_index':i,'mode':'mock','target_pose':pose.model_dump(),'input_digest':binding(d),'fail':d.get('fail_step')==i}
            digest=sha256(canonical(command));cmd=Command(command_id=key,execution_id=rid,digest=digest,result={'status':'DISPATCHED'});db.add(cmd);db.flush()
            try:
                with httpx.Client(timeout=10,trust_env=False) as c:
                    reply=c.post(os.getenv('GATEWAY_URL','http://127.0.0.1:8012')+'/execute-step',json=command,headers={'X-Service-Token':os.getenv('SERVICE_TOKEN','')});reply.raise_for_status();result=reply.json()
            except Exception:
                result={'status':'STATE_UNKNOWN','message':'网关响应不明；禁止自动重发或继续下一步，请按 command_id 查询网关并复检'}
            cmd.result=result;d['steps'][i]={**d['steps'][i],'status':result['status'],'command_id':key,'feedback':result};d['approval']=None;d['dry_run_passed']=False
            if result['status']=='SUCCEEDED':
                d['current_step']+=1
                # New deterministic Mock observation, not a real camera capture.
                previous=get_resource(db,d['snapshot_id'],'perception-snapshots')
                ns=Resource(kind='perception-snapshots',project_id=r.project_id,name='Mock 放置后复检',status='published',data={**previous.data,'parent_snapshot_id':previous.id,'post_step':i,'verification':'mock_only','placed_pose':pose.model_dump()});db.add(ns);db.flush();d['snapshot_id']=ns.id;d['snapshot_created_at']=time.time();d['state']='COMPLETED' if d['current_step']==len(d['steps']) else 'EXECUTION_REVIEW'
                if d['state']=='COMPLETED':
                    lease=db.get(Reservation,'cell:mock-cell')
                    if lease:db.delete(lease)
            else:d['state']=result['status']
        else:raise CodeError('INVALID_ACTION','不支持的执行操作')
        d['logs'].append({'time':now(),'action':action,'state':d['state'],'step':d['current_step'],'execution_mode':'mock'});r.data=d;r.status=d['state'];r.version+=1;r.updated_at=now();event(db,'execution.'+action,rid,{'state':d['state'],'step':d['current_step']},'robot-executions');return dump(r)
