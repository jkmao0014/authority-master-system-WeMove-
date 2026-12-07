"""Persistent, deterministic Mock robot gateway. Never imports a hardware driver."""
from __future__ import annotations
import json,os,sqlite3,threading,time,hashlib,secrets
from pathlib import Path
from fastapi import FastAPI,Request,HTTPException,Depends
from pydantic import BaseModel,ConfigDict,Field
from wemove.contracts import PoseSE3
from wemove_codes import canonical
app=FastAPI(title='WEMOVE Mock Robot Gateway',version='1.0.0')
root=Path(os.getenv('GATEWAY_DATA_DIR',str(Path(__file__).resolve().parents[2]/'.local-data/gateway')));root.mkdir(parents=True,exist_ok=True);lock=threading.RLock()
def connect():
    c=sqlite3.connect(root/'commands.db');c.execute('CREATE TABLE IF NOT EXISTS commands (id TEXT PRIMARY KEY, digest TEXT NOT NULL, data TEXT NOT NULL)');return c
async def service(request:Request):
    token=os.getenv('SERVICE_TOKEN','')
    if token and not secrets.compare_digest(request.headers.get('x-service-token',''),token):raise HTTPException(401,'Invalid service credential')
class Step(BaseModel):
    model_config=ConfigDict(extra='forbid')
    command_id:str=Field(min_length=1,max_length=160)
    execution_id:str
    step_index:int=Field(ge=0)
    mode:str='mock'
    target_pose:PoseSE3
    input_digest:str
    fail:bool=False
@app.get('/health')
@app.get('/state')
def health():return {'status':'ok','mode':'mock','robot':'simulated','camera':'synthetic','gripper':'simulated','real_execution_enabled':False,'hardware_estop':'not_connected','local_enable':'not_applicable_mock','timestamp':time.time()}
@app.post('/execute-step',dependencies=[Depends(service)])
def execute(step:Step):
    if step.mode!='mock':raise HTTPException(403,'REAL execution not implemented or enabled')
    if step.target_pose.frame_id!='world':raise HTTPException(422,'Frame must be world')
    p=step.target_pose.position_m
    if not (-.7<=p[0]<=.7 and -.7<=p[1]<=.7 and 0<=p[2]<=.6):raise HTTPException(422,'Outside workspace')
    digest=hashlib.sha256(canonical(step.model_dump()).encode()).hexdigest()
    with lock,connect() as c:
        row=c.execute('SELECT digest,data FROM commands WHERE id=?',(step.command_id,)).fetchone()
        if row:
            if row[0]!=digest:raise HTTPException(409,'Same command ID with different content')
            return {**json.loads(row[1]),'idempotent_replay':True}
        result={'command_id':step.command_id,'status':'FAILED' if step.fail else 'SUCCEEDED','execution_mode':'mock','motion_sent_to_hardware':False,'phases':['DISPATCHED','PICKING','PLACING','VERIFYING'],'verification':{'status':'failed' if step.fail else 'passed','scope':'mock_only','measured_hardware':False},'final_pose':step.target_pose.model_dump(),'failure_code':'MOCK_PICK_FAILURE' if step.fail else None}
        c.execute('INSERT INTO commands VALUES(?,?,?)',(step.command_id,digest,json.dumps(result)));return result
@app.get('/commands/{command_id}',dependencies=[Depends(service)])
def get_command(command_id:str):
    with connect() as c:row=c.execute('SELECT data FROM commands WHERE id=?',(command_id,)).fetchone()
    if not row:raise HTTPException(404,'Command not accepted')
    return json.loads(row[0])
@app.post('/validate-plan',dependencies=[Depends(service)])
@app.post('/dry-run',dependencies=[Depends(service)])
def dry_run(body:dict):
    if body.get('mode','mock')!='mock':raise HTTPException(403,'Only Mock is supported')
    return {'status':'passed','execution_scope':'mock_only','motion_sent':False,'hardware_collision':'not_run','hardware_interlocks':'not_run'}
@app.post('/pause',dependencies=[Depends(service)])
@app.post('/cancel',dependencies=[Depends(service)])
def pause():return {'status':'acknowledged','mode':'mock','hardware_stop_guaranteed':False}
@app.post('/capture',dependencies=[Depends(service)])
def capture():return {'source':'synthetic','mode':'mock','frame_id':'world','calibration_id':'demo-calibration@1'}
@app.get('/events',dependencies=[Depends(service)])
def events():
    with connect() as c:return {'events':[json.loads(r[0]) for r in c.execute('SELECT data FROM commands ORDER BY rowid DESC LIMIT 100')]}
