"""Integration tests against locally running API + geometry worker + Mock gateway.
Set WEMOVE_TEST_API to override origin; these never issue real hardware commands.
"""
import os,time,uuid,json,hashlib
import httpx,pytest
from wemove_codes import create,encode,RULE
from wemove.seed import structure_demo
API=os.getenv('WEMOVE_TEST_API','http://127.0.0.1:8000')
@pytest.fixture(scope='module')
def client():
    with httpx.Client(base_url=API,trust_env=False,timeout=30,headers=({'Authorization':'Bearer '+os.environ['WEMOVE_ADMIN_TOKEN']} if os.getenv('WEMOVE_ADMIN_TOKEN') else {})) as c:
        try:c.get('/api/v1/health').raise_for_status()
        except httpx.HTTPError:pytest.skip('Start local services before running integration tests')
        yield c
@pytest.fixture(scope='module')
def project(client):return client.post('/api/v1/projects',json={'name':'集成验收 '+str(uuid.uuid4())[:6]}).json()['data']['id']
def job(c,p,kind,inputs=None,params=None,key=None):
    body={'project_id':p,'job_type':kind,'inputs':inputs or {},'parameters':params or {},'seed':42}
    r=c.post('/api/v1/jobs',json=body,headers={'Idempotency-Key':key or str(uuid.uuid4())});assert r.status_code==202,r.text
    j=r.json()['data']
    for _ in range(200):
        j=c.get('/api/v1/jobs/'+j['id']).json()['data']
        if j['status'] in ['succeeded','failed','canceled']:return j
        time.sleep(.06)
    pytest.fail('task did not terminate')
def out(j):assert j['status']=='succeeded',j;return j['result']['outputs']

def test_health_and_decode(client):
    h=client.get('/api/v1/health').json()['data'];assert h['real_execution_enabled'] is False
    r=client.post('/api/v1/block-codes/decode',json={'scheme':'numeric_v1','value':encode(create())});assert r.status_code==200,r.text
    assert r.json()['data']['canonical_code']==encode(create())

def test_invalid_algorithm_not_mislabeled(client,project):
    r=client.post('/api/v1/jobs',json={'project_id':project,'job_type':'perception.detect','algorithm_version_id':'real-yolo@1'})
    assert r.status_code==422 and r.json()['error']['code']=='UNSUPPORTED_ALGORITHM'

def test_geometry_artifact_and_cache(client,project):
    code=encode(create());j=job(client,project,'geometry.generate',{'geometry_code':code},{'output_profile':'preview'});m=out(j)['manifest']
    art=m['display_model'];b=client.get(art['url']);assert b.status_code==200 and b.content[:4]==b'glTF';assert hashlib.sha256(b.content).hexdigest()==art['sha256'];assert m['ports']
    r=client.post('/api/v1/geometry/ensure',json={'project_id':project,'geometry_code':code,'output_profile':'preview'});assert r.status_code==200,r.text;assert r.json()['data']['cache_hit']

def test_texture_artifact_is_real_png(client,project):
    j=job(client,project,'texture.generate',{'geometry_code':encode(create())},{'resolution':128,'style':'walnut'});o=out(j);b=client.get(o['channels']['base_color']['url']).content;assert b.startswith(b'\x89PNG\r\n\x1a\n')

def test_idempotency_and_conflicting_payload(client,project):
    key=str(uuid.uuid4());body={'project_id':project,'job_type':'perception.detect','seed':42}
    r1=client.post('/api/v1/jobs',json=body,headers={'Idempotency-Key':key});r2=client.post('/api/v1/jobs',json=body,headers={'Idempotency-Key':key});assert r1.json()['data']['id']==r2.json()['data']['id'];body['seed']=43
    assert client.post('/api/v1/jobs',json=body,headers={'Idempotency-Key':key}).status_code==409

def test_failure_injection_and_retry(client,project):
    j=job(client,project,'texture.generate',params={'inject_failure':True});assert j['status']=='failed' and j['error']['code']=='MOCK_INJECTED_FAILURE'
    r=client.post('/api/v1/jobs/'+j['id']+'/retry',json={'clear_injected_failure':True});assert r.status_code==202 and r.json()['data']['id']!=j['id']

def test_cancel_acknowledged(client,project):
    r=client.post('/api/v1/jobs',json={'project_id':project,'job_type':'texture.generate','parameters':{'resolution':1024}});jid=r.json()['data']['id'];client.post('/api/v1/jobs/'+jid+'/cancel')
    for _ in range(100):
        j=client.get('/api/v1/jobs/'+jid).json()['data']
        if j['status']=='canceled':break
        time.sleep(.03)
    assert j['status']=='canceled'

def test_version_conflict_and_invalid_import_rollback(client,project):
    r=client.post('/api/v1/structures',json={'project_id':project,'name':'结构','data':structure_demo()});a=r.json()['data'];r=client.patch('/api/v1/structures/'+a['id'],json={'expected_version':1,'data':structure_demo()});assert r.status_code==200
    assert client.patch('/api/v1/structures/'+a['id'],json={'expected_version':1,'data':structure_demo()}).status_code==409
    bad=structure_demo();bad['definitions']['d0']['definition_hash']='bad';assert client.post('/api/v1/structure-imports',json={'project_id':project,'structure':bad}).status_code==422

@pytest.mark.parametrize('kind',['recognition_2d','pose_grasp','assembly'])
def test_benchmark_and_manifest(client,project,kind):
    j=job(client,project,'benchmark.run',params={'benchmark_type':kind});o=out(j);assert o['run_manifest']['execution_mode']=='mock';assert len(j['result']['artifacts'])==6
    for a in j['result']['artifacts']:assert client.get(a['url']).status_code==200

def test_end_to_end_plan_perception_grasp_and_3step_gateway(client,project):
    p=out(job(client,project,'assembly.plan',{'structure':structure_demo()}));det=out(job(client,project,'perception.detect'))
    pose=out(job(client,project,'pose.estimate',{'snapshot_id':det['snapshot_id'],'objects':det['objects']}));assert len(pose['estimates'])==3
    grasp=out(job(client,project,'grasp.plan',{'snapshot_id':det['snapshot_id'],'object':det['objects'][0]}));assert len(grasp['candidates'])==4
    req={'project_id':project,'plan_id':p['plan_id'],'snapshot_id':det['snapshot_id'],'mode':'real','selected_grasp_id':'grasp_1'}
    r=client.post('/api/v1/robot-executions',json=req);assert r.status_code==422 and r.json()['error']['code']=='REAL_EXECUTION_DISABLED'
    req['mode']='mock';r=client.post('/api/v1/robot-executions',json=req);assert r.status_code==201,r.text;rid=r.json()['data']['id'];path='/api/v1/robot-executions/'+rid
    try:
        assert client.post(path+'/execute-next',json={},headers={'Idempotency-Key':str(uuid.uuid4())}).status_code==422
        # Direct generic patch cannot bypass the execution state machine.
        assert client.patch(path,json={'expected_version':1,'data':{'state':'COMPLETED'}}).status_code==405
        assert client.post(path+'/validate').status_code==200
        assert client.post(path+'/approve',json={'acknowledged':False}).status_code==422
        assert client.patch('/api/v1/build-plans/'+p['plan_id'],json={'expected_version':1,'data':p['plan']}).status_code==409
        for i in range(3):
            assert client.post(path+'/approve',json={'acknowledged':True}).status_code==200
            assert client.post(path+'/dry-run').status_code==200
            key=str(uuid.uuid4());r=client.post(path+'/execute-next',headers={'Idempotency-Key':key});assert r.status_code==200,r.text;d=r.json()['data']['data'];assert d['current_step']==i+1;assert not d['approval']
            replay=client.post(path+'/execute-next',headers={'Idempotency-Key':key});assert replay.json()['data']['idempotent_replay'];assert replay.json()['data']['data']['current_step']==i+1
        assert d['state']=='COMPLETED'
    finally:client.post(path+'/cancel')

def test_bad_image_upload_and_valid_json_artifact(client,project):
    r=client.post('/api/v1/artifacts/uploads',params={'project_id':project},files={'file':('bad.png',b'not-an-image','image/png')});assert r.status_code==422
    r=client.post('/api/v1/artifacts/uploads',params={'project_id':project},files={'file':('metadata.json',b'{"unit":"m"}','application/json')});assert r.status_code==201,r.text
    art=r.json()['data'];assert client.get(art['url']).content==b'{"unit":"m"}'
