import json,time,copy
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from wemove.main import app
from wemove.track_service import shared
from wemove.track_provider import PROVIDER
from wemove.contracts import JobInput
from wemove_codes import CodeError

ROOT=Path(__file__).resolve().parents[2]
SCHEME=json.loads((ROOT/'sample_data/schemes/flat-three.json').read_text())
@pytest.fixture()
def c():
    with TestClient(app) as client:yield client

def project(c):return c.post('/api/v1/projects',json={'name':'轨道测试'}).json()['data']['id']
def wait(c,jid):
    for _ in range(120):
        j=c.get('/api/v1/jobs/'+jid).json()['data']
        if j['status'] in ['failed','succeeded','canceled']:return j
        time.sleep(.05)
    pytest.fail('Job timed out')

def test_catalog_and_source_api(c):
    rows=c.get('/api/v1/block-catalog').json()['data'];assert len(rows)==103
    source=c.get('/api/v1/source-rules').json()['data'];assert source['footprint_mm']==[48,48]
    r=c.post('/api/v1/source-codes/decode',json={'value':'y1F'}).json()['data'];assert r['spec']['pairs']==[[93,114]]
    assert c.post('/api/v1/source-codes/encode',json=r['spec']).json()['data']['canonical_code']==r['canonical_code']
    assert c.post('/api/v1/source-codes/six-bit',json={'value':'001010'}).json()['data']['char']=='K'

def test_scheme_crud_scope_and_optimistic_lock(c):
    pid=project(c);other=project(c)
    r=c.post('/api/v1/track-schemes',json={'project_id':pid,'name':SCHEME['name'],'data':SCHEME});assert r.status_code==201,r.text
    rec=r.json()['data'];rid=rec['id']
    data=copy.deepcopy(SCHEME);data['name']='新的方案标题'
    p={'expected_version':1,'name':data['name'],'data':data}
    assert c.patch('/api/v1/track-schemes/'+rid,json=p).json()['data']['version']==2
    assert c.patch('/api/v1/track-schemes/'+rid,json=p).status_code==409
    assert c.get('/api/v1/track-schemes/'+rid).json()['data']['data']==data
    assert len(c.get('/api/v1/track-schemes',params={'project_id':pid}).json()['data'])==1
    assert c.get('/api/v1/track-schemes',params={'project_id':other}).json()['data']==[]

@pytest.mark.parametrize('bad',['hash','quat','endpoint','mesh'])
def test_import_rejects_invalid_scheme(c,bad):
    s=copy.deepcopy(SCHEME)
    if bad=='hash':s['definitions']['edited/2']['model_sha256']='0'*64
    elif bad=='quat':s['instances'][0]['quaternion_xyzw']=[0,0,0,0]
    elif bad=='endpoint':s['start']['instance_id']='unknown'
    else:s['vertices']=[1,2,3]
    assert c.post('/api/v1/track-schemes/validate',json={'scheme':s}).status_code==422

def test_server_simulation_and_version_binding(c):
    pid=project(c);req={'project_id':pid,'scheme':SCHEME}
    created=c.post('/api/v1/marble-simulation-jobs',json=req,headers={'Idempotency-Key':'marble-test-'+pid});assert created.status_code==202,created.text
    jid=created.json()['data']['id'];job=wait(c,jid);assert job['status']=='succeeded',job
    sim=job['result']['outputs']['simulation'];assert sim['reached'];assert len(sim['trajectory'])>30
    assert c.post('/api/v1/marble-simulation-jobs',json=req,headers={'Idempotency-Key':'marble-test-'+pid}).json()['data']['id']==jid
    assert c.post('/api/v1/track-build-plans',json={**req,'simulation_job_id':jid}).status_code==201
    changed=copy.deepcopy(SCHEME);changed['ball']['friction']=.4
    assert c.post('/api/v1/track-build-plans',json={'project_id':pid,'scheme':changed,'simulation_job_id':jid}).status_code==422
    other=project(c)
    assert c.post('/api/v1/track-build-plans',json={'project_id':other,'scheme':SCHEME,'simulation_job_id':jid}).status_code==422
    rec=c.post('/api/v1/track-schemes',json={'project_id':pid,'name':SCHEME['name'],'data':SCHEME}).json()['data']
    assert c.post('/api/v1/track-schemes/'+rec['id']+'/versions',json={'simulation_job_id':jid}).status_code==201

def test_browser_report_cannot_authorize_plan(c):
    pid=project(c)
    report=c.post('/api/v1/track-simulation-records',json={'project_id':pid,'scheme':SCHEME,'result':{'reached':True,'server_verified':True}}).json()['data']
    assert report['data']['result']['server_verified'] is False
    assert c.post('/api/v1/track-build-plans',json={'project_id':pid,'scheme':SCHEME,'simulation':{'reached':True}}).status_code==422

def test_ai_unconfigured_is_explicit(c,monkeypatch):
    monkeypatch.delenv('ASSEMBLY_AI_URL',raising=False)
    r=c.post('/api/v1/assembly-ai-jobs',json={'project_id':project(c),'initial_scheme':SCHEME,'prompt':'目标轨道'})
    assert r.status_code==503,r.text

def test_ai_endpoint_allowlist(monkeypatch):
    monkeypatch.setenv('ASSEMBLY_AI_URL','http://127.0.0.1/ai');monkeypatch.setenv('ASSEMBLY_AI_ALLOWED_HOSTS','example.invalid')
    with pytest.raises(CodeError,match='白名单'):
        PROVIDER.validate(JobInput(job_type='assembly.ai_plan',algorithm_version_id='assembly-ai@1',project_id='x',inputs={'initial_scheme':SCHEME}))

def test_shared_python_node_contract():
    result=shared('decode',value='y1F');assert shared('encode',spec=result['spec'])['canonical_code']==result['canonical_code']
    assert shared('check',scheme=SCHEME)['connected']
