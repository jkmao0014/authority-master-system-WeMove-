"""Kit recipes, project scope and frozen scheme inventory."""
from copy import deepcopy
import pytest
from fastapi.testclient import TestClient
from wemove.main import app
from wemove.track_service import shared
from wemove.track_provider import PROVIDER
from wemove.contracts import JobInput
from wemove_codes import CodeError

@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c

def project(c):
    return c.post('/api/v1/projects',json={'name':'套装库存'}).json()['data']['id']

def create(c,pid):
    k=shared('kit-defaults')[0]
    r=c.post('/api/v1/block-kits',json={'project_id':pid,'name':'16块实验套装','data':k['data']})
    assert r.status_code==201,r.text
    return r.json()['data']

def bound(c,record):
    frozen=c.post('/api/v1/block-kits/'+record['id']+'/snapshot').json()['data']
    s=shared('example',id='flat-three');s['kit']=frozen
    return s

def save(c,pid,s):
    return c.post('/api/v1/track-schemes',json={'project_id':pid,'name':s['name'],'data':s})

def test_default_types_are_project_scoped_and_seed_only_once(client):
    p,q=project(client),project(client)
    a=client.get('/api/v1/block-kits',params={'project_id':p}).json()['data']
    b=client.get('/api/v1/block-kits',params={'project_id':q}).json()['data']
    assert len(a)==len(b)==14
    assert len([x for x in a if len(x['data']['items'])==0])==13
    assert not set(x['id'] for x in a)&set(x['id'] for x in b)
    again=client.get('/api/v1/block-kits',params={'project_id':p}).json()['data']
    assert [r['id'] for r in a]==[r['id'] for r in again]

def test_recipe_edit_uses_optimistic_versions_and_preserves_history(client):
    p=project(client);k=create(client,p);rid=k['id'];s=bound(client,k)
    data=deepcopy(k['data']);data['items'][0]['quantity']=5;data['items'][1]['quantity']=5
    payload={'expected_version':1,'name':'16块分组','data':data}
    assert client.patch('/api/v1/block-kits/'+rid,json=payload).json()['data']['version']==2
    assert client.patch('/api/v1/block-kits/'+rid,json=payload).status_code==409
    history=client.get('/api/v1/block-kits/'+rid+'/versions').json()['data']
    assert len(history)==2
    assert history[0]['data']['data']['items'][1]['quantity']==6
    assert save(client,p,s).status_code==201
    assert client.post('/api/v1/block-kits/'+rid+'/snapshot').json()['data']['version']==2

def test_archive_restore_and_frozen_plans(client):
    p=project(client);k=create(client,p);rid=k['id'];s=bound(client,k)
    assert client.delete('/api/v1/block-kits/'+rid,params={'expected_version':1}).status_code==200
    assert client.post('/api/v1/block-kits/'+rid+'/snapshot').status_code==422
    assert save(client,p,s).status_code==201
    assert client.post('/api/v1/block-kits/'+rid+'/restore',json={'expected_version':2}).json()['data']['version']==3
    assert client.post('/api/v1/block-kits/'+rid+'/snapshot').status_code==200

def test_incomplete_recipes_are_editable_but_not_loadable(client):
    p=project(client);k=shared('kit-defaults')[1]
    r=client.post('/api/v1/block-kits',json={'project_id':p,'name':k['name'],'data':k['data']})
    assert r.status_code==201
    assert client.post('/api/v1/block-kits/'+r.json()['data']['id']+'/snapshot').status_code==422

@pytest.mark.parametrize('change',['excess','duplicate','fraction','unknown'])
def test_bad_recipes_do_not_create_records(client,change):
    p=project(client);k=shared('kit-defaults')[0]
    if change=='excess':k['data']['items'][0]['quantity']+=1
    if change=='duplicate':k['data']['items'][1]=deepcopy(k['data']['items'][0])
    if change=='fraction':k['data']['items'][0]['quantity']=1.5
    if change=='unknown':k['data']['items'][0]['definition']['model_id']='unknown'
    r=client.post('/api/v1/block-kits',json={'project_id':p,'name':'类型','data':k['data']})
    assert r.status_code==422,r.text

def test_foreign_project_cannot_use_registered_kit_snapshot(client):
    p,q=project(client),project(client);k=create(client,p);s=bound(client,k)
    assert save(client,q,s).status_code==422
    assert save(client,p,s).status_code==201

def test_forged_snapshot_cannot_bypass_registry(client):
    p=project(client);k=create(client,p);s=bound(client,k)
    k['data']['items'][0]['quantity']=1;k['data']['items'][1]['quantity']=9
    s['kit']=shared('freeze-kit',record=k)
    r=save(client,p,s);assert r.status_code==422
    assert r.json()['error']['code']=='KIT_VERSION_MISMATCH'

def test_overdrawn_scheme_import_is_atomic(client):
    p=project(client);k=create(client,p);s=bound(client,k)
    record=save(client,p,s).json()['data']
    over=deepcopy(s)
    for n in range(4):
        i=deepcopy(s['instances'][0]);i['id']='over'+str(n);i['position_m'][1]=(n+1)*.048
        over['instances'].append(i);over['build_order'].append(i['id'])
    assert save(client,p,over).status_code==422
    payload={'expected_version':1,'name':s['name'],'data':over}
    assert client.patch('/api/v1/track-schemes/'+record['id'],json=payload).status_code==422
    assert client.get('/api/v1/track-schemes/'+record['id']).json()['data']['data']==s
    assert client.post('/api/v1/marble-simulation-jobs',json={'project_id':p,'scheme':over}).status_code==422

def test_unregistered_kit_is_rejected_by_direct_job_provider(client):
    p=project(client);s=shared('example',id='flat-three');s['kit']=shared('freeze-kit',record=shared('kit-defaults')[0])
    req=JobInput(project_id=p,job_type='marble.simulate',algorithm_version_id='rapier@0.14.0',inputs={'scheme':s})
    with pytest.raises(CodeError,match='登记'):
        PROVIDER.validate(req)

def test_hidden_and_rotated_instances_remain_in_stock(client):
    p=project(client);k=create(client,p);s=bound(client,k)
    s['instances'][0]['hidden']=True;s['instances'][0]['locked']=True
    s['instances'][1]['quaternion_xyzw']=[0,0,1,0]
    assert save(client,p,s).status_code==201
    inv=shared('inventory',scheme=s);assert inv['used']==3
    assert next(r for r in inv['rows'] if r['definition'].get('model_id')=='edited/2')['remaining']==3

@pytest.mark.parametrize('mode',['omit','overdraw','forge'])
def test_ai_output_inherits_request_inventory(client,monkeypatch,mode):
    import json
    import wemove.track_provider as module
    p=project(client);k=create(client,p);initial=bound(client,k)
    output=deepcopy(initial);output.pop('kit')
    if mode!='omit':
        for n in range(4):
            i=deepcopy(initial['instances'][0]);i['id']='ai-'+str(n);i['position_m'][1]=(n+1)*.048
            output['instances'].append(i);output['build_order'].append(i['id'])
    if mode=='forge':
        forged=deepcopy(k);forged['data']['items'][0]['quantity']=1;forged['data']['items'][1]['quantity']=9
        output['kit']=shared('freeze-kit',record=forged)
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def raise_for_status(self):pass
        def iter_bytes(self):yield json.dumps({'scheme':output}).encode()
    class Client:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def stream(self,*args,**kw):return Response()
    class Context:
        def progress(self,*args):pass
        def json_artifact(self,*args):return {}
        def resource(self,kind,name,data,status):return {'id':'test-result'}
    monkeypatch.setenv('ASSEMBLY_AI_URL','https://algorithm.test/assembly')
    monkeypatch.setenv('ASSEMBLY_AI_ALLOWED_HOSTS','algorithm.test')
    monkeypatch.setattr(module.httpx,'Client',Client)
    req=JobInput(project_id=p,job_type='assembly.ai_plan',algorithm_version_id='assembly-ai@1',inputs={'initial_scheme':initial})
    if mode=='omit':
        result=PROVIDER.run(req,Context());assert result.outputs['scheme']['kit']==initial['kit']
    else:
        with pytest.raises(CodeError,match='INVENTORY_EXCEEDED|需要'):
            PROVIDER.run(req,Context())
