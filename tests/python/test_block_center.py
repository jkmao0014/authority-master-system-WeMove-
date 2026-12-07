"""Block catalog lifecycle and geometry identity contracts."""
from copy import deepcopy
import pytest
from fastapi.testclient import TestClient
from wemove.main import app

@pytest.fixture
def c():
    with TestClient(app) as client:
        yield client

def project(c):
    return c.post('/api/v1/projects',json={'name':'模块化测试'}).json()['data']['id']

def data(c):
    code=c.post('/api/v1/source-codes/decode',json={'value':'y1F'}).json()['data']
    return {'definition':{'kind':'code','geometry_code':code['canonical_code'],'rule_sha256':code['source_sha256']},'category':'custom','description':'轨道定义'}

def create(c,pid=None):
    r=c.post('/api/v1/block-center',json={'project_id':pid or project(c),'name':'参数化积木','data':data(c)})
    assert r.status_code==201,r.text
    return r.json()['data']

def test_default_catalog_is_complete_and_project_scoped(c):
    a,b=project(c),project(c)
    def rows(pid):return c.get('/api/v1/block-center',params={'project_id':pid,'page_size':500}).json()['data']
    first,second=rows(a),rows(b)
    assert len(first)==len(second)==103
    assert not {r['id'] for r in first}&{r['id'] for r in second}
    assert len(rows(a))==103

def test_create_does_not_create_a_scheme(c):
    pid=project(c);r=create(c,pid)
    assert r['status']=='active' and r['version']==1
    assert c.get('/api/v1/track-schemes',params={'project_id':pid}).json()['data']==[]

def test_geometry_metadata_and_immutable_history(c):
    old=create(c);rid=old['id'];d=deepcopy(old['data']);d['description']='另一组材料说明'
    r=c.patch('/api/v1/block-center/'+rid,json={'name':'积木说明','data':d,'expected_version':1})
    assert r.status_code==200,r.text
    assert r.json()['data']['data']['definition']==old['data']['definition']
    versions=c.get('/api/v1/block-center/'+rid+'/versions').json()['data']
    assert [v['data']['version'] for v in versions]==[1,2]
    assert versions[0]['data']['data']==old['data']
    assert c.patch('/api/v1/block-center/'+rid,json={'name':'冲突标题','data':d,'expected_version':1}).status_code==409

def test_archive_restore_and_conflict(c):
    r=create(c);rid=r['id'];pid=r['project_id']
    archived=c.delete('/api/v1/block-center/'+rid,params={'expected_version':1})
    assert archived.status_code==200 and archived.json()['data']['status']=='archived'
    assert c.delete('/api/v1/block-center/'+rid,params={'expected_version':1}).status_code==409
    assert all(x['id']!=rid for x in c.get('/api/v1/block-center',params={'project_id':pid,'page_size':500}).json()['data'])
    assert c.post('/api/v1/block-center/'+rid+'/restore',json={'expected_version':1}).status_code==409
    restored=c.post('/api/v1/block-center/'+rid+'/restore',json={'expected_version':2}).json()['data']
    assert restored['status']=='active' and restored['version']==3 and restored['data']==r['data']

def test_archived_builtin_is_not_seeded_again(c):
    pid=project(c);rows=c.get('/api/v1/block-center',params={'project_id':pid,'page_size':500}).json()['data']
    entry=rows[0]
    assert c.delete('/api/v1/block-center/'+entry['id'],params={'expected_version':1}).status_code==200
    assert len(c.get('/api/v1/block-center',params={'project_id':pid,'page_size':500}).json()['data'])==102
    assert len(c.get('/api/v1/block-center',params={'project_id':pid,'page_size':500,'include_archived':True}).json()['data'])==103

@pytest.mark.parametrize('field',['geometry_code','rule_sha256'])
def test_invalid_definition_is_atomic(c,field):
    pid=project(c);d=data(c);d['definition'][field]='0'*32
    assert c.post('/api/v1/block-center',json={'project_id':pid,'name':'无效定义','data':d}).status_code==422
    assert len(c.get('/api/v1/block-center',params={'project_id':pid,'page_size':500}).json()['data'])==103

def test_point_statistics_keep_127_indices(c):
    s=c.get('/api/v1/source-rules/point-statistics').json()['data']
    assert s['indices']==127 and s['index_min']==0 and s['index_max']==126
    assert s['shared_edge_groups']==36 and len(s['shared_edges'])==12 and s['same_face_duplicate_groups']==0
    assert s['special_indices']==[126]

def test_examples_include_multilevel_and_free_flight(c):
    e=c.get('/api/v1/track-examples').json()['data']
    assert len(e)==8
    assert {r['id'] for r in e}>={'cascade','cascade-cross','tower-five','two-level','gap'}

def test_unknown_project_and_blank_title(c):
    assert c.get('/api/v1/block-center',params={'project_id':'unknown'}).status_code==422
    assert c.post('/api/v1/block-center',json={'project_id':project(c),'name':' ','data':data(c)}).status_code==422
