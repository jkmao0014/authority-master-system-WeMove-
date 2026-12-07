"""Server simulation and plan publishing use independent physical and graph results."""
import time
from copy import deepcopy
from fastapi.testclient import TestClient
from wemove.main import app
from wemove.track_service import shared

def test_cascade_server_simulation_can_authorize_plan_after_arrival():
    with TestClient(app) as c:
        pid=c.post('/api/v1/projects',json={'name':'多层验证'}).json()['data']['id']
        scheme=shared('example',id='cascade')
        assert not shared('check',scheme=scheme)['connected']
        response=c.post('/api/v1/marble-simulation-jobs',json={'project_id':pid,'scheme':scheme})
        assert response.status_code==202,response.text
        jid=response.json()['data']['id']
        for _ in range(300):
            job=c.get('/api/v1/jobs/'+jid).json()['data']
            if job['status'] in ('succeeded','failed'):break
            time.sleep(.05)
        assert job['status']=='succeeded',job
        assert job['result']['outputs']['simulation']['reached']
        assert c.post('/api/v1/track-build-plans',json={'project_id':pid,'scheme':scheme,'simulation_job_id':jid}).status_code==201
        changed=deepcopy(scheme);changed['instances'][0]['position_m'][0]+=.001
        assert c.post('/api/v1/track-build-plans',json={'project_id':pid,'scheme':changed,'simulation_job_id':jid}).status_code==422

def test_source_without_release_is_rejected():
    with TestClient(app) as c:
        pid=c.post('/api/v1/projects',json={'name':'释放条件'}).json()['data']['id']
        scheme=shared('example',id='gap');scheme['start']=None
        assert c.post('/api/v1/marble-simulation-jobs',json={'project_id':pid,'scheme':scheme}).status_code==422
