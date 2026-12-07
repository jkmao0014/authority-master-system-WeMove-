"""Goal events, terminal-channel travel and simulation artifact contracts."""
import json
import time
from fastapi.testclient import TestClient
from wemove.main import app
from wemove.track_service import shared


def test_terminal_channel_has_post_goal_trajectory_and_downloadable_artifact():
    with TestClient(app) as client:
        pid = client.post('/api/v1/projects', json={'name': '十字终点轨迹'}).json()['data']['id']
        scheme = shared('example', id='cascade-cross')
        scheme['finish'] = {'instance_id': 'destination', 'port_id': 'x-:2'}
        request = {'project_id': pid, 'scheme': scheme}
        created = client.post('/api/v1/marble-simulation-jobs', json=request)
        assert created.status_code == 202, created.text
        jid = created.json()['data']['id']
        for _ in range(300):
            job = client.get('/api/v1/jobs/' + jid).json()['data']
            if job['status'] in ['succeeded', 'failed', 'canceled']:
                break
            time.sleep(.05)
        assert job['status'] == 'succeeded', job
        result = job['result']['outputs']['simulation']
        assert result['reached'] is True
        assert result['engine_revision'] == 'bullet-mesh-v1'
        assert 0.1 < result['elapsed_s'] - result['goal_reached_at_s'] <= .66
        assert result['first_ground_contact']['t'] > result['goal_reached_at_s']
        assert any(f['p'][0] > .14 and f['p'][0] < .17 and f['p'][2] < .03 for f in result['trajectory'])
        assert result['geometry_check']['connected'] == result['geometric_connected']
        artifact = job['result']['artifacts'][0]
        response = client.get('/api/v1/artifacts/' + artifact['artifact_id'] + '/download')
        assert response.status_code == 200
        assert json.loads(response.content)['trajectory'] == result['trajectory']
        assert result['execution_mode'] == 'simulation'


def test_cross_scheme_is_round_trip_safe_and_has_eight_instances():
    scheme = shared('example', id='cascade-cross')
    assert len(scheme['instances']) == 8
    assert shared('validate', scheme=json.loads(json.dumps(scheme))) == scheme
    assert scheme['finish'] == {'instance_id': 'destination', 'port_id': 'x+:1'}
