import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'services/api'))
import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from wemove.gnn_routes import create_router


class BridgeTest(unittest.TestCase):
    def setUp(self):
        async def auth(authorization: str = Header('')):
            if authorization != 'Bearer test':
                raise HTTPException(401)
        self.app = FastAPI()
        self.app.include_router(create_router(auth, lambda value: {'data': value}))
        self.client = TestClient(self.app, headers={'Authorization': 'Bearer test'})

    def transport(self, handler):
        original = httpx.AsyncClient
        return patch('wemove.gnn_routes.httpx.AsyncClient', side_effect=lambda **kw: original(transport=httpx.MockTransport(handler), **kw))

    def test_model_uses_existing_auth_and_local_target(self):
        self.assertEqual(self.client.get('/api/v1/gnn/model', headers={'Authorization': ''}).status_code, 401)
        def handler(request):
            self.assertEqual(str(request.url), 'http://127.0.0.1:8091/api/platform-gnn/model')
            return httpx.Response(200, json={'modelId': 'frozen'})
        with self.transport(handler):
            self.assertEqual(self.client.get('/api/v1/gnn/model').json()['data']['modelId'], 'frozen')

    def test_design_forwards_static_input_unchanged(self):
        body = {'inventory': {'1.glb': 72, '4.glb': 8, 'MK.glb': 1}, 'seed': 42, 'arm': 'stepwise-paired',
                'minimumLayers': 3, 'maxLayers': 3, 'budget': 512, 'beamWidth': 4}
        def handler(request):
            self.assertEqual(request.method, 'POST')
            self.assertEqual(json.loads(request.content), body)
            return httpx.Response(200, json={'entries': [], 'searchId': 'id'})
        with self.transport(handler):
            result = self.client.post('/api/v1/gnn/design', json=body)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()['data']['entries'], [])

    def test_input_and_route_boundaries(self):
        self.assertEqual(self.client.post('/api/v1/gnn/scheme', json={'path': '../../secret'}).status_code, 422)
        self.assertEqual(self.client.post('/api/v1/gnn/design', json=[]).status_code, 422)
        self.assertEqual(self.client.post('/api/v1/gnn/design', content='invalid').status_code, 422)
        self.assertEqual(self.client.post('/api/v1/gnn/design', content='x' * 17000).status_code, 413)
        self.assertEqual(self.client.get('/api/v1/gnn/dataset').status_code, 404)

    def test_extended_design_uses_the_long_operation_timeout(self):
        for budget, expected in [(64, 190), (256, 740), (256.0, 740)]:
            with self.subTest(budget=budget):
                with self.transport(lambda request: httpx.Response(200, json={'entries': []})) as factory:
                    response = self.client.post('/api/v1/gnn/design', json={'budget': budget})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(factory.call_args.kwargs['timeout'], expected)

    def test_unavailable_and_generator_errors_are_actionable(self):
        def unavailable(request):
            raise httpx.ConnectError('offline', request=request)
        with self.transport(unavailable):
            self.assertEqual(self.client.get('/api/v1/gnn/model').status_code, 503)
        with self.transport(lambda request: httpx.Response(400, json={'error': '库存不足'})):
            result = self.client.post('/api/v1/gnn/design', json={})
            self.assertEqual(result.status_code, 400)
            self.assertEqual(result.json()['detail'], '库存不足')


if __name__ == '__main__':
    unittest.main()
