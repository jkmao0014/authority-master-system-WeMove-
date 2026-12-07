"""Kit inventory is authoritative, persistent and checked before scene loading."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
for path in ('services/api', 'packages/wemove-codes', 'packages/python-sdk'):
    sys.path.insert(0, str(ROOT / path))

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from wemove.db import Base, Resource
from wemove.block_kits import stable
from wemove.gnn_routes import create_router
from wemove.gnn_kits import bind_scheme
from wemove.track_service import CATALOG, shared
from wemove_codes import CodeError


class GnnKitBindingTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        self.session_patch = patch('wemove.gnn_kits.Session', self.session)
        self.session_patch.start()
        self.addCleanup(self.session_patch.stop)
        self.addCleanup(self.engine.dispose)
        self.project = str(uuid4())
        self.kit_id = str(uuid4())
        self.search = str(uuid4())
        self.catalog = {model['id']: model for model in CATALOG}
        self.hashes = {name + '.glb': self.catalog['edited/' + name]['sha256']
                       for name in [str(n) for n in range(1, 12)] + ['MK']}
        with self.session.begin() as db:
            db.add(Resource(id=self.project, kind='projects', status='active', name='test'))
        self.install_kit({'edited/1': 1, 'edited/2': 3, 'edited/MK': 1})
        self.app = FastAPI()
        self.app.include_router(create_router(lambda: None, lambda value: {'data': value}))
        self.client = TestClient(self.app)
        self.calls = []
        self.rendered_enabled = False
        self.all_actions_enabled = False

    def install_kit(self, counts):
        items = [{'name': self.catalog[model]['name'], 'quantity': quantity,
                  'definition': {'kind': 'catalog', 'model_id': model,
                                 'model_sha256': self.catalog[model]['sha256']}}
                 for model, quantity in counts.items()]
        record = {'id': self.kit_id, 'name': 'test kit', 'version': 1, 'status': 'active',
                  'data': {'schema_version': 'block-kit@1', 'capacity': sum(counts.values()),
                           'description': '', 'items': items}}
        self.kit = shared('freeze-kit', record=record)
        with self.session.begin() as db:
            for key in (self.kit_id, stable(self.kit_id + ':1')):
                old = db.get(Resource, key)
                if old:
                    db.delete(old)
            db.flush()
            db.add(Resource(id=self.kit_id, kind='block-kits', project_id=self.project,
                            name=record['name'], status='active', data=record['data']))
            db.add(Resource(id=stable(self.kit_id + ':1'), kind='block-kit-versions',
                            project_id=self.project, name=record['name'], status='published', data=record))

    def body(self):
        return {'kit': {'id': self.kit_id, 'version': 1, 'project_id': self.project},
                'arm': 'stepwise-paired', 'lengthMode': 'auto', 'startModel': '2.glb',
                'maxLayers': 1, 'minimumLayers': 1, 'budget': 32, 'beamWidth': 4, 'seed': 1}

    def handler(self, request):
        action = request.url.path.rsplit('/', 1)[-1]
        body = json.loads(request.content) if request.content else None
        self.calls.append((action, body))
        if action == 'model':
            return httpx.Response(200, json={'assetHashes': self.hashes,
                'arms': ['stepwise-paired', 'stepwise-all-actions'] if self.all_actions_enabled else ['stepwise-paired'],
                'geometryFamilies': ['edited', 'rendered'] if self.rendered_enabled else ['edited'],
                'catalogModelHashes': {m['id']: m['sha256'] for m in CATALOG if m['family']=='rendered'} if self.rendered_enabled else {}})
        if action == 'design':
            return httpx.Response(200, json={'searchId': self.search, 'entries': [{'candidateId': 'one'}]})
        if action == 'scheme':
            return httpx.Response(200, json=shared('example', id='flat-three'))
        raise AssertionError(action)

    def transport(self):
        original = httpx.AsyncClient
        return patch('wemove.gnn_routes.httpx.AsyncClient',
                     side_effect=lambda **kw: original(transport=httpx.MockTransport(self.handler), **kw))

    def test_rendered_all_actions_uses_registered_kit_stock(self):
        self.rendered_enabled = True
        self.all_actions_enabled = True
        counts = {f'rendered/{name}': 1 for name in [str(n) for n in range(1, 13)] + ['MK']}
        for name in ['8', '9', '12']:
            counts[f'rendered/{name}'] += 1
        self.install_kit(counts)
        with self.transport():
            response = self.client.post('/api/v1/gnn/design', json={**self.body(), 'arm': 'stepwise-all-actions'})
        self.assertEqual(response.status_code, 200, response.text)
        body = next(body for action, body in self.calls if action == 'design')
        self.assertEqual(body['arm'], 'stepwise-all-actions')
        self.assertEqual(body['geometryFamily'], 'rendered')
        self.assertEqual(sum(body['inventory'].values()), 16)
        self.assertEqual(body['inventory']['9.glb'], 2)
        self.assertEqual(response.json()['data']['kit'], self.kit)

    def test_all_actions_requires_backend_capability(self):
        self.rendered_enabled = True
        self.install_kit({'rendered/1': 1, 'rendered/2': 3, 'rendered/MK': 1})
        with self.transport():
            response = self.client.post('/api/v1/gnn/design', json={**self.body(), 'arm': 'stepwise-all-actions'})
        self.assertEqual(response.status_code, 422)
        self.assertFalse(any(action == 'design' for action, body in self.calls))

    def test_registered_stock_includes_supports_and_survives_a_new_router(self):
        with self.transport():
            result = self.client.post('/api/v1/gnn/design', json=self.body())
        self.assertEqual(result.status_code, 200, result.text)
        body = next(body for action, body in self.calls if action == 'design')
        self.assertEqual(body['inventory'], {'1.glb': 1, '2.glb': 3, 'MK.glb': 1})
        self.assertNotIn('kit', body)
        self.assertEqual(result.json()['data']['kit'], self.kit)
        # Scene stock is recovered from the database, not from client-supplied inventory.
        other_app = FastAPI()
        other_app.include_router(create_router(lambda: None, lambda value: {'data': value}))
        with self.transport():
            response = TestClient(other_app).post('/api/v1/gnn/scheme',
                        json={'searchId': self.search, 'candidateId': 'one'})
        self.assertEqual(response.status_code, 200, response.text)
        scheme = response.json()['data']
        self.assertEqual(scheme['kit'], self.kit)
        stock = shared('inventory', scheme=scheme)
        self.assertEqual((stock['used'], stock['remaining'], stock['issues']), (3, 2, []))

    def test_extra_stock_fixed_count_and_legacy_model_are_rejected_before_search(self):
        variants = [{'inventory': {'1.glb': 72}}, {'supportStock': 72}, {'target': 5}, {'geometryFamily': 'rendered'},
                    {'lengthMode': 'exact'}, {'arm': 'local-shortcut'}]
        with self.transport():
            for change in variants:
                result = self.client.post('/api/v1/gnn/design', json={**self.body(), **change})
                self.assertEqual(result.status_code, 422, result.text)
        self.assertEqual(self.calls, [])

    def test_unregistered_cross_project_and_forged_kit_are_rejected(self):
        for change in ({'id': str(uuid4())}, {'project_id': str(uuid4())}, {'version': 2},
                       {'data': self.kit['data']}, {'version': True}):
            body = self.body()
            body['kit'].update(change)
            # require_project uses CodeError in the full application.
            try:
                response = self.client.post('/api/v1/gnn/design', json=body)
                self.assertEqual(response.status_code, 422)
            except CodeError as error:
                self.assertIn('项目', str(error))

    def test_rendered_12_and_unknown_hash_are_never_substituted(self):
        for counts in ({'rendered/2': 1, 'rendered/12': 1, 'rendered/MK': 1},
                       {'edited/12': 1, 'edited/MK': 1}):
            self.install_kit(counts)
            self.calls.clear()
            with self.transport():
                result = self.client.post('/api/v1/gnn/design', json=self.body())
            self.assertEqual(result.status_code, 422, result.text)
            self.assertIn('尚未接入', result.json()['detail'])
            self.assertEqual([action for action, body in self.calls], ['model'])
        self.install_kit({'edited/2': 1, 'edited/MK': 1})
        self.hashes['2.glb'] = '0' * 64
        with self.transport():
            self.assertEqual(self.client.post('/api/v1/gnn/design', json=self.body()).status_code, 422)

    def test_candidate_must_belong_to_the_bound_round(self):
        with self.transport():
            self.client.post('/api/v1/gnn/design', json=self.body())
            self.calls.clear()
            result = self.client.post('/api/v1/gnn/scheme', json={'searchId': self.search, 'candidateId': 'other'})
        self.assertEqual(result.status_code, 422)
        self.assertEqual(self.calls, [])

    def test_rendered_family_is_derived_from_registered_kit_including_12(self):
        self.rendered_enabled = True
        counts = {'rendered/' + str(n): 1 for n in range(1, 13)}
        counts.update({'rendered/MK': 1, 'rendered/12': 4})
        self.install_kit(counts)
        with self.transport():
            response = self.client.post('/api/v1/gnn/design', json=self.body())
        self.assertEqual(response.status_code, 200, response.text)
        body = next(body for action, body in self.calls if action == 'design')
        self.assertEqual(body['geometryFamily'], 'rendered')
        self.assertEqual(body['inventory']['12.glb'], 4)
        self.assertEqual(body['inventory']['1.glb'], 1)
        self.assertEqual(sum(body['inventory'].values()), 16)

    def test_mixed_model_families_cannot_be_silently_merged(self):
        self.rendered_enabled = True
        self.install_kit({'rendered/2': 1, 'edited/4': 1, 'rendered/MK': 1})
        with self.transport():
            response = self.client.post('/api/v1/gnn/design', json=self.body())
        self.assertEqual(response.status_code, 422)
        self.assertIn('混用', response.json()['detail'])
        self.assertFalse(any(action == 'design' for action, body in self.calls))

    def test_support_identity_and_overdraw_are_validated_by_real_core(self):
        scheme = shared('example', id='flat-three')
        base = self.catalog['base/base']
        scheme['definitions']['support'] = {'kind': 'catalog', 'model_id': 'base/base', 'model_sha256': base['sha256']}
        scheme['instances'].append({'id': 'support', 'definition_ref': 'support',
                                    'position_m': [0, .1, .024], 'quaternion_xyzw': [0, 0, 0, 1]})
        scheme['build_order'].append('support')
        context = {'kit': self.kit, 'candidate_ids': ['one']}
        bound = bind_scheme(scheme, context, 'one')
        self.assertEqual(bound['definitions']['support']['model_id'], 'edited/1')
        self.assertEqual(shared('inventory', scheme=bound)['remaining'], 1)
        extra = deepcopy(scheme['instances'][-1])
        extra.update(id='extra-support', position_m=[0, .2, .024])
        scheme['instances'].append(extra)
        scheme['build_order'].append(extra['id'])
        with self.assertRaisesRegex(CodeError, 'INVENTORY_EXCEEDED|需要'):
            bind_scheme(scheme, context, 'one')


if __name__ == '__main__':
    unittest.main()
