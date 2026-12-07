import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Training checks require the GNN Python environment')
class LongTrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('long_training', ROOT / 'scripts/train_gnn_long_routes.py')
        cls.training = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.training)

    def route(self):
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        inventory = {model: 1 for model in self.training.features.MODELS}
        inventory['2'] = 4
        return dict(version=self.training.features.VERSION,
            task=dict(inventory=inventory, physics=copy.deepcopy(self.training.features.PHYSICS), maxLayers=4,
                releasePosition_mm=[-11.2, 0, 48], releaseNormal=[-1, 0, 0]),
            entities=[dict(id='a', model='2', center_mm=[0, 0, 24], rotation=identity),
                      dict(id='b', model='MK', center_mm=[48, 0, 24], rotation=identity)],
            visits=[dict(entityId='a', input=dict(portId='x-:1', position_mm=[-24, 0, 48], normal=[-1, 0, 0]),
                         output=dict(portId='x+:1', position_mm=[24, 0, 48], normal=[1, 0, 0])),
                    dict(entityId='b', input=dict(portId='x-:1', position_mm=[24, 0, 48], normal=[-1, 0, 0]), output=None)])

    def test_grouping_normalizes_float_zero_translation_and_yaw(self):
        original = self.route()
        moved = copy.deepcopy(original)
        for body in moved['entities']:
            x, y, z = body['center_mm']
            body['center_mm'] = [-float(y) + 144, float(x) - 288, float(z)]
            body['rotation'] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.assertEqual(self.training.canonical_structure(original), self.training.canonical_structure(moved))

    def test_topology_preserves_reuse_identity(self):
        original = self.route()
        reused = copy.deepcopy(original)
        reused['visits'].insert(1, copy.deepcopy(reused['visits'][0]))
        self.assertNotEqual(self.training.route_topology_key(original), self.training.route_topology_key(reused))

    def test_connected_aliases_stay_in_one_component(self):
        groups = self.training.Components()
        groups.join('parent', 'child')
        groups.join('child', 'stock-variant')
        groups.join('rotated', 'stock-variant')
        self.assertEqual(len({groups.find(value) for value in ['parent', 'child', 'stock-variant', 'rotated']}), 1)

    def test_physical_targets_cannot_enter_network_input(self):
        route = self.route()
        self.training.features.graph_from_route(route)
        route['successfulTime_s'] = 1.7
        with self.assertRaises(ValueError):
            self.training.features.graph_from_route(route)


if __name__ == '__main__':
    unittest.main()
