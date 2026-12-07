import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml'))
import rendered_pose3d_features_v1 as features
from rendered_pose3d_candidate_graph_v1 import CandidateGraph, candidate_views

I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
R = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


def port(name, x, z=48, sign=1):
    return {'portId': name, 'position_mm': [x, 24, z], 'normal': [sign, 0, 0]}


def cube(name, model, x, rotation=I):
    return {'id': name, 'model': model, 'center_mm': [x, 24, 24], 'rotation': rotation}


def visit(entity, source, destination):
    return {'entityId': entity, 'input': source, 'output': destination}


def placement(body, channel):
    return {'kind': 'place-with-bearing-prerequisites', 'newEntities': [body], 'visit': channel}


def state(entities=(), visits=()):
    inventory = dict.fromkeys(features.MODELS, 1)
    inventory.update({'2': 2, '3': 2, '11': 2})
    return {
        'version': features.VERSION,
        'task': {'inventory': inventory, 'physics': features.PHYSICS, 'maxLayers': 4,
                 'releasePosition_mm': [0, 24, 48], 'releaseNormal': [-1, 0, 0]},
        'entities': list(entities), 'visits': list(visits),
    }


class CandidateGraphTest(unittest.TestCase):
    def test_distinct_poses_distinct_channels_and_same_cell_exclusion(self):
        a = cube('A', '11', 24)
        turned = cube('A', '11', 24, R)
        top = visit('A', port('x-:1', 0, sign=-1), port('x+:2', 48))
        middle = visit('A', top['input'], port('x+:1', 48, 24))
        rotated = visit('A', port('x-:1', 0, 24, -1), port('x+:1', 48, 24))
        unchanged = state()
        actions = [placement(a, top), placement(a, middle), placement(turned, rotated)]
        joint = CandidateGraph(unchanged, actions)
        self.assertEqual(len(joint.node_raw), 5)
        self.assertEqual(len(set(joint.candidate_channel_nodes)), 3)
        self.assertEqual(len(joint.placements_by_cell[(24, 24, 24)]), 2)
        self.assertEqual(joint.branches[0].nodes[0], joint.branches[1].nodes[0])
        self.assertNotEqual(joint.branches[0].nodes[0], joint.branches[2].nodes[0])
        for i, action in enumerate(actions):
            self.assertEqual(joint.checkpoint_view(i), features.graph_from_decision(unchanged, action))

    def test_shared_prefix_and_reuse_without_extra_inventory(self):
        a, b = cube('A', '11', 24), cube('B', '2', 72)
        top = visit('A', port('x-:1', 0, sign=-1), port('x+:2', 48))
        back = visit('B', port('x-:2', 48, sign=-1), port('x-:1', 48, 24, -1))
        prefix = state([a, b], [top, back])
        reuse = {'kind': 'reuse-visited-entity', 'newEntities': [],
                 'visit': visit('A', port('x+:1', 48, 24), port('x-:2', 0, 24, -1))}
        joint = CandidateGraph(prefix, [reuse, copy.deepcopy(reuse)])
        branch = joint.checkpoint_view(0)
        self.assertEqual(joint.candidate_channel_nodes[0], joint.candidate_channel_nodes[1])
        self.assertEqual(len(joint.placements_by_cell), 0)
        self.assertEqual(len(joint.node_raw), 5)
        self.assertEqual(branch['entityNodes'], 2)
        width = len(features.MODELS)
        self.assertEqual(branch['globalRaw'][width:width * 2], branch['globalRaw'][width * 2:width * 3])
        self.assertEqual(joint.node_keys[2][2], joint.node_keys[-1][1])
        illegal = {**reuse, 'newEntities': [a]}
        with self.assertRaisesRegex(ValueError, 'must not be charged twice'):
            CandidateGraph(prefix, [illegal])

    def test_interleaved_states_keep_input_score_order(self):
        first = state()
        second = state()
        second['task']['releasePosition_mm'] = [48, 24, 48]
        a, b = cube('A', '11', 24), cube('B', '2', 72)
        actions = [
            (first, placement(a, visit('A', port('x-:1', 0, sign=-1), port('x+:2', 48)))),
            (second, placement(b, visit('B', port('x-:2', 48, sign=-1), port('x+:2', 96)))),
            (first, placement(a, visit('A', port('x-:1', 0, sign=-1), port('x+:1', 48, 24)))),
        ]
        items = [{'kind': 'action', 'input': {'state': s, 'action': a}} for s, a in actions]
        views, stats = candidate_views(items)
        self.assertEqual(stats['parentGraphs'], 2)
        self.assertEqual(stats['largestActionGroup'], 2)
        self.assertEqual(views, [features.graph_from_decision(s, a) for s, a in actions])


if __name__ == '__main__':
    unittest.main()

