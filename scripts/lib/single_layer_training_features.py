"""Explicit single-layer -> frozen legacy workspace-capacity adapter; no future features."""
import copy
import sys
from pathlib import Path
MODULE = Path(__file__).resolve().parents[2] / 'algorithms/track_gnn/ml'
sys.path.insert(0, str(MODULE))
import rendered_pose3d_features_v1 as features
from serve_rendered_pose3d_boundary_v1 import roundoff_static_check
features.static_check = roundoff_static_check

def normalized_state(state):
    value = copy.deepcopy(state)
    assert value['task']['maxLayers'] in (1, 4)
    assert all(body['center_mm'][2] == 24 for body in value['entities']), 'single-layer model scope'
    value['task']['maxLayers'] = 4
    return value

def encode(kind, value):
    if kind == 'route':
        return features.graph_from_route(normalized_state(value))
    assert kind == 'action' and set(value) == {'state', 'action'}
    assert all(body['center_mm'][2] == 24 for body in value['action']['newEntities'])
    return features.graph_from_decision(normalized_state(value['state']), copy.deepcopy(value['action']))
