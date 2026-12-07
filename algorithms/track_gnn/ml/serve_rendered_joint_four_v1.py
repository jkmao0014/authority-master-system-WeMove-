"""Serve the three reviewed joint checkpoints against live 1–4 layer graph inputs."""
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import rendered_pose3d_features_v1 as features
from rendered_pose3d_gnn_v1 import MODEL_VERSION, Pose3DGNN
from serve_rendered_pose3d_boundary_v1 import roundoff_static_check
from serve_rendered_pose3d_offline_v1 import serve


def static_check(state):
    """Use the exact gap rules applied in held-out evaluation."""
    try:
        return roundoff_static_check(state)
    except ValueError as error:
        if str(error) != 'disconnected ordered ports':
            raise
    visits = state['visits']
    segments = [0]
    tolerance = .000020000001
    for i, (prev, curr) in enumerate(zip(visits, visits[1:]), 1):
        a, b = prev['output'], curr['input']
        if a is None or any(x != -y for x, y in zip(a['normal'], b['normal'])):
            raise ValueError('disconnected ordered ports')
        pa, pb = a['position_mm'], b['position_mm']
        if math.dist(pa, pb) <= tolerance:
            continue
        x, y, z = a['normal']
        dx, dy, dz = (v - u for u, v in zip(pa, pb))
        forward = x * dx + y * dy
        if (z != 0 or abs(dz + 48) > tolerance or abs(x * dy - y * dx) > tolerance
                or min(abs(forward), abs(forward - 48)) > tolerance):
            raise ValueError('unsupported planned gap')
        segments.append(i)
    if len(segments) > 4:
        raise ValueError('more than three planned drops')
    for start, end in zip(segments, segments[1:] + [len(visits)]):
        roundoff_static_check({**state, 'visits': visits[start:end]})
    return {e['id']: e for e in state['entities']}


def main(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['trainingVersion'] == 'joint-layers-1-4-v1'
    models = []
    for row in manifest['members']:
        path = directory / row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['modelVersion'] == MODEL_VERSION and saved['featureVersion'] == features.VERSION
        assert saved['trainingVersion'] == manifest['trainingVersion']
        model = Pose3DGNN(hidden=saved['spec']['hidden'], rounds=saved['spec']['rounds'])
        model.load_state_dict(saved['state_dict'])
        model.eval()
        models.append(model)
    assert len(models) == 3
    features.static_check = static_check
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    serve(models)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

