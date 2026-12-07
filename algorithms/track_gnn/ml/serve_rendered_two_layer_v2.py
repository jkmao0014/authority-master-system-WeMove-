"""Serve the two-layer natural-drop checkpoint using the shared JSONL protocol."""
import sys
from pathlib import Path

import torch
import rendered_pose3d_features_v1 as features
from rendered_natural_drop_features_v1 import drop_check
from rendered_pose3d_gnn_v1 import MODEL_VERSION, Pose3DGNN
from serve_rendered_pose3d_offline_v1 import serve


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(Path(sys.argv[1]) / 'model.pt', map_location='cpu', weights_only=True)
    assert checkpoint['modelVersion'] == MODEL_VERSION and checkpoint['featureVersion'] == features.VERSION
    spec = checkpoint['spec']
    net = Pose3DGNN(hidden=spec['hidden'], rounds=spec['rounds'])
    net.load_state_dict(checkpoint['state_dict'])
    net.eval()
    features.static_check = drop_check
    serve([net])


if __name__ == '__main__':
    main()
