"""Prepare the Python inference environment owned by this platform."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = ROOT / '.venv-gnn'
PYTHON = ENVIRONMENT / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def main():
    if not PYTHON.is_file():
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(ENVIRONMENT)], check=True)
    # PyTorch includes deeply nested license files on Windows.
    python = '\\\\?\\' + str(PYTHON) if os.name == 'nt' else str(PYTHON)
    probe_code = ('import torch; assert torch.__version__ == "2.13.0+cpu"; '
                  'torch.set_num_threads(1); torch.use_deterministic_algorithms(True); print(torch.__version__)')
    probe = subprocess.run([python, '-c', probe_code],
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
    if probe.returncode:
        subprocess.run([python, '-m', 'pip', 'install', '-r', str(ROOT / 'requirements-gnn.txt')], check=True)
        subprocess.run([python, '-c', probe_code], check=True)
    print('平台 GNN 推理环境已就绪。')


if __name__ == '__main__':
    main()
