from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path
from wemove_codes import CodeError

ROOT = Path(__file__).resolve().parents[3]
BULLET_ALGORITHM = "bullet-mesh-v1"
CATALOG = json.loads((ROOT / 'reference_data/catalog.json').read_text())['models']
SOURCE_RULES = json.loads((ROOT / 'reference_data/editor-rules.json').read_text())

def shared(operation: str, **payload):
    content = json.dumps({'operation': operation, **payload}, ensure_ascii=False, allow_nan=False)
    if len(content.encode()) > 2_200_000:
        raise CodeError('REQUEST_LIMIT', '请求内容超过 2 MB')
    try:
        run = subprocess.run([os.getenv('NODE_BINARY', 'node'), str(ROOT / 'services/geometry-worker/track-cli.cjs')], input=content, encoding='utf-8', capture_output=True, env={**os.environ, 'WEMOVE_BULLET_PYTHON': sys.executable}, timeout=600 if operation == 'simulate' else 15, cwd=ROOT)
        result = json.loads(run.stdout)
    except subprocess.TimeoutExpired as exc:
        raise CodeError('TRACK_BUDGET_EXCEEDED', '共享计算超过时间预算') from exc
    except (OSError, ValueError) as exc:
        raise CodeError('TRACK_WORKER_UNAVAILABLE', '共享计算进程不可用，请检查 Node.js 和部署资源') from exc
    if not result.get('ok'):
        error = result.get('error', {})
        raise CodeError(error.get('code', 'TRACK_VALIDATION_ERROR'), error.get('message', '方案校验失败'))
    return result['data']
