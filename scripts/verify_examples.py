"""Run every packaged scheme against the shared mesh-based marble engine."""
from pathlib import Path
import argparse
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def invoke(request: dict) -> dict:
    result = subprocess.run(['node', 'services/geometry-worker/track-cli.cjs'], cwd=ROOT,
                            input=json.dumps(request), text=True, capture_output=True, timeout=180)
    payload = json.loads(result.stdout)
    if result.returncode or not payload.get('ok'):
        raise RuntimeError(payload.get('error', result.stderr))
    return payload['data']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/test-results/current')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for example in invoke({'operation': 'examples'}):
        started = time.perf_counter()
        result = invoke({'operation': 'simulate', 'scheme': example['data']})
        expected = example['id'] not in {'stationary', 'gap'}
        if result['reached'] != expected:
            raise AssertionError(f"{example['id']}: unexpected reached={result['reached']}")
        records.append({'id': example['id'], 'name': example['name'], 'reached': result['reached'],
                        'geometrically_connected': result['geometry_check']['connected'],
                        'free_flight_count': len([t for t in result['transitions'] if t['kind'] == 'free_flight']),
                        'touched_instances': result['touched_instances'], 'visited_instances': result['visited_instances'],
                        'trajectory_samples': len(result['trajectory']), 'engine': result['engine'],
                        'scheme_hash': result['scheme_hash'], 'elapsed_wall_s': round(time.perf_counter() - started, 3)})
        (args.output / f"physics-{example['id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    (args.output / 'physics-summary.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
