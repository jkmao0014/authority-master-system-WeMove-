"""Create, edit and archive a coded block, then simulate a multilevel scheme."""
from pathlib import Path
import json
import os
from wemove_sdk import WemoveClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with WemoveClient(base_url=os.getenv('WEMOVE_API_URL', 'http://127.0.0.1:5173'),
                      token=os.getenv('WEMOVE_TOKEN', '')) as client:
        project = client.projects.create(name='多层轨道研究')
        assert len(client.block_center.list(project.id)) == 103
        code = client.source_codes.decode('y1F')
        data = {'definition': {'kind': 'code', 'geometry_code': code.canonical_code,
                               'rule_sha256': code.source_sha256}, 'category': 'custom', 'description': '参数化直轨'}
        block = client.block_center.create(project_id=project.id, name='实验直轨', data=data)
        block = client.block_center.update(block.id, '参数化实验直轨', data, block.version)
        assert len(client.block_center.versions(block.id)) == 2
        archived = client.block_center.archive(block.id, block.version)
        restored = client.block_center.restore(block.id, archived.version)
        assert restored.status == 'active'
        scheme = json.loads((ROOT / 'sample_data/schemes/cascade.json').read_text())
        record = client.track_schemes.create(project_id=project.id, name=scheme['name'], data=scheme)
        job = client.marbles.simulate(project_id=project.id, scheme=record.data)
        result = client.jobs.wait(job.id, timeout_s=120).result.outputs.simulation
        assert result.reached and not result.geometry_check.connected
        print(json.dumps({'project_id': project.id, 'block_id': restored.id, 'block_version': restored.version,
                          'scheme_id': record.id, 'simulation_reached': result.reached,
                          'free_flight_count': len(result.transitions), 'transport': 'same-origin HTTP proxy'},
                         ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
