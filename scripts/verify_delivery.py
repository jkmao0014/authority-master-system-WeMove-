"""Verify the file manifest and the complete model-resource catalog."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest_path = ROOT / 'DELIVERY_MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest['files']:
        path = (ROOT / entry['path']).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise RuntimeError('Missing or invalid path: ' + entry['path'])
        data = path.read_bytes()
        if len(data) != entry['size_bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise RuntimeError('Content mismatch: ' + entry['path'])
    catalog = json.loads((ROOT / 'reference_data/catalog.json').read_text())['models']
    for model in catalog:
        for path_field, hash_field in [('model_url', 'sha256'), ('mesh_url', 'mesh_sha256')]:
            path = ROOT / 'apps/web/public' / model[path_field]
            if hashlib.sha256(path.read_bytes()).hexdigest() != model[hash_field]:
                raise RuntimeError('Model resource mismatch: ' + model['id'])
        if not (ROOT / 'apps/web/public' / model['thumbnail']).is_file():
            raise RuntimeError('Missing thumbnail: ' + model['id'])
    print(json.dumps({'manifest_files_verified': len(manifest['files']), 'model_entries_verified': len(catalog),
                      'status': 'passed'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
