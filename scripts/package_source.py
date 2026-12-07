"""Create a source archive and a content-addressed file manifest."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]
EXCLUDE_DIRS={'.git','.venv','node_modules','.local-data','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'sim2real-source.zip')
    args=parser.parse_args();target=args.output.resolve()
    if target.is_relative_to(ROOT):raise ValueError('Choose an archive destination outside the project directory.')
    files=[]
    for path in sorted(ROOT.rglob('*')):
        rel=path.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts) or not path.is_file() or path.is_symlink():continue
        if path.name in {'.env','AGENTS.md','DELIVERY_MANIFEST.json'} or path.suffix in {'.pyc','.pyo','.log','.tmp'}:continue
        data=path.read_bytes();files.append({'path':rel.as_posix(),'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    manifest={'schema_version':'source-delivery@1','version':json.loads((ROOT/'package.json').read_text())['version'],'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':files}
    mp=ROOT/'DELIVERY_MANIFEST.json';mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for row in files:archive.write(ROOT/row['path'],'wemove-platform/'+row['path'])
        archive.write(mp,'wemove-platform/DELIVERY_MANIFEST.json')
    print(json.dumps({'archive':str(target),'version':manifest['version'],'file_count':len(files)+1,'size_bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
