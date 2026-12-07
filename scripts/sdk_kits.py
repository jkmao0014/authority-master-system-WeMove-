"""Exercise versioned kit recipes and finite-stock schemes over the HTTP proxy."""
import json
import os
from pathlib import Path
from wemove_sdk import WemoveClient,WemoveError
ROOT=Path(__file__).resolve().parents[1]

def main():
    with WemoveClient(base_url=os.getenv('WEMOVE_API_URL','http://127.0.0.1:5173'),token=os.getenv('WEMOVE_TOKEN','')) as c:
        project=c.projects.create('套装数量实验')
        types=c.block_kits.list(project.id);assert len(types)==14
        recipe=json.loads((ROOT/'sample_data/kits/kit-learning-16.json').read_text())
        kit=c.block_kits.create(project_id=project.id,name='实验清单',data=recipe['data'])
        frozen=c.block_kits.snapshot(kit.id)
        scheme=json.loads((ROOT/'sample_data/schemes/flat-three.json').read_text());scheme['kit']=frozen
        record=c.track_schemes.create(project_id=project.id,name=scheme['name'],data=scheme)
        altered=json.loads(json.dumps(kit.data));altered['items'][0]['quantity']=5;altered['items'][1]['quantity']=5
        version=c.block_kits.update(kit.id,'实验清单二',altered,kit.version)
        assert len(c.block_kits.versions(kit.id))==2
        assert record.data.kit.version==1
        job=c.marbles.simulate(project_id=project.id,scheme=record.data)
        result=c.jobs.wait(job.id,timeout_s=120).result.outputs.simulation
        assert result.reached and result.elapsed_s-result.first_ground_contact.t<=.31
        archived=c.block_kits.archive(kit.id,version.version)
        restored=c.block_kits.restore(kit.id,archived.version)
        assert restored.status=='active'
        print(json.dumps({'project_id':project.id,'kit_id':kit.id,'scheme_id':record.id,'initialized_types':len(types),'used':len(scheme['instances']),'remaining':frozen.data.capacity-len(scheme['instances']),'frozen_version':frozen.version,'current_version':restored.version,'reached':result.reached,'elapsed_s':result.elapsed_s,'engine':result.engine_revision,'transport':'same-origin HTTP proxy','status':'passed'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
