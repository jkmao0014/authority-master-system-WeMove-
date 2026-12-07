"""New interactive inference only. No datasets, optimizers, training or physics calls."""
import hashlib
import json
import sys
from pathlib import Path
import torch
import interactive_physical_static as static
import horizon120_observed_graph as observed
from receiver_auxiliary_interface import ReceiverAuxiliaryGNN, static_input

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'interactive-physical-gnn-design-v1'
CONFIG = ROOT/'assets/data/motion-design/interactive_physical_gnn_v1.json'

def checked_config():
    config = json.loads(CONFIG.read_text('utf-8'))
    if config['version'] != VERSION:
        raise ValueError('interactive inference version')
    for name, digest in config['files'].items():
        file = (ROOT/name).resolve()
        if not file.is_relative_to(ROOT) or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('frozen model/normalizer/codec hash mismatch: '+name)
    return config

def infer(payload):
    if payload.get('version') != VERSION or not 1 <= len(payload['rows']) <= 64:
        raise ValueError('interactive request scope')
    rows = payload['rows']
    if len({r['candidateId'] for r in rows}) != len(rows):
        raise ValueError('duplicate candidate')
    config = checked_config()
    # Prevent future helpers from accidentally opening stored labels or protected splits.
    allowed = {(ROOT/name).resolve() for name in config['files']}
    def protect_experiment_data(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        file = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if file.is_relative_to(ROOT) and file.relative_to(ROOT).as_posix().startswith(('output/', 'ml/data/', 'ml/experiments/')):
            if file not in allowed:
                raise ValueError('interactive inference cannot open experimental labels/splits: '+str(file))
            if isinstance(args[1], str) and any(c in args[1] for c in 'wa+'):
                raise ValueError('interactive inference is read-only')
    sys.addaudithook(protect_experiment_data)
    torch.set_num_threads(1)
    registry = json.loads((ROOT/config['graphRoot']/'vocabulary.json').read_text('utf-8'))
    graphs = [static.graph_from_row(row, registry) for row in rows]
    # Missing labels stay missing. Only static_input is passed to the network.
    for g, row in zip(graphs, rows, strict=True):
        g['poolId'], g['mechanism'] = row['poolId'], row['mechanism']
        g['labels'].update(regressionLossMask=[False]*4, observedTimeCensored=False)
    members = []
    with torch.inference_mode():
        for fold in range(3):
            norm = json.loads((ROOT/config['graphRoot']/f'fold{fold}-normalization.json').read_text('utf-8'))
            if norm['version'] != 'receiver-hard-case-graph-p54as-v1' or norm['heldoutUsed'] or norm['validationOrTestUsed']:
                raise ValueError('normalizer provenance')
            params = dict(norm, version=observed.VERSION)
            params['global'] = params.pop('global_')
            normalized = [observed.normalize(g, params) for g in graphs]
            batch = static_input(observed.collate(normalized))
            for seed in (20261024, 20261025):
                model = ReceiverAuxiliaryGNN(registry, seed)
                run = f'fold{fold}-main-only-{seed}'
                weight = ROOT/config['runRoot']/'runs'/run/'final.pt'
                model.load_state_dict(torch.load(weight, weights_only=True, map_location='cpu'))
                model.eval()
                out = model(batch)
                if not all(torch.isfinite(t).all() for t in out.values()):
                    raise ValueError('nonfinite model output')
                values = []
                for i,g in enumerate(graphs):
                    time = float(out['regression'][i,0])*norm['regression'][0]['std'][0]+norm['regression'][0]['mean'][0]
                    probability = float(out['capture'][i].sigmoid())
                    values.append(dict(candidateId=g['candidateId'],captureProbability=probability,
                        successfulEffectiveMotionTime=time, selectionValue=probability*max(time,0)))
                members.append(dict(run=run, checkpointSHA256=config['files'][weight.relative_to(ROOT).as_posix()],predictions=values))
    predictions=[]
    for i,g in enumerate(graphs):
        predictions.append(dict(candidateId=g['candidateId'], **{key:sum(m['predictions'][i][key] for m in members)/len(members)
            for key in ('captureProbability','successfulEffectiveMotionTime','selectionValue')},
            probabilityRange=[min(m['predictions'][i]['captureProbability'] for m in members),max(m['predictions'][i]['captureProbability'] for m in members)],
            unknownCategories=g['unknownCategories'], formalTrainingEligible=False))
    result=dict(version=VERSION,predictions=predictions,model=dict(name='P54-AT-R2 main-only 六检查点等权实验集成',
        policy=config['policy'],members=[{k:v for k,v in m.items() if k!='predictions'} for m in members],
        inputConfigSHA256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),independentlyValidated=False),
        trainingRuns=0,testOpened=False,formalTrainingEligible=False)
    static.finite(result)
    return result

if __name__ == '__main__':
    try:
        print(json.dumps(infer(json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    except Exception as e:
        print(str(e),file=sys.stderr)
        sys.exit(1)
