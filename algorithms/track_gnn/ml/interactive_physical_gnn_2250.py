"""Frozen 2250-route web inference. Static inputs only; no training or physics."""
import hashlib
import json
import sys
from pathlib import Path
import torch
import interactive_physical_static as static
from horizon120_pair_development import OrderedVisitGNN

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'assets/data/motion-design/physical_gnn_2250_v1.json'
VERSION = 'interactive-physical-gnn-design-v1'

def checked_config():
    config = json.loads(CONFIG.read_text('utf-8'))
    if config['version'] != 'physical-gnn-2250-deployment-v1' or config['trainingRoutes'] != 2250 or len(config['members']) != 3:
        raise ValueError('2250 deployment contract')
    for name, digest in config['files'].items():
        file = (ROOT/name).resolve()
        if not file.is_relative_to(ROOT) or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('frozen deployment hash mismatch: '+name)
    return config

def static_batch(graphs, norm):
    # Identical feature standardization and batch layout to joint_corpus_experiment.
    # Deliberately omit all truth, target, role/split and loss tensors.
    def normalize(rows, params):
        if any(len(row) != len(params['mean']) for row in rows):
            raise ValueError('feature dimensions')
        return torch.tensor([[(x-m)/s for x,m,s in zip(row,params['mean'],params['std'])] for row in rows],dtype=torch.float32)
    offsets=[];membership=[];offset=0
    for i,g in enumerate(graphs):
        offsets.append(torch.tensor(g['edgeIndex'],dtype=torch.long).t().contiguous()+offset)
        membership.append(torch.full((len(g['nodeRaw']),),i,dtype=torch.long));offset+=len(g['nodeRaw'])
    nodes=[r for g in graphs for r in g['nodeRaw']]
    batch=dict(x=normalize(nodes,norm['node']),xRawKind=torch.tensor([r[:2] for r in nodes]),
        model=torch.tensor([v for g in graphs for v in g['nodeModel']],dtype=torch.long),
        mode=torch.tensor([v for g in graphs for v in g['nodeMode']],dtype=torch.long),
        edgeIndex=torch.cat(offsets,dim=1),edgeAttr=normalize([r for g in graphs for r in g['edgeRaw']],norm['edge']),
        edgeType=torch.tensor([v for g in graphs for v in g['edgeType']],dtype=torch.long),
        graphIndex=torch.cat(membership),globalAttr=normalize([g['globalRaw'] for g in graphs],norm['global']),
        candidateId=[g['candidateId'] for g in graphs])
    if not all(torch.isfinite(v).all() for v in batch.values() if isinstance(v,torch.Tensor)):
        raise ValueError('nonfinite static tensor')
    return batch

def infer(payload):
    if payload.get('version') != VERSION or not 1 <= len(payload['rows']) <= 64:
        raise ValueError('interactive request scope')
    rows=payload['rows']
    if len({r['candidateId'] for r in rows}) != len(rows):raise ValueError('duplicate candidate')
    config=checked_config()
    allowed={(ROOT/name).resolve() for name in config['files']}
    def protect(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        file=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
        if file.is_relative_to(ROOT) and file.relative_to(ROOT).as_posix().startswith(('output/','ml/data/','ml/experiments/')):
            if file not in allowed:raise ValueError('inference cannot open experimental data: '+str(file))
            if isinstance(args[1],str) and any(c in args[1] for c in 'wa+'):raise ValueError('inference is read-only')
    sys.addaudithook(protect)
    torch.set_num_threads(1)
    norm=json.loads((ROOT/config['normalizer']).read_text('utf-8'))
    if norm['fitRole']!='train' or norm['validationOrTestUsed'] or len(norm['candidateIds'])!=2250:
        raise ValueError('normalizer provenance')
    members=[];graphs=None;registry=None
    with torch.inference_mode():
        for member in config['members']:
            checkpoint=torch.load(ROOT/member['checkpoint'],weights_only=True,map_location='cpu')
            if checkpoint['arm']!='expanded-compatible' or checkpoint['seed']!=member['seed'] or checkpoint['selectedStep']!=member['selectedStep'] or checkpoint['protocolSHA256']!=config['protocolSHA256'] or checkpoint['normalization']!=norm:
                raise ValueError('checkpoint identity')
            if registry is None:
                registry=checkpoint['registry'];graphs=[static.graph_from_row(row,registry) for row in rows]
                batch=static_batch(graphs,norm)
            elif checkpoint['registry']!=registry:raise ValueError('vocabulary mismatch')
            model=OrderedVisitGNN(registry,24).cpu();model.load_state_dict(checkpoint['state']);model.eval()
            out=model(batch)
            if not all(torch.isfinite(v).all() for v in out.values()):raise ValueError('nonfinite prediction')
            predictions=[]
            for i,g in enumerate(graphs):
                probability=float(out['capture'][i].sigmoid())
                time=float(out['regression'][i,0])*norm['regression'][0]['std'][0]+norm['regression'][0]['mean'][0]
                predictions.append(dict(candidateId=g['candidateId'],captureProbability=probability,
                    successfulEffectiveMotionTime=time,selectionValue=probability*max(time,0)))
            members.append(dict(seed=member['seed'],selectedStep=member['selectedStep'],checkpointSHA256=config['files'][member['checkpoint']],predictions=predictions))
    predictions=[]
    for i,g in enumerate(graphs):
        predictions.append(dict(candidateId=g['candidateId'],**{k:sum(m['predictions'][i][k] for m in members)/3 for k in ('captureProbability','successfulEffectiveMotionTime','selectionValue')},
            probabilityRange=[min(m['predictions'][i]['captureProbability'] for m in members),max(m['predictions'][i]['captureProbability'] for m in members)],
            unknownCategories=g['unknownCategories'],formalTrainingEligible=False))
    result=dict(version=VERSION,predictions=predictions,model={k:config[k] for k in ('name','modelId','architecture','trainingRoutes','sourceExperiment','policy','evidence','independentlyValidated')},
        trainingRuns=0,physicalTrials=0,testOpened=False,formalTrainingEligible=False)
    result['model'].update(members=[{k:v for k,v in m.items() if k!='predictions'} for m in members],inputConfigSHA256=hashlib.sha256(CONFIG.read_bytes()).hexdigest())
    static.finite(result)
    return result

if __name__=='__main__':
    try:print(json.dumps(infer(json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    except Exception as error:print(str(error),file=sys.stderr);sys.exit(1)
