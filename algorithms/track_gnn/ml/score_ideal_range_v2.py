"""Frozen v2 soft scoring of unlabeled legal prefixes; not a constraint oracle."""
import argparse,json,sys
import torch
from train_ideal_range import RangeModel
from prepare_ideal_range_graph import encode_range
from prepare_ideal_range_graph_v2 import OUTPUT as DATA,ROOT
from prepare_ideal_length_graph_v2 import verify
from ideal_motion_graph_v1 import read_json,sha256_file,collate
MODELS=ROOT/'ml/data/phase6-ideal-range-gnn/v2'
def score(records):
    verify(MODELS);verify(DATA)
    if not records or len(records)>256:raise ValueError('invalid-score-batch-size')
    if len({r['sampleId'] for r in records})!=len(records):raise ValueError('duplicate-score-ID')
    graphs=[]
    for r in records:
        if r.get('completionLabel') is not None or r.get('completionMask') or r.get('lengthLabelMask') or r.get('witness') is not None:raise ValueError('labels-or-witness-forbidden')
        if r.get('labelStatus')!='inference-unlabeled' or r.get('supervisedEligible') is not False:raise ValueError('inference-status-required')
        graphs.append(encode_range(r))
    frozen=read_json(MODELS/'frozen-development-model.json');rep=frozen['representative'];p=read_json(MODELS/'preregistration.json')
    if p['dataHash']!=sha256_file(DATA/'manifest.json') or sha256_file(MODELS/rep['checkpoint'])!=rep['checkpointHash']:raise ValueError('model-context-mismatch')
    model=RangeModel(rep['variant']);model.load_state_dict(torch.load(MODELS/rep['checkpoint'],map_location='cpu',weights_only=True)['state_dict']);model.eval();norm=read_json(DATA/'normalization.json')
    with torch.no_grad():output=model(collate(graphs))
    if not torch.isfinite(output).all():raise ValueError('nonfinite-score')
    predictions=[{'sampleId':r['sampleId'],'completionProbability':float(torch.sigmoid(output[i,0])),
        'predictedTotalLength':float(output[i,1])*norm['totalLength']['std']+norm['totalLength']['mean'],
        'predictedRemainingLength':float(output[i,2])*norm['remainingLength']['std']+norm['remainingLength']['mean']} for i,r in enumerate(records)]
    return {'predictions':predictions,'modelHash':rep['checkpointHash'],'normalizationHash':sha256_file(DATA/'normalization.json'),'hardConstraintDecision':False,'labelsCreated':False,'weightsUpdated':False,'formalTrainingEligible':False}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--output');args=parser.parse_args()
    records=json.load(open(args.input,encoding='utf-8')) if args.input else json.load(sys.stdin)
    result=score(records)
    if args.output:
        from pathlib import Path
        path=Path(args.output)
        if path.exists():raise ValueError('output-exists')
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:print(json.dumps(result,allow_nan=False))
