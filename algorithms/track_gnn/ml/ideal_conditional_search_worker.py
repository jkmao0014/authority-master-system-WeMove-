"""Frozen ranking inference; rejects labels and actual development-input overlap."""
import sys,json
import torch
from ideal_conditional_pair_interface import ROOT,DATA,ConditionalModel
from ideal_motion_graph_v1 import read_json,read_jsonl,sha256_file,collate,set_seed
from prepare_ideal_length_graph_v2 import verify
from prepare_ideal_range_graph import encode_range
from audit_ideal_prefix_isolation_v1 import tensor_fingerprint
DIR=ROOT/'ml/data/phase6-ideal-conditional-search/v1'
MODELS=ROOT/'ml/data/phase6-ideal-conditional-training/v2'
verify(DIR);verify(DATA);verify(MODELS)
p=read_json(DIR/'preregistration.json');rep=p['model']
if sha256_file(MODELS/rep['checkpoint'])!=rep['checkpointHash'] or sha256_file(MODELS/'manifest.json')!=rep['modelManifestHash']:raise ValueError('frozen-model-mismatch')
set_seed(20261011);model=ConditionalModel('gnn');model.load_state_dict(torch.load(MODELS/rep['checkpoint'],map_location='cpu',weights_only=True)['state_dict']);model.eval()
history={tensor_fingerprint(g) for g in read_jsonl(DATA/'graphs.jsonl')}
print(json.dumps({'ready':True,'modelHash':rep['checkpointHash'],'historyRecords':len(history)}),flush=True)
for line in sys.stdin:
    try:
        records=json.loads(line)['records']
        if not records or len(records)>p['maxScoreBatch']:raise ValueError('batch-size')
        graphs=[]
        for r in records:
            if r['completionLabel'] is not None or r['completionMask'] or r['lengthLabelMask'] or r.get('witness') is not None or r['bestObservedTotalLengthCells'] is not None or r['bestObservedRemainingLengthCells'] is not None or r['labelStatus']!='inference-unlabeled':raise ValueError('labels-forbidden')
            g=encode_range(r)
            if tensor_fingerprint(g) in history:raise ValueError('development-tensor-overlap')
            graphs.append(g)
        with torch.no_grad():out=model(collate(graphs))
        if not torch.isfinite(out).all():raise ValueError('nonfinite-inference')
        # Adapter field expected by shared beam executor; this is rank, NOT length.
        print(json.dumps({'predictions':[{'sampleId':r['sampleId'],'predictedTotalLength':float(out[i,3]),'rankScore':float(out[i,3]),'completionProbability':float(torch.sigmoid(out[i,0]))} for i,r in enumerate(records)],'tensorOverlap':0,'checkedInputs':len(records)}),flush=True)
    except Exception as e:print(json.dumps({'error':str(e)}),flush=True)
