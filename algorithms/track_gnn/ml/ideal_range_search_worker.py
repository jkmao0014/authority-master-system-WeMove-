"""Persistent, stateless frozen inference worker; no labels or optimization."""
import sys,json,time
import torch
from score_ideal_range_v2 import ROOT,DATA,MODELS,RangeModel,encode_range,verify,read_json,sha256_file,collate
verify(DATA);verify(MODELS)
rep=read_json(MODELS/'frozen-development-model.json')['representative']
if sha256_file(MODELS/rep['checkpoint'])!=rep['checkpointHash'] or read_json(MODELS/'preregistration.json')['dataHash']!=sha256_file(DATA/'manifest.json'):raise ValueError('context-mismatch')
model=RangeModel(rep['variant']);model.load_state_dict(torch.load(MODELS/rep['checkpoint'],map_location='cpu',weights_only=True)['state_dict']);model.eval();norm=read_json(DATA/'normalization.json')
print(json.dumps({'ready':True,'modelHash':rep['checkpointHash'],'normalizationHash':sha256_file(DATA/'normalization.json')}),flush=True)
for line in sys.stdin:
    try:
        records=json.loads(line)['records'];started=time.perf_counter()
        if not records or len(records)>256 or len({r['sampleId'] for r in records})!=len(records):raise ValueError('batch-size-or-duplicate')
        for r in records:
            if r['completionLabel'] is not None or r['completionMask'] or r['lengthLabelMask'] or r.get('witness') is not None or r['labelStatus']!='inference-unlabeled':raise ValueError('labels-forbidden')
        with torch.no_grad():output=model(collate([encode_range(r) for r in records]))
        if not torch.isfinite(output).all():raise ValueError('nonfinite-inference')
        predictions=[{'sampleId':r['sampleId'],'completionProbability':float(torch.sigmoid(output[i,0])),'predictedTotalLength':float(output[i,1])*norm['totalLength']['std']+norm['totalLength']['mean'],'predictedRemainingLength':float(output[i,2])*norm['remainingLength']['std']+norm['remainingLength']['mean']} for i,r in enumerate(records)]
        print(json.dumps({'predictions':predictions,'workerComputeSeconds':time.perf_counter()-started,'labelsCreated':False}),flush=True)
    except Exception as e:print(json.dumps({'error':str(e)}),flush=True)
