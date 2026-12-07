"""Preserve preassigned splits and quarantine masks; interface smoke only."""
from pathlib import Path
import json, math
import torch
from torch.utils.data import Dataset, DataLoader
from train_ideal_prefix_feasibility import encode_record
from ideal_motion_graph_v1 import read_json, read_jsonl, write_json, write_jsonl, sha256_file, collate, IdealMotionGNN, set_seed

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'ml/data/phase6-ideal-length-expanded/v2'
HISTORY=ROOT/'ml/data/phase6-ideal-length-history-audit/v1'
OUTPUT=ROOT/'ml/data/phase6-ideal-length-graph/v2'

class LengthDataset(Dataset):
    def __init__(self, directory, split):
        if split not in ('train','validation'): raise ValueError('test-closed')
        self.rows=[r for r in read_jsonl(Path(directory)/'graphs.jsonl') if r['split']==split and r['supervisedEligible']]
    def __len__(self): return len(self.rows)
    def __getitem__(self,index): return self.rows[index]

def make_loader(directory,split,batch_size=16,seed=20261005,shuffle=False):
    if split!='train' and shuffle: raise ValueError('validation-shuffle-forbidden')
    return DataLoader(LengthDataset(directory,split),batch_size=batch_size,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),collate_fn=collate,num_workers=0)

def masked_loss(output,records):
    cm=torch.tensor([r['lossMasks']['completion'] for r in records],dtype=torch.bool)
    lm=torch.tensor([r['lossMasks']['length'] for r in records],dtype=torch.bool)
    loss=output.sum()*0
    if cm.any():
        target=torch.tensor([r['rawLabels']['completion'] or 0 for r in records],dtype=output.dtype)
        loss=loss+torch.nn.functional.binary_cross_entropy_with_logits(output[cm,0],target[cm])
    if lm.any():
        target=torch.tensor([[r['normalizedLengthLabels'][k] or 0 for k in ['totalLength','remainingLength']] for r in records],dtype=output.dtype)
        loss=loss+torch.nn.functional.mse_loss(output[lm,1:],target[lm])
    return loss

def verify(directory):
    m=read_json(directory/'manifest.json')
    for file,digest in m['files'].items():
        if sha256_file(directory/file)!=digest: raise ValueError('source-hash-mismatch')

def finite(value):
    if isinstance(value,float) and not math.isfinite(value): raise ValueError('nonfinite-value')
    if isinstance(value,dict):
        for v in value.values(): finite(v)
    elif isinstance(value,list):
        for v in value: finite(v)

def main():
    if (OUTPUT/'manifest.json').exists(): raise ValueError('output-exists-use-new-version')
    verify(SOURCE);verify(HISTORY)
    rows=read_jsonl(SOURCE/'samples.jsonl'); history={r['sampleId']:r for r in read_jsonl(HISTORY/'overlap-records.jsonl')}
    if set(history)!={r['sampleId'] for r in rows}: raise ValueError('history-ID-mismatch')
    graphs=[];owners={}
    for r in rows:
        if r['split'] not in ('train','validation'): raise ValueError('test-closed')
        if r['supervisedEligible']:
            for key in ['taskFamilyId','prefixLineageId']:
                token=(key,r[key])
                if owners.setdefault(token,r['split'])!=r['split']: raise ValueError('qualified-lineage-leakage')
        nodes=r['nodes'];parent=nodes[:-1];origin=nodes[0]
        context={'remainingInventory':{m:n-sum(p['modelName']==m for p in parent) for m,n in r['inventory'].items()},'targetRouteLength':r['targetRouteLength'],'workspace':r['workspace'],'originCell':[origin[k] for k in ['col','row','layer']]}
        masks={'completion':bool(r['supervisedEligible'] and r['completionMask']),'length':bool(r['supervisedEligible'] and r['lengthLabelMask'])}
        g=encode_record({'state':{'nodes':parent,'prefixLength':len(parent),'decisionStateId':r['sampleId'],'context':context},'action':{'nextNode':nodes[-1],'actionId':r['sampleId']},'feasibilityLabel':r['completionLabel'],'feasibilityMask':masks['completion'],'completionStatus':r['labelStatus'],'split':r['split'],'taskId':r['taskId'],'taskFamilyId':r['taskFamilyId']})
        g.update(sampleId=r['sampleId'],prefixLineageId=r['prefixLineageId'],supervisedEligible=r['supervisedEligible'],quarantineReason=r['quarantineReason'],rawLabels={'completion':r['completionLabel'],'totalLength':r['bestObservedTotalLengthCells'],'remainingLength':r['bestObservedRemainingLengthCells']},rawLabelMasks={'completion':r['completionMask'],'length':r['lengthLabelMask']},lossMasks=masks,historicalShapeOverlap=history[r['sampleId']]['historicalShapeOverlap'])
        graphs.append(g)
    exact=[g for g in graphs if g['split']=='train' and g['lossMasks']['length']]
    if not exact: raise ValueError('no-exact-train-labels')
    norm={'fitSplit':'train','sampleIds':[g['sampleId'] for g in exact]}
    for k in ['totalLength','remainingLength']:
        values=torch.tensor([g['rawLabels'][k] for g in exact],dtype=torch.float64)
        norm[k]={'mean':float(values.mean()),'std':max(float(values.std(unbiased=False)),1e-6)}
    for g in graphs:
        g['normalizedLengthLabels']={k:(g['rawLabels'][k]-norm[k]['mean'])/norm[k]['std'] if g['lossMasks']['length'] else None for k in ['totalLength','remainingLength']}
        finite(g)
        if (len(g['nodeFeatures'][0]),len(g['edgeFeatures'][0]),len(g['globalFeatures']))!=(21,4,13): raise ValueError('feature-dimension-mismatch')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write_jsonl(OUTPUT/'graphs.jsonl',graphs);write_json(OUTPUT/'normalization.json',norm)
    set_seed(20261005);model=IdealMotionGNN(21,4,13,hidden=16,layers=1)
    batch=next(iter(make_loader(OUTPUT,'train',16,shuffle=True)));output=model(batch);loss=masked_loss(output,batch.records);loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(output).all() or not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads): raise ValueError('smoke-nonfinite')
    # A quarantined batch must carry zero gradient, even when raw labels exist.
    rejected=[g for g in graphs if not g['supervisedEligible']][:16]
    dummy=torch.randn(len(rejected),3,requires_grad=True);excluded=masked_loss(dummy,rejected);excluded.backward()
    if float(excluded)!=0 or not torch.equal(dummy.grad,torch.zeros_like(dummy)): raise ValueError('quarantine-loss-leak')
    smoke={'batchSize':len(batch.records),'outputShape':list(output.shape),'loss':float(loss.detach()),'finiteGradient':True,'quarantineZeroLossAndGradient':True,'optimizerSteps':0,'weightsSaved':False}
    report={'graphs':len(graphs),'qualifiedSplitCounts':{s:sum(g['split']==s and g['supervisedEligible'] for g in graphs) for s in ['train','validation']},'exactLengthCounts':{s:sum(g['split']==s and g['lossMasks']['length'] for g in graphs) for s in ['train','validation']},'quarantined':len(graphs)-sum(g['supervisedEligible'] for g in graphs),'nodeDim':21,'edgeDim':4,'globalDim':13,'normalizationTrainSamples':len(exact),'qualifiedLineageLeakage':False,'finiteFeatures':True,'testLabelsRead':False,'graphInterfaceReady':True,'formalTrainingEligible':False,'trainingStarted':False,'limitations':['13-of-54-development-tasks','historical-shape-overlap-not-unseen-shape-evaluation','future-model-must-start-from-scratch']}
    write_json(OUTPUT/'smoke-report.json',smoke);write_json(OUTPUT/'quality-report.json',report)
    write_json(OUTPUT/'feature-schema.json',{'version':'ideal-length-graph-v2','dimensions':[21,4,13],'encoder':'existing-static-geometric-21-4-13','heads':['completionLogit','normalizedTotalLength','normalizedRemainingLength'],'inputsExclude':['labels','witness','DFS-results','historyOverlap'],'maskRule':'supervisedEligible AND rawLabelMask','normalization':'exact-qualified-train-labels-only'})
    write_json(OUTPUT/'manifest.json',{'sourceManifestSha256':sha256_file(SOURCE/'manifest.json'),'historyManifestSha256':sha256_file(HISTORY/'manifest.json'),'scriptSha256':sha256_file(Path(__file__)),'files':{p.name:sha256_file(p) for p in OUTPUT.iterdir() if p.is_file()}})
    print(json.dumps({'quality':report,'smoke':smoke},indent=2))

if __name__=='__main__':main()
