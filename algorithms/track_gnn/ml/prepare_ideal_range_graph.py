"""Range-aware developer graph interface. No training or test creation."""
from pathlib import Path
import json
import torch
from train_ideal_prefix_feasibility import encode_record
from prepare_ideal_length_graph_v2 import verify,finite,make_loader,masked_loss
from ideal_motion_graph_v1 import read_json,read_jsonl,write_json,write_jsonl,sha256_file,IdealMotionGNN,set_seed

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'ml/data/phase6-ideal-range-length-pilot/v1'
HISTORY=ROOT/'ml/data/phase6-ideal-range-history/v1'
OUTPUT=ROOT/'ml/data/phase6-ideal-range-graph/v1'

def encode_range(r):
    if not (2<=r['minRouteLength']<=r['maxRouteLength']<=12):raise ValueError('invalid-range')
    nodes=r['nodes'];parent=nodes[:-1];origin=nodes[0]
    context={'remainingInventory':{m:n-sum(p['modelName']==m for p in parent) for m,n in r['inventory'].items()},'targetRouteLength':r['maxRouteLength'],'workspace':r['workspace'],'originCell':[origin[k] for k in ['col','row','layer']]}
    masks={'completion':bool(r['supervisedEligible'] and r['completionMask']),'length':bool(r['supervisedEligible'] and r['lengthLabelMask'])}
    g=encode_record({'state':{'nodes':parent,'prefixLength':len(parent),'decisionStateId':r['sampleId'],'context':context},'action':{'nextNode':nodes[-1],'actionId':r['sampleId']},'feasibilityLabel':r['completionLabel'],'feasibilityMask':masks['completion'],'completionStatus':r['labelStatus'],'split':r['split'],'taskId':r['taskId'],'taskFamilyId':r['taskFamilyId']})
    # Existing max-length slots are explicit upper bounds, not exact targets.
    g['globalFeatures'].extend([r['minRouteLength']/12,(r['maxRouteLength']-r['minRouteLength'])/12,max(0,r['minRouteLength']-len(nodes))/12])
    g.update(sampleId=r['sampleId'],prefixLineageId=r['prefixLineageId'],minRouteLength=r['minRouteLength'],maxRouteLength=r['maxRouteLength'],supervisedEligible=r['supervisedEligible'],quarantineReason=r['quarantineReason'],rawLabels={'completion':r['completionLabel'],'totalLength':r['bestObservedTotalLengthCells'],'remainingLength':r['bestObservedRemainingLengthCells']},rawLabelMasks={'completion':r['completionMask'],'length':r['lengthLabelMask']},lossMasks=masks)
    return g

def main():
    if (OUTPUT/'manifest.json').exists():raise ValueError('output-exists')
    verify(SOURCE);verify(HISTORY)
    rows=read_jsonl(SOURCE/'samples.jsonl');history={r['sampleId']:r for r in read_jsonl(HISTORY/'overlap-records.jsonl')}
    if set(history)!={r['sampleId'] for r in rows}:raise ValueError('history-ID-mismatch')
    graphs=[];owners={}
    for r in rows:
        if r['split'] not in ('train','validation'):raise ValueError('test-closed')
        if r['supervisedEligible']:
            for k in ['taskFamilyId','prefixLineageId']:
                token=(k,r[k])
                if owners.setdefault(token,r['split'])!=r['split']:raise ValueError('qualified-split-leakage')
        g=encode_range(r);g['historicalShapeOverlap']=history[r['sampleId']]['historicalShapeOverlap'];graphs.append(g)
    exact=[g for g in graphs if g['split']=='train' and g['lossMasks']['length']]
    norm={'fitSplit':'train','sampleIds':[g['sampleId'] for g in exact]}
    for k in ['totalLength','remainingLength']:
        values=torch.tensor([g['rawLabels'][k] for g in exact],dtype=torch.float64)
        if not len(values):raise ValueError('no-exact-train-labels')
        norm[k]={'mean':float(values.mean()),'std':max(float(values.std(unbiased=False)),1e-6)}
    for g in graphs:
        g['normalizedLengthLabels']={k:(g['rawLabels'][k]-norm[k]['mean'])/norm[k]['std'] if g['lossMasks']['length'] else None for k in ['totalLength','remainingLength']}
        finite(g)
    OUTPUT.mkdir(parents=True,exist_ok=True);write_jsonl(OUTPUT/'graphs.jsonl',graphs);write_json(OUTPUT/'normalization.json',norm)
    set_seed(20261009);model=IdealMotionGNN(21,4,16,hidden=16,layers=1);batch=next(iter(make_loader(OUTPUT,'train',16,20261009,True)))
    pred=model(batch);loss=masked_loss(pred,batch.records);loss.backward()
    if not torch.isfinite(loss) or not torch.isfinite(pred).all() or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise ValueError('smoke-nonfinite')
    reject=[g for g in graphs if not g['supervisedEligible']];dummy=torch.randn(len(reject),3,requires_grad=True);zero=masked_loss(dummy,reject);zero.backward()
    if float(zero.detach())!=0 or not torch.equal(dummy.grad,torch.zeros_like(dummy)):raise ValueError('quarantine-loss-leak')
    smoke={'batchSize':16,'outputShape':list(pred.shape),'loss':float(loss.detach()),'finiteGradient':True,'quarantineZeroGradient':True,'optimizerSteps':0,'weightsSaved':False}
    report={'graphs':len(graphs),'qualifiedCounts':{s:sum(g['split']==s and g['supervisedEligible'] for g in graphs) for s in ['train','validation']},'exactCounts':{s:sum(g['split']==s and g['lossMasks']['length'] for g in graphs) for s in ['train','validation']},'nodeDim':21,'edgeDim':4,'globalDim':16,'quarantined':len(reject),'normalizationTrainSamples':len(exact),'graphInterfaceReady':True,'testLabelsRead':False,'trainingStarted':False,'formalTrainingEligible':False}
    write_json(OUTPUT/'quality-report.json',report);write_json(OUTPUT/'smoke-report.json',smoke)
    write_json(OUTPUT/'feature-schema.json',{'version':'ideal-range-graph-v1','dimensions':[21,4,16],'globalRangeIndexes':{'maximumRouteLength':4,'minimumRouteLength':13,'allowedLengthSpan':14,'requiredRemainingToMinimum':15},'divisors':{'length':12},'nodePositionDivisor':14,'inputExcludes':['labels','witness','DFS-results','historicalOverlap'],'lossMask':'supervisedEligible AND rawMask','existingTargetSlotsMean':'upper-bound-not-exact-target','heads':['completionLogit','normalizedTotalLength','normalizedRemainingLength']})
    dependencies=['ml/prepare_ideal_range_graph.py','ml/prepare_ideal_length_graph_v2.py','ml/train_ideal_prefix_feasibility.py','ml/train_ideal_prefix_gnn.py','ml/ideal_motion_graph_v1.py']
    write_json(OUTPUT/'manifest.json',{'sourceManifestSha256':sha256_file(SOURCE/'manifest.json'),'historyManifestSha256':sha256_file(HISTORY/'manifest.json'),'codeHashes':{f:sha256_file(ROOT/f) for f in dependencies},'files':{f.name:sha256_file(f) for f in OUTPUT.iterdir() if f.is_file()}})
    print(json.dumps({'quality':report,'smoke':smoke},indent=2))

if __name__=='__main__':main()
