"""Convert frozen range v2 labels; CPU interface smoke, zero optimizer updates."""
from pathlib import Path
import json
import torch
from prepare_ideal_range_graph import encode_range
from prepare_ideal_length_graph_v2 import verify,finite,make_loader,masked_loss,LengthDataset
from ideal_motion_graph_v1 import read_json,read_jsonl,write_json,write_jsonl,sha256_file,IdealMotionGNN,set_seed
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'ml/data/phase6-ideal-range-generated/v2'
QUALITY=ROOT/'ml/data/phase6-ideal-range-quality/v2'
OUTPUT=ROOT/'ml/data/phase6-ideal-range-graph/v2'

def main():
    if OUTPUT.exists():raise ValueError('output-exists')
    verify(SOURCE);verify(QUALITY)
    qm=read_json(QUALITY/'manifest.json');q=read_json(QUALITY/'quality-report.json')
    if qm['sourceManifestHash']!=sha256_file(SOURCE/'manifest.json') or not q['developmentGraphConversionReady'] or q['completedTasks']!=36:raise ValueError('quality-context-mismatch')
    rows=read_jsonl(SOURCE/'samples.jsonl');graphs=[];owners={}
    if len(rows)!=3600 or len({r['sampleId'] for r in rows})!=3600:raise ValueError('sample-count-or-duplicate')
    for r in rows:
        if r['split'] not in ['train','validation']:raise ValueError('test-closed')
        if r['supervisedEligible']:
            for key in ['taskFamilyId','prefixLineageId']:
                token=(key,r[key])
                if owners.setdefault(token,r['split'])!=r['split']:raise ValueError('qualified-lineage-leakage')
        g=encode_range(r)
        if g['lossMasks']!=r['lossMasks']:raise ValueError('source-mask-mismatch')
        g.update(quarantineReasons=r['quarantineReasons'],formalTrainingEligible=False,labelSource='verified-static-port-range-DFS',historicalShapeOverlap=None,historicalAuditStatus='full-historical-overlap-not-audited; v1-validation-lineages-protected-at-source')
        if len(g['nodeFeatures'])!=len(r['nodes']) or any(len(x)!=21 for x in g['nodeFeatures']) or any(len(x)!=4 for x in g['edgeFeatures']) or len(g['globalFeatures'])!=16:raise ValueError('feature-dimension-mismatch')
        graphs.append(g)
    exact=[g for g in graphs if g['split']=='train' and g['lossMasks']['length']]
    if len(exact)!=473:raise ValueError('exact-train-count-mismatch')
    norm={'fitSplit':'train','sampleIds':[g['sampleId'] for g in exact]}
    for key in ['totalLength','remainingLength']:
        values=torch.tensor([g['rawLabels'][key] for g in exact],dtype=torch.float64)
        norm[key]={'mean':float(values.mean()),'std':max(float(values.std(unbiased=False)),1e-6)}
    for g in graphs:
        g['normalizedLengthLabels']={k:(g['rawLabels'][k]-norm[k]['mean'])/norm[k]['std'] if g['lossMasks']['length'] else None for k in ['totalLength','remainingLength']};finite(g)
    OUTPUT.mkdir(parents=True);write_jsonl(OUTPUT/'graphs.jsonl',graphs);write_json(OUTPUT/'normalization.json',norm)
    set_seed(20261019);model=IdealMotionGNN(21,4,16,hidden=16,layers=1)
    batch=next(iter(make_loader(OUTPUT,'train',16,20261019,True)));before=[p.detach().clone() for p in model.parameters()]
    pred=model(batch);loss=masked_loss(pred,batch.records);loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(pred).all() or not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):raise ValueError('nonfinite-smoke')
    if any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):raise ValueError('unexpected-weight-update')
    rejected=[g for g in graphs if not g['supervisedEligible']];dummy=torch.randn(len(rejected),3,requires_grad=True);zero=masked_loss(dummy,rejected);zero.backward()
    if float(zero.detach())!=0 or not torch.equal(dummy.grad,torch.zeros_like(dummy)):raise ValueError('quarantine-gradient-leak')
    vbatch=next(iter(make_loader(OUTPUT,'validation',16,20261019,False)))
    smoke={'batchSize':16,'outputShape':list(pred.shape),'loss':float(loss.detach()),'finiteGradient':True,'quarantineZeroGradient':True,'validationBatchSize':len(vbatch.records),'optimizerSteps':0,'weightsUnchanged':True,'weightsSaved':False}
    report={'graphs':3600,'qualifiedCounts':{s:len(LengthDataset(OUTPUT,s)) for s in ['train','validation']},'exactCounts':{s:sum(g['split']==s and g['lossMasks']['length'] for g in graphs) for s in ['train','validation']},'nodeDim':21,'edgeDim':4,'globalDim':16,'quarantined':len(rejected),'normalizationTrainSamples':473,'qualifiedLineageLeakage':False,'graphInterfaceReady':True,'testLabelsRead':False,'trainingStarted':False,'formalTrainingEligible':False,'fullHistoricalOverlapAudited':False}
    schema=read_json(ROOT/'ml/data/phase6-ideal-range-graph/v1/feature-schema.json');schema.update(version='ideal-range-graph-v2',encodingCompatibleWith='ideal-range-graph-v1',normalization='new v2 exact-qualified-train-only; not interchangeable with v1 normalization')
    write_json(OUTPUT/'feature-schema.json',schema);write_json(OUTPUT/'quality-report.json',report);write_json(OUTPUT/'smoke-report.json',smoke)
    files=['ml/prepare_ideal_range_graph_v2.py','ml/prepare_ideal_range_graph.py','ml/prepare_ideal_length_graph_v2.py','ml/train_ideal_prefix_feasibility.py','ml/train_ideal_prefix_gnn.py','ml/ideal_motion_graph_v1.py']
    write_json(OUTPUT/'manifest.json',{'sourceManifestHash':sha256_file(SOURCE/'manifest.json'),'qualityManifestHash':sha256_file(QUALITY/'manifest.json'),'codeHashes':{f:sha256_file(ROOT/f) for f in files},'files':{p.name:sha256_file(p) for p in OUTPUT.iterdir() if p.is_file()}})
    print(json.dumps({'quality':report,'smoke':smoke},indent=2))
if __name__=='__main__':main()
