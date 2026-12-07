"""Rebuild all pilot graphs and replay checkpoints without optimization."""
import hashlib
import math
import sys
from pathlib import Path
import torch
import controlled_prefix_rank_v2 as data
import physical_prefix_rank_v1 as rank
from train_physical_prefix_rank_v1 import baselines
from audit_physical_prefix_rank_v1 import same
from physical_prefix_data_v1 import canonical

def manual_accuracy(scores,groups):
    per_state=[];micro=[]
    for g in groups:
        values=[]
        for preferred,other in g['successfulObservedPreferences']:
            delta=scores[preferred]-scores[other]
            values.append(.5 if abs(delta)<=1e-9 else int(delta>0))
        per_state.append(sum(values)/len(values));micro+=values
    return sum(per_state)/len(per_state),sum(micro)/len(micro)

def main():
    out=Path(sys.argv[1]).resolve();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=data.read(out/'protocol.json');report=data.read(out/'report.json')
    assert data.sha(out/'protocol.json')==out.name
    same(protocol['spec'],data.SPEC);same(report['spec'],data.SPEC);data.verify(protocol['pins']);same(protocol['pins'],data.source_pins())
    for name in ('input-freeze.json','checkpoint-freeze.json','delivery-manifest.json'):
        for f,h in data.read(out/name)['files'].items():assert data.sha(out/f)==h,f
    fit,dev,rebuilt=data.prepare();cache=torch.load(out/'tensors.pt',weights_only=True);same(cache,rebuilt)
    same(cache['normalizer'],data.read(out/'normalizer.json'));same(cache['vocabulary'],data.read(out/'vocabulary.json'))
    baseline,prior=baselines(fit,dev);old=data.original_scores(fit,dev)
    for role in ('fit','internal'):baseline[role]['original-gnn-ensemble']=old[role]
    same(baseline,data.read(out/'baselines.json'));same(prior,data.read(out/'baseline-prior.json'))
    runs=report['runs'];assert len(runs)==6 and report['actualOptimizerSteps']==3600 and not report['internalUsedForCheckpoint']
    assert {(r['kind'],r['seed']) for r in runs}=={(k,s) for k in data.SPEC['models'] for s in data.SPEC['seeds']}
    members={k:[] for k in data.SPEC['models']}
    for r in runs:
        folder=out/r['kind']/str(r['seed']);ck=torch.load(folder/'model.pt',weights_only=True)
        same(ck['spec'],data.SPEC);same(ck['normalizer'],cache['normalizer']);same(ck['vocabulary'],cache['vocabulary'])
        assert r['steps']==r['selectedStep']==ck['selectedStep']==600 and not r['internalUsedForCheckpoint']
        base={k:v for k,v in r.items() if k not in ('fitMetrics','internalMetrics')};same(base,data.read(folder/'report.json'))
        history=data.read(folder/'history.json');assert [h['step'] for h in history]==list(range(100,601,100))
        assert all(set(h)=={'step','trainBatchLoss'} for h in history)
        digest=hashlib.sha256()
        for pairs in data.schedule(cache['fitGroups'],r['seed']):digest.update((canonical(pairs)+'\n').encode())
        assert digest.hexdigest()==r['scheduleSHA256']
        net=rank.model(r['kind'],cache['vocabulary'],ck['mlpDim']);net.load_state_dict(ck['state_dict'])
        assert sum(p.numel() for p in net.parameters())==r['parameters']
        predictions={role:rank.predict(net,cache[role+'Graphs']) for role in ('fit','internal')}
        for role,ps in predictions.items():
            same(ps,data.read(folder/(role+'-scores.json')))
            same(data.metrics(ps,cache[role+'Groups'],cache[role+'Targets'])['overall'],r[role+'Metrics'])
        members[r['kind']].append(predictions)
    for seed in data.SPEC['seeds']:assert len({r['scheduleSHA256'] for r in runs if r['seed']==seed})==1
    for role in ('fit','internal'):
        methods={**baseline[role],**{k+'-ensemble':rank.ensemble([m[role] for m in members[k]]) for k in members}}
        for name,ps in methods.items():
            same(ps,data.read(out/(role+'-'+name+'-scores.json')))
            metrics=data.metrics(ps,cache[role+'Groups'],cache[role+'Targets']);same(metrics,report['roles'][role][name])
            macro,micro=manual_accuracy(ps,cache[role+'Groups'])
            assert math.isclose(macro,metrics['overall']['pairAccuracy'],abs_tol=1e-12)
            assert math.isclose(micro,metrics['overall']['pairMicroAccuracy'],abs_tol=1e-12)
    data.verify(protocol['pins'])
    result=dict(passed=True,runsReplayed=6,graphsRebuilt=len(cache['fitGraphs'])+len(cache['internalGraphs']),
        fitStates=24,fitPairs=46,internalStates=4,internalPairs=7,optimizerStepsInReportedRuns=3600,auditOptimizerSteps=0,
        allMetricsReplayed=True,manualPairAccuracyCrosscheck=True,sourcePins=len(protocol['pins']),
        internalUsedForCheckpoint=False,physicsRuns=0,platformModelChanged=False,independentAcceptance=False)
    data.write(out/'audit.json',result);print(canonical(result),flush=True)

if __name__=='__main__':main()
