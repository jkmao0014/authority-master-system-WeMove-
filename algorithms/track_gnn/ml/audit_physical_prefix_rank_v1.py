"""Independent-process replay of inputs, six saved checkpoints and all metrics."""
import argparse
import hashlib
from pathlib import Path
import torch
import physical_prefix_rank_v1 as rank
import train_physical_prefix_rank_v1 as train
from physical_prefix_data_v1 import canonical


def same(a,b,path='root'):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or not torch.equal(a,b):raise ValueError('tensor drift '+path)
    elif isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):raise ValueError('keys drift '+path)
        for k in a:same(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError('length drift '+path)
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+'/'+str(i))
    elif a!=b:raise ValueError('value drift '+path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();out=args.directory.resolve()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=train.read(out/'protocol.json');report=train.read(out/'report.json')
    if train.sha(out/'protocol.json')!=out.name:raise ValueError('protocol identity')
    same(protocol['spec'],train.SPEC);same(report['spec'],train.SPEC);train.verify(protocol['pins'])
    same(protocol['pins'],train.pins())
    for manifest in ('delivery-manifest.json','input-freeze.json','checkpoint-freeze.json'):
        for f,h in train.read(out/manifest)['files'].items():
            if train.sha(out/f)!=h:raise ValueError('artifact drift '+f)
    cache=torch.load(out/'tensors.pt',weights_only=True)
    fit=train.load_role('fit');dev=train.load_role('internal-development')
    vocab=dict(model=['UNK']+sorted({m for g in fit['raw'].values() for m in g['nodeModels']}),
        edge=['UNK']+sorted({e for g in fit['raw'].values() for e in g['edgeTypes']}))
    fg=[rank.tensor_graph(g,a,vocab) for a,g in fit['raw'].items()];dg=[rank.tensor_graph(g,a,vocab) for a,g in dev['raw'].items()]
    normalizer=rank.normalize_graphs(fg,dg,vocab)
    rebuilt=dict(vocabulary=vocab,normalizer=normalizer,fitGraphs=fg,internalGraphs=dg,
        fitGroups=fit['groups'],internalGroups=dev['groups'],fitTargets=fit['targets'],internalTargets=dev['targets'])
    same(cache,rebuilt);same(normalizer,train.read(out/'normalizer.json'));same(vocab,train.read(out/'vocabulary.json'))
    baseline,prior=train.baselines(fit,dev);same(prior,train.read(out/'baseline-prior.json'))
    counts={}
    for role,states,actions,pairs in [('fit',827,1954,1240),('internal',328,789,557)]:
        gs=cache[role+'Groups'];ys=cache[role+'Targets']
        got=(len(gs),len(cache[role+'Graphs']),sum(len(g['successfulObservedPreferences']) for g in gs))
        if got!=(states,actions,pairs):raise ValueError('cohort drift '+role)
        for g in gs:
            for a,b in g['successfulObservedPreferences']:
                if not ys[a]['witnessMask'] or not ys[b]['witnessMask']:raise ValueError('unknown preference')
                if ys[a]['bestObservedFullRouteTime_s']-ys[b]['bestObservedFullRouteTime_s']<=.05:raise ValueError('preference direction')
        counts[role]=dict(states=states,actions=actions,pairs=pairs)
    if set(g['stateId'] for g in cache['fitGroups'])&set(g['stateId'] for g in cache['internalGroups']):raise ValueError('state overlap')
    if set(fit['raw'])&set(dev['raw']):raise ValueError('action overlap')
    if {c for g in fit['groups'] for c in g['componentIds']}&{c for g in dev['groups'] for c in g['componentIds']}:raise ValueError('component overlap')
    members={k:[] for k in train.SPEC['models']};runs=report['runs']
    if len(runs)!=6 or report['actualOptimizerSteps']!=7200:raise ValueError('budget drift')
    expected={(k,s) for k in train.SPEC['models'] for s in train.SPEC['seeds']}
    if {(r['kind'],r['seed']) for r in runs}!=expected:raise ValueError('run identities')
    for record in runs:
        kind,seed=record['kind'],record['seed'];folder=out/kind/str(seed)
        base={k:v for k,v in record.items() if k not in ('fitMetrics','internalMetrics')};same(base,train.read(folder/'report.json'))
        history=train.read(folder/'history.json')
        if [h['step'] for h in history]!=list(range(100,1201,100)):raise ValueError('history budget')
        selected=min(history,key=lambda h:h['internal']['pairLogLoss'])
        same(selected['step'],record['selectedStep']);same(selected['internal']['pairLogLoss'],record['criterion'])
        digest=hashlib.sha256()
        for pairs in train.batch_schedule(cache['fitGroups'],seed):digest.update((canonical(pairs)+'\n').encode())
        same(digest.hexdigest(),record['scheduleSHA256'])
        ck=torch.load(folder/'model.pt',weights_only=True)
        same(ck['normalizer'],normalizer);same(ck['vocabulary'],vocab);same(ck['spec'],train.SPEC)
        same(ck['kind'],kind);same(ck['seed'],seed)
        net=rank.model(kind,vocab,ck['mlpDim']);net.load_state_dict(ck['state_dict'])
        same(sum(p.numel() for p in net.parameters()),record['parameters'])
        scores={}
        for role in ('fit','internal'):
            scores[role]=rank.predict(net,cache[role+'Graphs']);same(scores[role],train.read(folder/(role+'-scores.json')))
            measured=rank.metrics(scores[role],cache[role+'Groups'],cache[role+'Targets'])['overall']
            same(measured,record[role+'Metrics'])
            if role=='internal':same(measured,selected['internal'])
        members[kind].append(scores)
    for seed in train.SPEC['seeds']:
        if len({r['scheduleSHA256'] for r in runs if r['seed']==seed})!=1:raise ValueError('unpaired schedules')
    for role in ('fit','internal'):
        methods={**baseline[role],**{k+'-ensemble':rank.ensemble([m[role] for m in members[k]]) for k in train.SPEC['models']}}
        for name,ps in methods.items():
            same(ps,train.read(out/(role+'-'+name+'-scores.json')))
            same(rank.metrics(ps,cache[role+'Groups'],cache[role+'Targets']),report['roles'][role][name])
    train.verify(protocol['pins'])
    result=dict(passed=True,cohort=counts,runsReplayed=6,graphsRebuilt=len(fg)+len(dg),
        optimizerStepsInReportedRuns=7200,auditOptimizerSteps=0,physicsRuns=0,metricsReplayed=True,
        parentAndSourcePins=len(protocol['pins']),primaryIsConditionalRecordedSuccess=True,independentAcceptance=False)
    train.write(out/'audit.json',result);print(canonical(result),flush=True)


if __name__=='__main__':main()
