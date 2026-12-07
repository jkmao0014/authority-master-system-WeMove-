"""Six fixed final-step runs; no validation-based checkpoint selection."""
import hashlib
import random
import time
import torch
import controlled_prefix_rank_v2 as data
import physical_prefix_rank_v1 as rank
from train_physical_prefix_rank_v1 import baselines
from physical_prefix_data_v1 import canonical

def train(kind,seed,cache,out):
    random.seed(seed);torch.manual_seed(seed)
    net=rank.model(kind,cache['vocabulary'],len(cache['fitGraphs'][0]['mlp']))
    optimizer=torch.optim.Adam(net.parameters(),lr=data.SPEC['learningRate'])
    lookup={g['actionId']:g for g in cache['fitGraphs']};digest=hashlib.sha256();history=[];started=time.monotonic()
    for step,pairs in enumerate(data.schedule(cache['fitGroups'],seed),1):
        ids=sorted({a for p in pairs for a in p});index={a:i for i,a in enumerate(ids)}
        digest.update((canonical(pairs)+'\n').encode());net.train();optimizer.zero_grad(set_to_none=True)
        scores=net(rank.collate([lookup[a] for a in ids]))
        loss=rank.preference_loss(scores,[(index[a],index[b]) for a,b in pairs])
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),data.SPEC['clip']);optimizer.step()
        if step%100==0:
            row=dict(step=step,trainBatchLoss=float(loss.detach()));history.append(row)
            print(canonical(dict(kind=kind,seed=seed,**row)),flush=True)
    assert step==data.SPEC['steps']
    folder=out/kind/str(seed);folder.mkdir(parents=True,exist_ok=False)
    ck=dict(state_dict=net.state_dict(),kind=kind,seed=seed,vocabulary=cache['vocabulary'],normalizer=cache['normalizer'],
            mlpDim=len(cache['fitGraphs'][0]['mlp']),spec=data.SPEC,selectedStep=step)
    torch.save(ck,folder/'model.pt')
    predictions={role:rank.predict(net,cache[role+'Graphs']) for role in ('fit','internal')}
    loaded=torch.load(folder/'model.pt',weights_only=True)
    reload=rank.model(kind,loaded['vocabulary'],loaded['mlpDim']);reload.load_state_dict(loaded['state_dict'])
    assert rank.predict(reload,cache['internalGraphs'])==predictions['internal']
    record=dict(kind=kind,seed=seed,steps=step,selectedStep=step,internalUsedForCheckpoint=False,
        scheduleSHA256=digest.hexdigest(),parameters=sum(p.numel() for p in net.parameters()),
        wallSeconds=time.monotonic()-started,reloadMatches=True)
    data.write(folder/'history.json',history);data.write(folder/'report.json',record)
    for role,ps in predictions.items():data.write(folder/(role+'-scores.json'),ps)
    return predictions,record

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=dict(spec=data.SPEC,pins=data.source_pins(),torchVersion=str(torch.__version__),frozenBeforeOptimizer=True,
        trainingAdmission=dict(scope='controlled research pilot only',strictSlots=True,combinedSourceClosurePassed=True,
            productionPromotion=False),dataDirectory=str(data.DATA))
    data.verify(protocol['pins']);raw=(canonical(protocol)+'\n').encode()
    out=data.ROOT/'ml/experiments/controlled-prefix-ranking/v2'/hashlib.sha256(raw).hexdigest()
    out.mkdir(parents=True,exist_ok=False);(out/'protocol.json').write_bytes(raw)
    data.write(out/'claim.json',dict(state='preparing',maximumOptimizerSteps=3600,platformModelChanged=False))
    print('Frozen experiment: '+str(out),flush=True)
    fit,dev,cache=data.prepare();baseline,prior=baselines(fit,dev);old=data.original_scores(fit,dev)
    for role in ('fit','internal'):baseline[role]['original-gnn-ensemble']=old[role]
    torch.save(cache,out/'tensors.pt');data.write(out/'baselines.json',baseline);data.write(out/'baseline-prior.json',prior)
    data.write(out/'vocabulary.json',cache['vocabulary']);data.write(out/'normalizer.json',cache['normalizer'])
    data.write(out/'input-freeze.json',dict(files={f:data.sha(out/f) for f in ('tensors.pt','baselines.json','baseline-prior.json','vocabulary.json','normalizer.json')},optimizerSteps=0))
    members={};runs=[]
    for kind in data.SPEC['models']:
        members[kind]=[]
        for seed in data.SPEC['seeds']:
            ps,record=train(kind,seed,cache,out);members[kind].append(ps);runs.append(record)
            for role in ('fit','internal'):record[role+'Metrics']=data.metrics(ps[role],cache[role+'Groups'],cache[role+'Targets'])['overall']
    for seed in data.SPEC['seeds']:assert len({r['scheduleSHA256'] for r in runs if r['seed']==seed})==1
    data.write(out/'checkpoint-freeze.json',dict(files={str(f.relative_to(out)).replace('\\','/'):data.sha(f) for f in out.rglob('model.pt')},runs=len(runs)))
    report=dict(spec=data.SPEC,runs=runs,actualOptimizerSteps=sum(r['steps'] for r in runs),roles={},physicsRuns=0,
        independentAcceptance=False,platformModelChanged=False,internalUsedForCheckpoint=False)
    for role in ('fit','internal'):
        methods={**baseline[role],**{k+'-ensemble':rank.ensemble([m[role] for m in members[k]]) for k in data.SPEC['models']}}
        report['roles'][role]={name:data.metrics(ps,cache[role+'Groups'],cache[role+'Targets']) for name,ps in methods.items()}
        for name,ps in methods.items():data.write(out/(role+'-'+name+'-scores.json'),ps)
    data.write(out/'report.json',report);data.verify(protocol['pins'])
    data.write(out/'claim.json',dict(state='trained-awaiting-replay-audit',actualOptimizerSteps=3600,runs=6,platformModelChanged=False))
    data.write(out/'delivery-manifest.json',dict(files={str(f.relative_to(out)).replace('\\','/'):data.sha(f) for f in out.rglob('*') if f.is_file() and f.name!='delivery-manifest.json'}))
    print(canonical(dict(directory=str(out),internal={k:m['overall'] for k,m in report['roles']['internal'].items()})),flush=True)

if __name__=='__main__':main()
