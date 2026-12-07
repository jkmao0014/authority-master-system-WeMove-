"""Fixed six-run ordinal GNN/MLP pilot; no unknown branch negatives or physics."""
import copy
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
import torch
from physical_prefix_data_v1 import graph_from_decision,canonical
import physical_prefix_rank_v1 as rank

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'output/physical-prefix/v1/580bab7eae58007ff72735dac91f0a9404f94d3fb378ccef832bbe596a882ec3'
SPEC=dict(version='physical-prefix-ranking-pilot-v1',seeds=[20261101,20261102,20261103],steps=1200,batchStates=16,
    learningRate=.001,clip=1.,validationEvery=100,threads=1,device='cpu',maximumRuns=6,maximumOptimizerSteps=7200,retries=0,
    models=['gnn','mlp'],gnn='two relation-aware mean message rounds, hidden32, model8/relation4 embeddings, candidate and graph mean readout',
    mlp='normalized node mean/max/candidate, global context, model histogram and candidate model; no connectivity; parameter count reported, not matched',
    loss='mean softplus(-(preferred score - other score)); one observed-success preference sampled per uniformly cycled state',
    primary='equal three-seed ensemble; no best seed selection',checkpoint='minimum internal state-macro pair logistic loss every100 steps, earliest tie',
    sampling='same shuffled full state cycles and seed+617 generator across GNN and MLP; one uniform preference pair per state draw',
    normalization='unique actions of fit ranking states only; no internal data fitted',
    cohort='827 fit and328 internal states with >0.05s recorded successful continuation preferences; all recorded actions cached',
    scoreMeaning='uncalibrated action preference score, not probability or seconds',
    evaluation='primary: only actions with observed success suffix, conditional recorded-set best/gap; all-observed witness availability secondary',
    ties='expected uniform choice among scores equal within1e-9; not lucky actionId tie breaks',
    baselines=['random-uniform-exact','next-channel-endpoint-length','fit-model-preference','non-graph-mlp'],
    unknowns='no fabricated dead-end, class or time targets; rank only supplied successful-continuation preferences',
    sourceIsReusedDevelopment=True,sealed95Opened=False,external116Opened=False,prospectiveLabelsOpened=False,
    physicsRuns=0,frontendReplacement=False)


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def lines(p):
    with Path(p).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)


def pins():
    completion=read(DATA/'completion.json');audit=read(DATA/'audit.json')
    if completion['state']!='complete' or not audit['passed']:raise ValueError('parent audit incomplete')
    p=read(DATA/'protocol.json');result=p['protectedPins'].copy()
    result.update({str((DATA/f).relative_to(ROOT)).replace('\\','/'):h for f,h in read(DATA/'review-manifest.json')['files'].items()})
    result[str((DATA/'review-manifest.json').relative_to(ROOT)).replace('\\','/')]=sha(DATA/'review-manifest.json')
    for f in ('ml/physical_prefix_rank_v1.py','ml/train_physical_prefix_rank_v1.py','ml/audit_physical_prefix_rank_v1.py','tests/physical_prefix_rank_v1_test.py'):
        result[f]=sha(ROOT/f)
    return result


def verify(files):
    for f,h in files.items():
        if sha(ROOT/f)!=h:raise ValueError('frozen file drift '+f)


def load_role(role):
    groups=[g for g in lines(DATA/(role+'.policies.labels.jsonl')) if g['pairMask']]
    state_ids={g['stateId'] for g in groups};action_ids={a for g in groups for a in g['observedActionIds']}
    states={s['stateId']:s for s in lines(DATA/(role+'.states.inputs.jsonl')) if s['stateId'] in state_ids}
    actions={a['actionId']:a for a in lines(DATA/(role+'.actions.inputs.jsonl')) if a['actionId'] in action_ids}
    targets={y['actionId']:y for y in lines(DATA/(role+'.actions.labels.jsonl')) if y['actionId'] in action_ids}
    for g in groups:
        s=states[g['stateId']];g.update(componentIds=s['componentIds'],prefixVisits=len(s['input']['visits']),workspaceLayers=s['input']['task']['workspace']['layers'])
    raw={a:graph_from_decision(states[x['stateId']]['input'],x['input']) for a,x in sorted(actions.items())}
    return dict(groups=groups,raw=raw,targets=targets,actions=actions)


def batch_schedule(groups,seed):
    gen=torch.Generator().manual_seed(seed+617);order=[];cursor=0
    for step in range(SPEC['steps']):
        ids=[]
        while len(ids)<SPEC['batchStates']:
            if cursor==len(order):order=torch.randperm(len(groups),generator=gen).tolist();cursor=0
            n=min(SPEC['batchStates']-len(ids),len(order)-cursor);ids+=order[cursor:cursor+n];cursor+=n
        pairs=[]
        for i in ids:
            pool=groups[i]['successfulObservedPreferences'];pairs.append(pool[int(torch.randint(len(pool),(1,),generator=gen))])
        yield pairs


def baselines(fit,dev):
    wins=defaultdict(float);losses=defaultdict(float)
    for g in fit['groups']:
        pairs=g['successfulObservedPreferences']
        for a,b in pairs:
            wins[fit['actions'][a]['input']['visit']['modelName']]+=1/len(pairs)
            losses[fit['actions'][b]['input']['visit']['modelName']]+=1/len(pairs)
    prior={m:math_log((wins[m]+.5)/(losses[m]+.5)) for m in set(wins)|set(losses)}
    result={}
    for role,d in [('fit',fit),('internal',dev)]:
        length={}
        for a,x in d['actions'].items():
            v=x['input']['visit'];p,q=v['input'],v['output']
            length[a]=sum((q[k]-p[k])**2 for k in ('x','y','z'))**.5 if q else 0.
        result[role]={'random-uniform-exact':{a:0. for a in d['actions']},'next-channel-endpoint-length':length,
            'fit-model-preference':{a:prior.get(x['input']['visit']['modelName'],0.) for a,x in d['actions'].items()}}
    return result,dict(modelLogPreference=prior,fitOnly=True,stateBalancedCounts=True)


def math_log(x):
    import math
    return math.log(x)


def train(kind,seed,cache,out):
    random.seed(seed);torch.manual_seed(seed)
    net=rank.model(kind,cache['vocabulary'],len(cache['fitGraphs'][0]['mlp']));opt=torch.optim.Adam(net.parameters(),lr=SPEC['learningRate'])
    graphs={g['actionId']:g for g in cache['fitGraphs']};best=float('inf');saved=None;history=[];digest=hashlib.sha256();started=time.monotonic()
    for step,pairs in enumerate(batch_schedule(cache['fitGroups'],seed),1):
        ids=sorted({a for pair in pairs for a in pair});where={a:i for i,a in enumerate(ids)}
        digest.update((canonical(pairs)+'\n').encode());net.train();opt.zero_grad(set_to_none=True)
        values=net(rank.collate([graphs[a] for a in ids]));loss=rank.preference_loss(values,[(where[a],where[b]) for a,b in pairs])
        if not torch.isfinite(loss):raise ValueError('nonfinite objective')
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),SPEC['clip']);opt.step()
        if step%100==0:
            predictions=rank.predict(net,cache['internalGraphs']);m=rank.metrics(predictions,cache['internalGroups'],cache['internalTargets'])['overall']
            history.append(dict(step=step,trainBatchLoss=float(loss.detach()),internal=m))
            if m['pairLogLoss']<best:best=m['pairLogLoss'];saved=copy.deepcopy(net.state_dict());selected=step
            print(json.dumps(dict(kind=kind,seed=seed,step=step,pairAccuracy=m['pairAccuracy'],logLoss=m['pairLogLoss'],elapsed_s=time.monotonic()-started)),flush=True)
    net.load_state_dict(saved);folder=out/kind/str(seed);folder.mkdir(parents=True,exist_ok=False)
    ck=dict(state_dict=saved,kind=kind,seed=seed,vocabulary=cache['vocabulary'],normalizer=cache['normalizer'],spec=SPEC,mlpDim=len(cache['fitGraphs'][0]['mlp']))
    torch.save(ck,folder/'model.pt');pred={role:rank.predict(net,cache[role+'Graphs']) for role in ('fit','internal')}
    loaded=torch.load(folder/'model.pt',weights_only=True);reload=rank.model(kind,loaded['vocabulary'],loaded['mlpDim']);reload.load_state_dict(loaded['state_dict'])
    if rank.predict(reload,cache['internalGraphs'])!=pred['internal']:raise ValueError('checkpoint reload')
    record=dict(kind=kind,seed=seed,steps=1200,selectedStep=selected,criterion=best,scheduleSHA256=digest.hexdigest(),
        parameters=sum(p.numel() for p in net.parameters()),reloadMatches=True,wallSeconds=time.monotonic()-started)
    write(folder/'history.json',history);write(folder/'report.json',record)
    for role,ps in pred.items():write(folder/(role+'-scores.json'),ps)
    return pred,record


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=dict(spec=SPEC,pins=pins(),dataset=str(DATA),torchVersion=str(torch.__version__),frozenBeforeOptimizer=True)
    verify(protocol['pins']);raw=(canonical(protocol)+'\n').encode();context=hashlib.sha256(raw).hexdigest()
    out=ROOT/'ml/experiments/prefix-ranking/v1'/context;out.mkdir(parents=True,exist_ok=False);(out/'protocol.json').write_bytes(raw)
    write(out/'claim.json',dict(state='preparing',maximumOptimizerSteps=7200));print('Frozen experiment: '+str(out),flush=True)
    fit=load_role('fit');dev=load_role('internal-development')
    vocab=dict(model=['UNK']+sorted({m for g in fit['raw'].values() for m in g['nodeModels']}),edge=['UNK']+sorted({e for g in fit['raw'].values() for e in g['edgeTypes']}))
    fg=[rank.tensor_graph(g,a,vocab) for a,g in fit['raw'].items()];dg=[rank.tensor_graph(g,a,vocab) for a,g in dev['raw'].items()]
    normalizer=rank.normalize_graphs(fg,dg,vocab)
    baseline,prior=baselines(fit,dev)
    cache=dict(vocabulary=vocab,normalizer=normalizer,fitGraphs=fg,internalGraphs=dg,
        fitGroups=fit['groups'],internalGroups=dev['groups'],fitTargets=fit['targets'],internalTargets=dev['targets'])
    torch.save(cache,out/'tensors.pt');write(out/'vocabulary.json',vocab);write(out/'normalizer.json',normalizer);write(out/'baseline-prior.json',prior)
    write(out/'input-freeze.json',dict(files={f:sha(out/f) for f in ('tensors.pt','vocabulary.json','normalizer.json','baseline-prior.json')},optimizerSteps=0))
    print('Prepared graphs: '+str(len(fg))+' fit, '+str(len(dg))+' internal',flush=True)
    members={};runs=[]
    for kind in SPEC['models']:
        members[kind]=[]
        for seed in SPEC['seeds']:
            ps,r=train(kind,seed,cache,out);members[kind].append(ps);runs.append(r)
    for seed in SPEC['seeds']:
        if len({r['scheduleSHA256'] for r in runs if r['seed']==seed})!=1:raise ValueError('paired schedule drift')
    write(out/'checkpoint-freeze.json',dict(files={str(f.relative_to(out)).replace('\\','/'):sha(f) for f in out.rglob('model.pt')},runs=6))
    report=dict(context=context,spec=SPEC,runs=runs,actualOptimizerSteps=7200,roles={},independentAcceptance=False)
    for role in ('fit','internal'):
        methods={**baseline[role],**{kind+'-ensemble':rank.ensemble([m[role] for m in members[kind]]) for kind in SPEC['models']}}
        report['roles'][role]={name:rank.metrics(ps,cache[role+'Groups'],cache[role+'Targets']) for name,ps in methods.items()}
        for name,ps in methods.items():write(out/(role+'-'+name+'-scores.json'),ps)
    for r,m in zip(runs,[m for kind in SPEC['models'] for m in members[kind]]):
        r['internalMetrics']=rank.metrics(m['internal'],cache['internalGroups'],cache['internalTargets'])['overall']
        r['fitMetrics']=rank.metrics(m['fit'],cache['fitGroups'],cache['fitTargets'])['overall']
    write(out/'report.json',report);verify(protocol['pins'])
    write(out/'claim.json',dict(state='trained-awaiting-replay-audit',actualOptimizerSteps=7200,runs=6))
    write(out/'delivery-manifest.json',dict(files={str(f.relative_to(out)).replace('\\','/'):sha(f) for f in out.rglob('*') if f.is_file() and f.name!='delivery-manifest.json'}))
    print(json.dumps(dict(directory=str(out),internal={n:r['overall'] for n,r in report['roles']['internal'].items()})),flush=True)


if __name__=='__main__':main()
