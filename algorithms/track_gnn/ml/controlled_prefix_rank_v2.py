"""Fixed-cohort research retraining with a final-step checkpoint and frozen baseline."""
import copy
import hashlib
import json
from pathlib import Path
import torch
import physical_prefix_rank_v1 as rank
from physical_prefix_data_v1 import canonical, fingerprint, graph_from_decision

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'output/prefix-development-merge/v5/ccc7b9ab1a34907f8010671a1ed5fe0354205b0820c6a9b0e1679b9c7229bf8d'
PARENT=ROOT/'output/layer-gap-batch/v5/c4aab8d102b28e087a654609c91cbff5b83e8a967f376e7846ccae41cef5fc6c'
OLD=ROOT/'ml/experiments/prefix-ranking/v1/c185bf161adc61ae74d757ecbeb463cf98f1b4b7089c5cf347783fe0d8928ba2'
SPEC=dict(version='controlled-prefix-ranking-v2',seeds=[20261106,20261107,20261108],models=['gnn','mlp'],steps=600,
    batchStates=8,learningRate=.001,clip=1.,threads=1,device='cpu',maximumRuns=6,maximumOptimizerSteps=3600,
    checkpoint='fixed final step600; internal targets never used to select step, seed or hyperparameters',
    primary='equal three-seed raw-score ensemble, all seeds retained',retries=0,
    architecture='unchanged frozen v1 GNN and non-graph MLP; fit vocabulary determines embedding sizes',
    normalization='fit ranking actions only; original baseline uses its own frozen vocabulary and normalizer',
    cohort='strict four known physics slots per compared action;24 fit states46 pairs;4 internal states7 pairs',
    source='reused development with conditional successful-source sampling in v5; not independent acceptance',
    sampling='uniform shuffled state cycles; one uniform witnessed preference per state draw; paired GNN/MLP schedule',
    targets='conditional best witnessed successful full-route time preferences; unknowns never dead-end targets',
    baselines=['original-gnn-ensemble','random-uniform-exact','next-channel-endpoint-length','fit-model-preference'],
    comparisonLimit='same evaluated cohort; old model has different training data, normalization and optimizer budget; no causal data-only claim',
    physicsRuns=0,protectedLabelsOpened=False,independentAcceptance=False,platformModelChanged=False)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def verify(pins):
    for f,h in pins.items():
        if sha(ROOT/f)!=h:raise ValueError('frozen drift '+f)

def source_pins():
    assert read(PARENT/'completion.json')['state']=='complete'
    closure=read(PARENT/'combined-source-closure.json')
    assert closure['passed'] and len(closure['decisions'])==532 and not any(d['quarantined'] for d in closure['decisions'])
    assert read(DATA/'summary.json')['passed'] and read(OLD/'audit.json')['passed']
    assert sha(ROOT/'ml/merge_prefix_development_v5.py')==read(DATA/'protocol.json')['assemblerSHA256']
    result={**read(DATA/'protocol.json')['sourcePins'],**read(OLD/'protocol.json')['pins']}
    for directory in (DATA,PARENT):
        manifest=read(directory/'review-manifest.json')
        for f,h in manifest['files'].items():result[str((directory/f).resolve().relative_to(ROOT)).replace('\\','/')]=h
        result[str((directory/'review-manifest.json').relative_to(ROOT)).replace('\\','/')]=sha(directory/'review-manifest.json')
    for f,h in read(OLD/'checkpoint-freeze.json')['files'].items():result[str((OLD/f).relative_to(ROOT)).replace('\\','/')]=h
    for f in ('protocol.json','audit.json','normalizer.json','vocabulary.json'):
        result[str((OLD/f).relative_to(ROOT)).replace('\\','/')]=sha(OLD/f)
    for f in ('ml/controlled_prefix_rank_v2.py','ml/train_controlled_prefix_rank_v2.py','ml/audit_controlled_prefix_rank_v2.py',
              'ml/physical_prefix_rank_v1.py','ml/physical_prefix_data_v1.py','ml/train_physical_prefix_rank_v1.py','ml/merge_prefix_development_v5.py',
              'tests/controlled_prefix_rank_v2_test.py','tests/physical_prefix_rank_v1_test.py'):
        result[f]=sha(ROOT/f)
    return result

def load_role(role):
    groups=[g for g in lines(DATA/'balanced.policies.labels.jsonl') if g['role']==role and g['pairMask']]
    state_ids={g['stateId'] for g in groups};ids={a for g in groups for a in g['observedActionIds']}
    states={s['stateId']:s for s in lines(DATA/'states.inputs.jsonl') if s['stateId'] in state_ids}
    actions={a['actionId']:a for a in lines(DATA/'actions.inputs.jsonl') if a['actionId'] in ids}
    targets={y['actionId']:y for y in lines(DATA/'actions.labels.jsonl') if y['actionId'] in ids}
    for sid,s in states.items():assert fingerprint(s['input'])==sid and s['role']==role
    for g in groups:
        assert g['componentIds']==states[g['stateId']]['componentIds']
        for a in g['observedActionIds']:
            y=targets[a];assert y['role']==role and actions[a]['role']==role and len(y['candidateIds'])==4
            assert y['nonterminalDeadEndLabel'] is None and not y['nonterminalTimeRegressionMask']
        for a,b in g['successfulObservedPreferences']:
            assert targets[a]['witnessMask'] and targets[b]['witnessMask']
            assert targets[a]['bestObservedFullRouteTime_s']-targets[b]['bestObservedFullRouteTime_s']>.05
    raw={a:graph_from_decision(states[x['stateId']]['input'],x['input']) for a,x in sorted(actions.items())}
    return dict(groups=groups,raw=raw,targets=targets,actions=actions)

def prepare():
    fit,dev=load_role('fit'),load_role('internal-development')
    assert (len(fit['groups']),len(dev['groups']))==(24,4)
    assert not set(fit['raw'])&set(dev['raw'])
    assert not {g['stateId'] for g in fit['groups']}&{g['stateId'] for g in dev['groups']}
    assert not {c for g in fit['groups'] for c in g['componentIds']}&{c for g in dev['groups'] for c in g['componentIds']}
    vocab=dict(model=['UNK']+sorted({m for g in fit['raw'].values() for m in g['nodeModels']}),
               edge=['UNK']+sorted({e for g in fit['raw'].values() for e in g['edgeTypes']}))
    fg=[rank.tensor_graph(g,a,vocab) for a,g in fit['raw'].items()];dg=[rank.tensor_graph(g,a,vocab) for a,g in dev['raw'].items()]
    norm=rank.normalize_graphs(fg,dg,vocab)
    cache=dict(vocabulary=vocab,normalizer=norm,fitGraphs=fg,internalGraphs=dg,
        fitGroups=fit['groups'],internalGroups=dev['groups'],fitTargets=fit['targets'],internalTargets=dev['targets'])
    return fit,dev,cache

def schedule(groups,seed):
    gen=torch.Generator().manual_seed(seed+617);order=[];cursor=0
    assert groups
    for _ in range(SPEC['steps']):
        ids=[]
        while len(ids)<SPEC['batchStates']:
            if cursor==len(order):order=torch.randperm(len(groups),generator=gen).tolist();cursor=0
            n=min(SPEC['batchStates']-len(ids),len(order)-cursor);ids+=order[cursor:cursor+n];cursor+=n
        yield [groups[i]['successfulObservedPreferences'][int(torch.randint(len(groups[i]['successfulObservedPreferences']),(1,),generator=gen))] for i in ids]

def frozen_graphs(raw,vocab,normalizer):
    result=[rank.tensor_graph(g,a,vocab) for a,g in sorted(raw.items())]
    for g in result:
        g['mlp']=rank.mlp_raw(g,vocab)
        g['global']=rank.standardize(g['globalRaw'],normalizer['globalRaw'])
        for k in ('x','edge','mlp'):g[k]=rank.standardize(g[k],normalizer[k])
    return result

def original_scores(fit,dev):
    checkpoints=[torch.load(OLD/'gnn'/str(s)/'model.pt',weights_only=True) for s in (20261101,20261102,20261103)]
    first=checkpoints[0];vocab,norm=first['vocabulary'],first['normalizer'];members=[]
    graphs={role:frozen_graphs(d['raw'],vocab,norm) for role,d in [('fit',fit),('internal',dev)]}
    for ck in checkpoints:
        assert ck['normalizer']==norm and ck['vocabulary']==vocab
        net=rank.model('gnn',vocab,ck['mlpDim']);net.load_state_dict(ck['state_dict'])
        members.append({role:rank.predict(net,g) for role,g in graphs.items()})
    return {role:rank.ensemble([m[role] for m in members]) for role in graphs}

def metrics(scores,groups,targets):
    result=rank.metrics(scores,groups,targets)
    result['byWorkspaceLayers']={str(k):rank.metrics(scores,[g for g in groups if g['workspaceLayers']==k],targets)['overall'] for k in range(1,5)}
    return result
