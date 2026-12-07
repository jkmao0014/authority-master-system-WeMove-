"""Offline .85 candidate: fixed optimizer, input-only prefix folds, no online promotion."""
import gzip,hashlib,json,math,random,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import physical_prefix_rank_v1 as rank
from controlled_prefix_rank_v2 import frozen_graphs
from physical_prefix_data_v1 import canonical
from rendered_v085_features_v1 import graph_from_decision,MODELS,VERSION

ROOT=Path(__file__).resolve().parents[1]
ROLES=['fit','development','reserved-development']
SPEC=dict(version='rendered-kit16-v085-gnn-v1',featureVersion=VERSION,seeds=[20261123,20261124,20261125],steps=800,batchStates=12,threads=1,learningRate=.001,
 target='log1p best observed sampled complete-route effective seconds per action, failed sampled suffix0; not infeasibility or optimal Q',
 loss='smoothL1 + .15 observed-action pairwise softplus, .02s pair margin',checkpointSelection='fixed final800, no development selection',
 gravity=9.81,initialSpeed_mps=.85,friction=.2,stockTotal=16,supportStock=1,flightEnabled=False,independentTest=False,weightsPromoted=False)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

class V085GNN(rank.PrefixRankGNN):
    def __init__(self,vocab):
        super().__init__(vocab);self.readout=nn.Sequential(nn.Linear(64+66,32),nn.ReLU(),nn.Linear(32,1))

def prepare(decisions):
    dataset=read(ROOT/decisions['protocol']['routeDatasetURL']);assert sha(ROOT/decisions['protocol']['routeDatasetURL'])==decisions['protocol']['routeDatasetSHA256']
    route_by_id={r['id']:r for r in dataset['rows']};verified=set();prefix_roles={};state_roles={};route_roles={};family_roles={};raw={};owners={};built=[]
    for g in decisions['groups']:
        role=g['role'];assert role in ROLES
        assert prefix_roles.setdefault(g['prefixFamily'],role)==role;assert state_roles.setdefault(g['stateId'],role)==role
        observations=[]
        for o in g['observations']:
            assert o['reward_s']==max(w['reward_s'] for w in o['witnesses'])
            for w in o['witnesses']:
                r=route_by_id[w['routeId']];assert r['label']['classificationMask'];assert r['familyKey']==w['familyKey']
                assert w['reward_s']==(r['label']['successfulEffectiveMotionTime_s'] if r['label']['status']=='success' else 0)
                assert route_roles.setdefault(r['id'],role)==role;assert family_roles.setdefault(r['familyKey'],role)==role
                if r['id'] not in verified:assert sha(ROOT/r['evidence']['url'])==r['evidence']['SHA256'];verified.add(r['id'])
            value=graph_from_decision(g['state'],o['action']);key=digest(value);raw[key]=value
            owners[key]=min(owners.get(key,len(ROLES)),ROLES.index(role));observations.append(dict(actionId=key,reward_s=o['reward_s'],witnesses=o['witnesses'],sourceActionId=o['actionId']))
        built.append(dict(stateId=g['stateId'],prefixFamily=g['prefixFamily'],role=role,observations=observations))
    # Do not move held-out witness labels into fit when feature aliases collide.
    retained=[];excluded={r:0 for r in ROLES}
    for g in built:
        if any(owners[o['actionId']]!=ROLES.index(g['role']) for o in g['observations']):excluded[g['role']]+=1
        else:retained.append(g)
    targets={};by_role={r:set() for r in ROLES};action_roles={}
    for g in retained:
        unique={}
        for o in g['observations']:
            a=o['actionId'];assert action_roles.setdefault(a,g['role'])==g['role'];targets[a]=max(targets.get(a,0),o['reward_s']);by_role[g['role']].add(a);unique[a]=o
        g['observations']=list(unique.values())
    for g in retained:
        for o in g['observations']:o['reward_s']=targets[o['actionId']]
    assert all(by_role.values()),'No evaluable role after leakage purge'
    vocab=dict(model=['UNK']+MODELS,edge=['UNK','channel-to-entity','entity-adjacency','entity-to-channel','reverse-sequence-measured-port-contact','sequence-measured-port-contact'])
    graphs={r:[rank.tensor_graph(raw[a],a,vocab) for a in sorted(ids)] for r,ids in by_role.items()}
    norm=rank.normalize_graphs(graphs['fit'],graphs['development']+graphs['reserved-development'],vocab)
    audit=dict(verifiedSourceRecords=len(verified),sourceRouteFamilyCrossRole=0,canonicalParentPrefixCrossRole=0,exactParentStateCrossRole=0,rawFeatureGraphCrossRole=0,
        excludedRawFeatureAliasStates=excluded,fitOnlyNormalizer=True,independentTest=False,
        roles={r:dict(states=sum(g['role']==r for g in retained),actions=len(by_role[r]),positiveActions=sum(targets[a]>0 for a in by_role[r])) for r in ROLES})
    return dict(groups=retained,targets=targets,byRole=by_role,graphs=graphs,raw=raw,vocabulary=vocab,normalizer=norm,audit=audit)

def metrics(scores,data,role):
    groups=[g for g in data['groups'] if g['role']==role];pairs=[];positive_pairs=[];ranked=0;selected=[];oracle=[];details=[]
    for g in groups:
        obs=g['observations'];chosen=max(obs,key=lambda o:(scores[o['actionId']],o['actionId']));count=0
        for i,a in enumerate(obs):
            for b in obs[i+1:]:
                if abs(a['reward_s']-b['reward_s'])<.02:continue
                good,bad=(a,b) if a['reward_s']>b['reward_s'] else (b,a);delta=scores[good['actionId']]-scores[bad['actionId']];acc=.5 if abs(delta)<1e-9 else float(delta>0);pairs.append(acc);count+=1
                if min(a['reward_s'],b['reward_s'])>0:positive_pairs.append(acc)
        ranked+=bool(count)
        if len(obs)>1:selected.append(chosen['reward_s']);oracle.append(max(o['reward_s'] for o in obs))
        details.append(dict(stateId=g['stateId'],actions=len(obs),pairs=count,selected_s=chosen['reward_s'],bestObserved_s=max(o['reward_s'] for o in obs)))
    mean=lambda xs:sum(xs)/len(xs) if xs else None
    return dict(states=len(groups),multipleActionStates=len(selected),rankedStates=ranked,pairs=len(pairs),pairAccuracy=mean(pairs),positiveTimePairs=len(positive_pairs),positiveTimePairAccuracy=mean(positive_pairs),
        meanSelectedObservedReward_s=mean(selected),meanBestObservedReward_s=mean(oracle),actionLogTimeMAE=mean([abs(scores[a]-math.log1p(data['targets'][a])) for a in data['byRole'][role]]),
        scope='development local ordering among recorded suffixes; not from-start success, calibrated capture probability or global optimality',details=details)

def train(seed,data,out):
    torch.manual_seed(seed);rng=random.Random(seed);net=V085GNN(data['vocabulary']);optimizer=torch.optim.Adam(net.parameters(),lr=SPEC['learningRate'])
    lookup={g['actionId']:g for g in data['graphs']['fit']};groups=[g for g in data['groups'] if g['role']=='fit'];positive=[g for g in groups if any(o['reward_s']>0 for o in g['observations'])]
    history=[];schedule=hashlib.sha256();started=time.monotonic()
    for step in range(1,SPEC['steps']+1):
        sampled=[rng.choice(positive if positive and i<4 else groups) for i in range(SPEC['batchStates'])];ids=sorted({o['actionId'] for g in sampled for o in g['observations']});ix={a:i for i,a in enumerate(ids)};schedule.update((canonical(ids)+'\n').encode())
        net.train();optimizer.zero_grad(set_to_none=True);scores=net(rank.collate([lookup[a] for a in ids]));ys=torch.tensor([math.log1p(data['targets'][a]) for a in ids]);pairs=[]
        for g in sampled:
            for i,a in enumerate(g['observations']):
                for b in g['observations'][i+1:]:
                    if abs(a['reward_s']-b['reward_s'])>=.02:pairs.append((ix[a['actionId']],ix[b['actionId']]) if a['reward_s']>b['reward_s'] else (ix[b['actionId']],ix[a['actionId']]))
        loss=F.smooth_l1_loss(scores,ys)+.15*rank.preference_loss(scores,pairs);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
        if step%200==0:history.append(dict(step=step,loss=float(loss.detach())));print(canonical(dict(seed=seed,**history[-1])),flush=True)
    folder=out/str(seed);folder.mkdir();torch.save(dict(kind='rendered-v085-gnn',state_dict=net.state_dict(),vocabulary=data['vocabulary'],normalizer=data['normalizer'],globalDim=66,featureVersion=VERSION,spec=SPEC,seed=seed,selectedStep=SPEC['steps']),folder/'model.pt')
    write(folder/'history.json',history);write(folder/'run.json',dict(seconds=time.monotonic()-started,scheduleSHA256=schedule.hexdigest()));return {r:rank.predict(net,g) for r,g in data['graphs'].items()}

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);source=Path(sys.argv[1]).resolve();decisions=read(source/'decisions.json')
    assert decisions['version']=='rendered-v085-decisions-v2'
    for f,h in {**decisions['protocol']['sourcePins'],**decisions['protocol']['protectedPins']}.items():assert sha(ROOT/f)==h
    data=prepare(decisions);print(canonical(dict(stage='prepared',audit=data['audit'])),flush=True)
    old=read(ROOT/'assets/data/rendered-kit16/v1/deployment.json');old_dir=ROOT/old['directory'];old_paths=[old_dir/str(seed)/'model.pt' for seed in (20261120,20261121,20261122)]
    files=['ml/train_rendered_v085_v1.py','ml/rendered_v085_features_v1.py','ml/physical_prefix_rank_v1.py','ml/physical_prefix_data_v1.py','ml/controlled_prefix_rank_v2.py']
    protocol=dict(spec=SPEC,decisionsDirectory=source.relative_to(ROOT).as_posix(),decisionsSHA256=sha(source/'decisions.json'),routeDatasetSHA256=decisions['protocol']['routeDatasetSHA256'],environmentHash=decisions['protocol']['environmentHash'],
        sourcePins={f:sha(ROOT/f) for f in files},oldModelPins={p.relative_to(ROOT).as_posix():sha(p) for p in old_paths},splitAudit=data['audit'],frozenBeforeOptimizer=True)
    out=ROOT/'ml/experiments/rendered-v085/v1'/digest(protocol);out.mkdir(parents=True,exist_ok=False);write(out/'protocol.json',protocol);write(out/'prepared-groups.json',data['groups']);write(out/'vocabulary.json',data['vocabulary']);write(out/'normalizer.json',data['normalizer'])
    print('Frozen experiment: '+str(out),flush=True);members=[train(seed,data,out) for seed in SPEC['seeds']];ensemble={r:rank.ensemble([m[r] for m in members]) for r in ROLES}
    old_members=[]
    for p in old_paths:
        ck=torch.load(p,weights_only=True);net=V085GNN(ck['vocabulary']);net.load_state_dict(ck['state_dict']);old_members.append({r:rank.predict(net,frozen_graphs({a:data['raw'][a] for a in data['byRole'][r]},ck['vocabulary'],ck['normalizer'])) for r in ROLES[1:]})
    old_scores={r:rank.ensemble([m[r] for m in old_members]) for r in ROLES[1:]}
    report=dict(spec=SPEC,splitAudit=data['audit'],newModel={r:metrics(ensemble[r],data,r) for r in ROLES},oldTransferredModel={r:metrics(old_scores[r],data,r) for r in ROLES[1:]},
        comparison='Old .75 checkpoints receive the same .85 raw features using their frozen normalizer; engineering transfer baseline, not same-data architecture ablation.',newTraining=True,weightsPromoted=False,independentTest=False)
    for r,ps in ensemble.items():write(out/(r+'-scores.json'),ps)
    write(out/'report.json',report);replays=[]
    for seed in SPEC['seeds']:
        ck=torch.load(out/str(seed)/'model.pt',weights_only=True);net=V085GNN(ck['vocabulary']);net.load_state_dict(ck['state_dict']);replays.append({r:rank.predict(net,data['graphs'][r]) for r in ROLES[1:]})
    for r in ROLES[1:]:assert rank.ensemble([m[r] for m in replays])==ensemble[r]
    for f,h in {**protocol['sourcePins'],**protocol['oldModelPins'],**decisions['protocol']['protectedPins']}.items():assert sha(ROOT/f)==h
    audit=dict(passed=True,checkpointsReplayed=3,splitAudit=data['audit'],fixedFinalStep=SPEC['steps'],fitOnlyNormalization=True,onlineModelUnchanged=True,productionPhysicsUnchanged=True,independentTest=False)
    write(out/'audit.json',audit);manifest={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()};write(out/'review-manifest.json',dict(passed=True,files=manifest))
    pointer=dict(version=SPEC['version'],directory=out.relative_to(ROOT).as_posix(),reportSHA256=sha(out/'report.json'),manifestSHA256=sha(out/'review-manifest.json'),trained=True,deployed=False)
    write(ROOT/'assets/data/rendered-kit16/v1/v085-training.json',pointer)
    print(canonical(dict(finished=True,directory=str(out),newModel={r:{k:v for k,v in m.items() if k!='details'} for r,m in report['newModel'].items()},oldTransferredModel={r:{k:v for k,v in m.items() if k!='details'} for r,m in report['oldTransferredModel'].items()})),flush=True)
if __name__=='__main__':main()
