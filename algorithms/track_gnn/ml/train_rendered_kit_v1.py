"""Train three fixed-seed GNNs from real 16-body rendered-kit continuation evidence."""
import hashlib,json,math,random,sys,time,gzip
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import physical_prefix_rank_v1 as rank
import controlled_prefix_rank_v2 as frozen
from physical_prefix_data_v1 import canonical,graph_from_decision as old_graph
from rendered_kit_features_v1 import graph_from_decision,MODELS,VERSION

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[20261120,20261121,20261122]
SPEC=dict(version='rendered-kit16-gnn-v1',featureVersion=VERSION,steps=800,seeds=SEEDS,threads=1,batchStates=12,learningRate=.001,
    target='log1p of observed successful effective seconds under fixed bounded continuation sampler; completed failure0; not optimal Q',
    physicsChanged=False,flightEnabled=False,stockTotal=16,supportStock=1,unusedStockAllowed=True,checkpointSelection='fixed final800, no internal selection',
    independentTest=False)
if '--smoke' in sys.argv:
    SPEC['steps']=20;SPEC['checkpointSelection']='smoke final20, no internal selection';SPEC['smoke']=True
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

class KitGNN(rank.PrefixRankGNN):
    def __init__(self,vocab,global_dim=66):
        super().__init__(vocab);self.readout=nn.Sequential(nn.Linear(64+global_dim,32),nn.ReLU(),nn.Linear(32,1))

def prepare(dataset,verify_records=True):
    groups=dataset['groups'];inputs={};targets={};raw={};evidence={};by_role={'fit':[],'internal':[]};physical_roles={};state_roles={}
    for group in groups:
        role=group['role'];assert role in by_role
        sid=group['stateId'];assert sid not in state_roles or state_roles[sid]==role;state_roles[sid]=role
        for o in group['observations']:
            key=o['routeKey'];assert key not in physical_roles or physical_roles[key]==role;physical_roles[key]=role
            if verify_records and key not in evidence:
                p=DATA/o['evidence']['file'];assert sha(p)==o['evidence']['SHA256'];record=json.loads(gzip.decompress(p.read_bytes()));
                assert record['routeKey']==key and record['role']==role and record['label']==o['evidence']['label']
                assert record['record']['environmentHash']==dataset['protocol']['environmentHash'];evidence[key]=True
            label=o['evidence']['label'];assert label['status'] in ('success','failure')
            expected=label['successfulEffectiveMotionTime_s'] if label['status']=='success' else 0
            assert o['reward_s']==expected and math.isfinite(expected)
            aid=o['actionId'];value=graph_from_decision(group['state'],o['action'])
            if aid in raw:assert raw[aid]==value and targets[aid]==expected
            else:by_role[role].append(aid)
            raw[aid]=value;targets[aid]=expected;inputs[aid]=(group['state'],o['action'])
    assert by_role['fit'] and by_role['internal'];assert not set(by_role['fit'])&set(by_role['internal'])
    raw_roles={role:{hashlib.sha256(canonical(raw[a]).encode()).hexdigest() for a in ids} for role,ids in by_role.items()};assert not raw_roles['fit']&raw_roles['internal']
    vocab=dict(model=['UNK']+MODELS,edge=['UNK','channel-to-entity','entity-adjacency','entity-to-channel','reverse-sequence-measured-port-contact','sequence-measured-port-contact'])
    graphs={role:[rank.tensor_graph(raw[a],a,vocab) for a in sorted(ids)] for role,ids in by_role.items()}
    norm=rank.normalize_graphs(graphs['fit'],graphs['internal'],vocab)
    assert '12.glb' in {m for a in by_role['fit'] for m in raw[a]['nodeModels']},'No 12 training examples'
    return dict(groups=groups,graphs=graphs,normalizer=norm,vocabulary=vocab,targets=targets,raw=raw,inputs=inputs,byRole=by_role,
        verifiedRecords=len(evidence),stateRoles=state_roles,physicalRoles=physical_roles)

def metrics(scores,data,role):
    gs=[g for g in data['groups'] if g['role']==role];pairs=[];selected=[];oracle=[];selected_success=[];ranked=0
    for g in gs:
        xs=g['observations'];chosen=max(xs,key=lambda o:(scores[o['actionId']],o['actionId']));selected.append(chosen['reward_s']);oracle.append(max(o['reward_s'] for o in xs));selected_success.append(chosen['reward_s']>0)
        count=0
        for i,a in enumerate(xs):
            for b in xs[i+1:]:
                if abs(a['reward_s']-b['reward_s'])<.02:continue
                good,bad=(a,b) if a['reward_s']>b['reward_s'] else (b,a);delta=scores[good['actionId']]-scores[bad['actionId']]
                pairs.append(.5 if abs(delta)<1e-9 else float(delta>0));count+=1
        ranked+=bool(count)
    mean=lambda xs:sum(xs)/len(xs) if xs else None
    return dict(states=len(gs),rankedStates=ranked,pairs=len(pairs),pairAccuracy=mean(pairs),meanSelectedObservedReward_s=mean(selected),
        meanBestObservedReward_s=mean(oracle),selectedObservedSuccessRate=mean(selected_success),scope='single-sampled-completion action rewards; local internal comparison, not from-start success or global optimum')

def train(seed,data,out):
    torch.manual_seed(seed);rng=random.Random(seed);net=KitGNN(data['vocabulary']);optimizer=torch.optim.Adam(net.parameters(),lr=SPEC['learningRate'])
    lookup={g['actionId']:g for g in data['graphs']['fit']};groups=[g for g in data['groups'] if g['role']=='fit'];positive=[g for g in groups if any(o['reward_s']>0 for o in g['observations'])]
    history=[];started=time.monotonic();schedule=hashlib.sha256()
    for step in range(1,SPEC['steps']+1):
        sampled=[rng.choice(positive if positive and i<4 else groups) for i in range(SPEC['batchStates'])]
        ids=sorted({o['actionId'] for g in sampled for o in g['observations']});ix={a:i for i,a in enumerate(ids)};schedule.update((canonical(ids)+'\n').encode())
        net.train();optimizer.zero_grad(set_to_none=True);scores=net(rank.collate([lookup[a] for a in ids]));ys=torch.tensor([math.log1p(data['targets'][a]) for a in ids])
        pairs=[]
        for g in sampled:
            xs=g['observations']
            for i,a in enumerate(xs):
                for b in xs[i+1:]:
                    if abs(a['reward_s']-b['reward_s'])<.02:continue
                    pairs.append((ix[a['actionId']],ix[b['actionId']]) if a['reward_s']>b['reward_s'] else (ix[b['actionId']],ix[a['actionId']]))
        loss=F.smooth_l1_loss(scores,ys)+.15*rank.preference_loss(scores,pairs);assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
        if step%200==0:history.append(dict(step=step,loss=float(loss.detach())));print(canonical(dict(seed=seed,**history[-1])),flush=True)
    folder=out/str(seed);folder.mkdir();torch.save(dict(kind='kit-gnn',state_dict=net.state_dict(),vocabulary=data['vocabulary'],normalizer=data['normalizer'],globalDim=66,
        seed=seed,spec=SPEC,environmentHash=ENVIRONMENT,selectedStep=SPEC['steps'],datasetSHA256=sha(DATA/'dataset.json')),folder/'model.pt')
    write(folder/'history.json',history);write(folder/'run.json',dict(seed=seed,steps=SPEC['steps'],seconds=time.monotonic()-started,scheduleSHA256=schedule.hexdigest()))
    return {role:rank.predict(net,graphs) for role,graphs in data['graphs'].items()}

def main():
    global DATA,ENVIRONMENT
    DATA=Path(sys.argv[1]).resolve();dataset=read(DATA/'dataset.json');ENVIRONMENT=dataset['protocol']['environmentHash'];torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for f,h in dataset['protocol']['sourcePins'].items():assert sha(ROOT/f)==h
    data=prepare(dataset);source_files=['ml/train_rendered_kit_v1.py','ml/rendered_kit_features_v1.py','ml/physical_prefix_rank_v1.py']
    protocol=dict(spec=SPEC,datasetDirectory=DATA.relative_to(ROOT).as_posix(),datasetSHA256=sha(DATA/'dataset.json'),environmentHash=ENVIRONMENT,
        sourcePins={f:sha(ROOT/f) for f in source_files+['ml/physical_prefix_data_v1.py','ml/controlled_prefix_rank_v2.py']},splitChecks=dict(noSharedStates=True,noSharedActions=True,noSharedPhysicalRoutes=True,noIdenticalRawGraphs=True),
        modelVocabulary='declared public catalog; normalization fit actions only',frozenBeforeOptimizer=True)
    ident=hashlib.sha256(canonical(protocol).encode()).hexdigest();out=ROOT/'ml/experiments/rendered-kit16/v1'/ident;out.mkdir(parents=True,exist_ok=False);write(out/'protocol.json',protocol)
    write(out/'vocabulary.json',data['vocabulary']);write(out/'normalizer.json',data['normalizer']);print('Frozen experiment: '+str(out),flush=True)
    members=[train(seed,data,out) for seed in SEEDS];ensemble={role:rank.ensemble([m[role] for m in members]) for role in ('fit','internal')}
    old_dir=ROOT/'ml/experiments/expanded-prefix-ranking/v4/de21fa1cb5846d4b92f40de0e778c2bd5e011267815e4b95c75d648a6c61bf51'
    old_raw={a:old_graph(*data['inputs'][a]) for a in data['byRole']['internal']};old_members=[]
    for seed in (20261112,20261113,20261114):
        ck=torch.load(old_dir/'gnn'/str(seed)/'model.pt',weights_only=True);net=rank.model('gnn',ck['vocabulary'],ck['mlpDim']);net.load_state_dict(ck['state_dict'])
        old_members.append(rank.predict(net,frozen.frozen_graphs(old_raw,ck['vocabulary'],ck['normalizer'])))
    old_scores=rank.ensemble(old_members);report=dict(spec=SPEC,roles={role:metrics(ensemble[role],data,role) for role in ensemble},oldModelInternal=metrics(old_scores,data,'internal'),
        counts={role:dict(actions=len(data['byRole'][role]),twelveActions=sum(data['inputs'][a][1]['entity']['modelName']=='12.glb' for a in data['byRole'][role]),
            successfulWitnesses=sum(data['targets'][a]>0 for a in data['byRole'][role])) for role in data['byRole']},
        physicalEvidenceVerified=data['verifiedRecords'],newTraining=True,weightsPromoted=False)
    for role,ps in ensemble.items():write(out/(role+'-scores.json'),ps)
    write(out/'old-internal-scores.json',old_scores);write(out/'report.json',report)
    # Independent post-save inference replay; the complete optimizer schedule is frozen, no internal checkpoint selection.
    replays=[]
    for seed in SEEDS:
        ck=torch.load(out/str(seed)/'model.pt',weights_only=True);net=KitGNN(ck['vocabulary'],ck['globalDim']);net.load_state_dict(ck['state_dict']);replays.append(rank.predict(net,data['graphs']['internal']))
    assert rank.ensemble(replays)==ensemble['internal']
    for f,h in protocol['sourcePins'].items():assert sha(ROOT/f)==h
    audit=dict(passed=True,checkpointsReplayed=3,recordsHashed=data['verifiedRecords'],fitOnlyNormalization=True,feature12Supported=True,stock16Enforced=True,
        support1Enforced=True,flightEnabled=False,internalCheckpointSelection=False,independentTest=False)
    write(out/'audit.json',audit);write(out/'review-manifest.json',dict(passed=True,files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}))
    print(canonical(dict(finished=True,directory=str(out),report=report)),flush=True)
if __name__=='__main__':main()
