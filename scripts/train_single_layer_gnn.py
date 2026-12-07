"""Frozen-protocol, grouped single-layer development retraining. No online promotion."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/lib'))
from single_layer_training_features import encode,features
import torch
from torch.nn import functional as F
from rendered_pose3d_gnn_v1 import Pose3DGNN,tensor_graph,batch_graphs,decoded,supervised_loss,preference_score,MODEL_VERSION
BASE=ROOT/'output/single-layer-retrain/v1'
DATA=BASE/'data'
OUT=BASE/'model'
OLD=ROOT/'algorithms/track_gnn/ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048'

def read(file): return json.loads(Path(file).read_text(encoding='utf-8-sig'))
def rows(file):
    with gzip.open(file,'rt',encoding='utf-8') as stream:return [json.loads(line) for line in stream if line.strip()]
def sha(file):
    with Path(file).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(file,value):Path(file).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

class Components:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,i):
        while self.parent[i]!=i:self.parent[i]=self.parent[self.parent[i]];i=self.parent[i]
        return i
    def join(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)

def prepare():
    protocol=read(DATA/'protocol.json');spec=protocol['spec']
    raw=rows(DATA/'samples.jsonl.gz');pairs=rows(DATA/'pairs.jsonl.gz')
    components=Components(len(raw));tokens={};graphs=[]
    def link(index,token):
        if token in tokens:components.join(index,tokens[token])
        else:tokens[token]=index
    for index,sample in enumerate(raw):
        graph=encode(sample['kind'],sample['input']);feature=sample['kind']+':'+digest(graph)
        sample['featureKey']=feature;graphs.append(tensor_graph(graph))
        link(index,'feature:'+feature);link(index,'physical:'+sample['physical']);link(index,'family:'+sample['family'])
        if sample['kind']=='route':
            for prefix in sample['prefixKeys']:link(index,'prefix:'+prefix)
        else:
            link(index,'prefix:'+sample['geometryStateKey']);link(index,'physical:'+sample['sourcePhysical'])
            link(index,'family:'+sample['sourceFamily']);link(index,'control-component:'+str(sample['componentId']))
            for physical in sample['completionPhysicalKeys']:link(index,'physical:'+physical)
    grouped=defaultdict(list)
    for i in range(len(raw)):grouped[components.find(i)].append(i)
    reserved={key for key,indices in grouped.items() if any(raw[i]['referenceAlias'] for i in indices)}
    available=sorted(set(grouped)-reserved,key=lambda key:digest([spec['partitionSeed'],sorted(raw[i]['featureKey'] for i in grouped[key])]))
    assert len(available)>=3,'Too few disjoint non-reference components for grouped development validation'
    totals=Counter(raw[i]['kind'] for key in available for i in grouped[key])
    # Select by INPUT counts only. Never inspect times, labels or pair correctness here.
    candidates=[]
    for size in range(1,min(3,len(available)-1)+1):
        for combo in itertools.combinations(available,size):
            counts=Counter(raw[i]['kind'] for key in combo for i in grouped[key])
            if not all(0<counts[kind]<totals[kind] for kind in ('route','action')):continue
            cost=sum(abs(counts[k]/totals[k]-spec['validationFraction']) for k in ('route','action'))
            candidates.append((cost,digest([spec['partitionSeed'],list(combo)]),combo))
    assert candidates;held=set(min(candidates)[2])
    for i,sample in enumerate(raw):
        component=components.find(i);sample['component']=component
        sample['role']='reference-reserved' if component in reserved else 'internal-development' if component in held else 'fit'
        sample['graph']=graphs[i]
    ids={sample['id']:i for i,sample in enumerate(raw)}
    converted=[]
    for pair in pairs:
        a,b=ids[pair['winnerInputKey']],ids[pair['loserInputKey']]
        assert raw[a]['role']==raw[b]['role'] and raw[a]['stateKey']==raw[b]['stateKey']
        assert raw[a]['timeMask'] and raw[b]['timeMask']
        converted.append(dict(winner=a,loser=b,role=raw[a]['role'],stateKey=raw[a]['stateKey'],
            featureAlias=raw[a]['featureKey']==raw[b]['featureKey']))
    maps={name:defaultdict(set) for name in ('features','physical','families','prefixes')}
    for sample in raw:
        role=sample['role'];maps['features'][sample['featureKey']].add(role);maps['physical'][sample['physical']].add(role)
        maps['families'][sample['family']].add(role)
        for key in sample.get('prefixKeys',[sample.get('geometryStateKey')]):maps['prefixes'][key].add(role)
    for mapping in maps.values():assert all(len(roles)==1 for roles in mapping.values()),'Cross-role leakage'
    audit=dict(samples=len(raw),longRouteCatalog=len(rows(DATA/'long-route-catalog.jsonl.gz')),
        components=len(grouped),reservedComponents=len(reserved),fitComponents=len(available)-len(held),validationComponents=len(held),
        roleCounts=dict(Counter(s['kind']+':'+s['role'] for s in raw)),pairsByRole=dict(Counter(p['role'] for p in converted)),
        timeTargetsByRole=dict(Counter(s['kind']+':'+s['role'] for s in raw if s['timeMask'])),
        featureAliases=len(raw)-len({s['featureKey'] for s in raw}),selfFeaturePairs=sum(p['featureAlias'] for p in converted),
        crossRoleFeatureAliases=0,crossRolePhysicalAliases=0,crossRoleFamilies=0,crossRolePrefixes=0,
        protectedReferencesExcludedFromFit=True,independentTest=False,
        grouping='All exact physical prefixes, route/source families, physical completions and actual feature hashes. Reference aliases propagate through entire components.',
        featureAdapter='maxLayers1 -> frozen workspace capacity4 for BOTH models; actual search and bodies remain single-layer')
    split=dict(audit=audit,components=[dict(id=key,role=raw[indices[0]]['role'],
        sampleIds=[raw[i]['id'] for i in indices]) for key,indices in sorted(grouped.items())])
    return raw,converted,protocol,split

def eligible(samples,task,role='fit'):
    kind='route' if task.startswith('route') else 'action';mask='classificationMask' if task.endswith('class') else 'timeMask'
    return [i for i,s in enumerate(samples) if s['role']==role and s['kind']==kind and s[mask]]

def weights(samples,indices,task):
    counts=Counter(samples[i]['physical'] if samples[i]['kind']=='route' else samples[i]['stateKey'] for i in indices)
    out=[1/counts[samples[i]['physical'] if samples[i]['kind']=='route' else samples[i]['stateKey']] for i in indices]
    if task=='route-class':
        mass=Counter()
        for i,w in zip(indices,out):mass[samples[i]['y']]+=w
        assert set(mass)=={0,1};out=[w/mass[samples[i]['y']] for i,w in zip(indices,out)]
    return out

def prediction(net,samples):
    net.eval();outputs=[]
    with torch.no_grad():
        for start in range(0,len(samples),64):outputs.append(net(batch_graphs([s['graph'] for s in samples[start:start+64]])))
    return torch.cat(outputs)

def decoded_rows(output):
    d=decoded(output)
    return [{key:float(value[i]) for key,value in d.items()} for i in range(len(output))]

def ensemble(members):return [{key:sum(m[i][key] for m in members)/len(members) for key in members[0][i]} for i in range(len(members[0]))]

def evaluate(pred,samples,pairs):
    result={}
    for role in ('fit','internal-development','reference-reserved'):
        summary={}
        for kind,prefix,timekey in [('route','route','routeMovingTime_s'),('action','action','actionWitnessMovingTime_s')]:
            classified=eligible(samples,kind+'-class',role);timed=eligible(samples,kind+'-time',role)
            out={'classified':len(classified),'timed':len(timed)}
            if classified:
                probability=prefix+'Probability'
                out['empiricalTargetBrier']=sum((pred[i][probability]-samples[i]['y'])**2 for i in classified)/len(classified)
                if kind=='route':
                    recalls=[sum((pred[i][probability]>=.5)==bool(y) for i in classified if samples[i]['y']==y)/sum(samples[i]['y']==y for i in classified)
                        for y in (0,1) if any(samples[i]['y']==y for i in classified)]
                    out['balancedAccuracy']=sum(recalls)/len(recalls) if len(recalls)==2 else None
            if timed:out['observedTimeMAE_s']=sum(abs(pred[i][timekey]-samples[i]['time']) for i in timed)/len(timed)
            summary[kind]=out
        ps=[p for p in pairs if p['role']==role and not p['featureAlias']];by_state=defaultdict(list)
        correct=ties=0
        for p in ps:
            score=lambda i:pred[i]['actionProbability']*pred[i]['actionWitnessMovingTime_s']
            difference=score(p['winner'])-score(p['loser']);value=1 if difference>1e-8 else .5 if abs(difference)<=1e-8 else 0
            correct+=int(value==1);ties+=int(value==.5);by_state[p['stateKey']].append(value)
        summary['pairs']=dict(count=len(ps),correct=correct,ties=ties,
            accuracy=(correct+.5*ties)/len(ps) if ps else None,
            stateBalancedAccuracy=sum(sum(v)/len(v) for v in by_state.values())/len(by_state) if by_state else None)
        result[role]=summary
    return result

def train(seed,samples,pairs,spec,protocol_sha):
    random.seed(seed);torch.manual_seed(seed);rng=random.Random(seed)
    net=Pose3DGNN(hidden=spec['hidden'],rounds=spec['rounds']);initial={key:value.clone() for key,value in net.state_dict().items()}
    optimizer=torch.optim.AdamW(net.parameters(),lr=spec['learningRate'],weight_decay=spec['weightDecay'])
    tasks={}
    for task in ('route-class','route-time','action-class','action-time'):
        indices=eligible(samples,task);assert indices,task;tasks[task]=(indices,weights(samples,indices,task))
    fit_pairs=[p for p in pairs if p['role']=='fit' and not p['featureAlias']];assert fit_pairs
    counts=Counter(p['stateKey'] for p in fit_pairs);pw=[1/counts[p['stateKey']] for p in fit_pairs]
    history=[];begin=time.perf_counter()
    for step in range(1,spec['steps']+1):
        net.train();optimizer.zero_grad();selected=[];bounds={}
        for task,(indices,ws) in tasks.items():
            start=len(selected);selected.extend(rng.choices(indices,weights=ws,k=spec['batchPerTask']));bounds[task]=(start,len(selected))
        pair_start=len(selected);chosen=rng.choices(fit_pairs,weights=pw,k=spec['rankBatch']);selected.extend(i for p in chosen for i in (p['winner'],p['loser']))
        output=net(batch_graphs([samples[i]['graph'] for i in selected]));losses={}
        for task,(a,b) in bounds.items():
            field='y' if task.endswith('class') else 'time';target=torch.tensor([samples[i][field] for i in selected[a:b]],dtype=torch.float32)
            losses[task]=supervised_loss(output[a:b],target,task)
        rank=preference_score(output[pair_start:]).reshape(-1,2)
        rank_loss=F.softplus(-(rank[:,0]-rank[:,1])/spec['rankTemperature_s']).mean()
        loss=sum(losses.values())+spec['rankWeight']*rank_loss;assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),spec['gradientClip']);optimizer.step()
        if step==1 or step%100==0:
            row=dict(seed=seed,step=step,loss=float(loss.detach()),elapsed_s=time.perf_counter()-begin);history.append(row);print(json.dumps(row),flush=True)
    expected=prediction(net,samples);folder=OUT/str(seed);folder.mkdir(exist_ok=True)
    checkpoint=dict(modelVersion=MODEL_VERSION,featureVersion=features.VERSION,spec=spec,seed=seed,state_dict=net.state_dict(),protocolSHA256=protocol_sha,
        selectedStep=spec['steps'],validatedScope='single-layer-development-only',actionProbabilityMeaning='empirical controlled-probe-policy success, not action feasibility')
    torch.save(checkpoint,folder/'model.pt');loaded=torch.load(folder/'model.pt',weights_only=True)
    replay=Pose3DGNN(hidden=spec['hidden'],rounds=spec['rounds']);replay.load_state_dict(loaded['state_dict']);assert torch.equal(expected,prediction(replay,samples))
    changed=sum(not torch.equal(initial[key],value) for key,value in net.state_dict().items());assert changed>0
    write(folder/'history.json',history);write(folder/'audit.json',dict(checkpointReplayExact=True,changedTensors=changed,steps=spec['steps']))
    return decoded_rows(expected)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    samples,pairs,data_protocol,split=prepare();write(BASE/'data-split.json',split)
    print(json.dumps(dict(stage='grouped-data',audit=split['audit'])),flush=True)
    if args.prepare_only:return
    OUT.mkdir(exist_ok=True);assert not (OUT/'protocol.json').exists(),'Experiment directory reserved; preserve it and use a new version for another attempt'
    old_manifest=read(OLD/'review-manifest.json');old_protocol=read(OLD/'protocol.json')
    for file,expected in old_manifest['files'].items():assert sha(OLD/file)==expected
    sources=[Path(__file__),ROOT/'scripts/lib/single_layer_training_features.py',ROOT/'algorithms/track_gnn/ml/rendered_pose3d_gnn_v1.py',
        ROOT/'algorithms/track_gnn/ml/rendered_pose3d_features_v1.py',ROOT/'algorithms/track_gnn/ml/serve_rendered_pose3d_boundary_v1.py']
    protocol=dict(spec=data_protocol['spec'],audit=split['audit'],sourcePins={str(file.relative_to(ROOT)):sha(file) for file in sources},
        dataPins={str(file.relative_to(ROOT)):sha(file) for file in [*DATA.glob('*'),BASE/'data-split.json']},
        oldModelDirectory=str(OLD),oldManifestSHA256=sha(OLD/'review-manifest.json'),modelVersion=MODEL_VERSION,featureVersion=features.VERSION,
        oldBaselineCaveat='Historical checkpoint has its own earlier training data; comparison is a frozen-reference development comparison, not an identical-training-data ablation.',
        deployed=False,independentTest=False)
    write(OUT/'protocol.json',protocol);write(OUT/'data-audit.json',split['audit'])
    write(OUT/'sample-ledger.json',[{k:v for k,v in s.items() if k not in ('graph','input','prefixKeys')} for s in samples])
    old_members=[]
    for seed in old_protocol['spec']['seeds']:
        ck=torch.load(OLD/str(seed)/'model.pt',weights_only=True);net=Pose3DGNN(hidden=ck['spec']['hidden'],rounds=ck['spec']['rounds']);net.load_state_dict(ck['state_dict'])
        old_members.append(decoded_rows(prediction(net,samples)))
    old=ensemble(old_members)
    members=[train(seed,samples,pairs,protocol['spec'],sha(OUT/'protocol.json')) for seed in protocol['spec']['seeds']]
    new=ensemble(members);report=dict(trained=True,deployed=False,old=evaluate(old,samples,pairs),new=evaluate(new,samples,pairs),
        spec=protocol['spec'],audit=split['audit'],independentTest=False,planningEvaluationPending=True)
    write(OUT/'report.json',report)
    write(OUT/'predictions.json',[dict(id=s['id'],kind=s['kind'],role=s['role'],component=s['component'],old=a,new=b) for s,a,b in zip(samples,old,new)])
    for file,expected in {**protocol['sourcePins'],**protocol['dataPins']}.items():assert sha(ROOT/file)==expected
    for file,expected in data_protocol['spec']['physicsPins'].items():assert sha(ROOT/file)==expected
    assert sha(ROOT/'algorithms/track_gnn/runtime-manifest.json')==data_protocol['spec']['runtimePin']
    files=[OUT/'protocol.json',OUT/'data-audit.json']+[OUT/str(seed)/name for seed in protocol['spec']['seeds'] for name in ('model.pt','history.json','audit.json')]
    write(OUT/'review-manifest.json',dict(files={file.relative_to(OUT).as_posix():sha(file) for file in files}))
    print(json.dumps(dict(finished=True,old=report['old']['internal-development'],new=report['new']['internal-development'])),flush=True)

if __name__=='__main__':main()
