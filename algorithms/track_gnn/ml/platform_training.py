"""Fixed-budget platform experiment and static-only offline predictor (CPU, no numpy)."""
import copy
import hashlib
import json
import math
import random
from pathlib import Path
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_sequence
from platform_ordered_graph import graph_from_row, fit_vocabulary

ROOT = Path(__file__).resolve().parents[1]
SPEC = dict(version='platform-expanded-ordered-training-v1', seeds=[20261029, 20261030, 20261031],
            methods=['baseline-ordered', 'expanded-ordered', 'expanded-global-mlp'],
            hidden=24, messageRounds=3, steps=600, batchSize=16, learningRate=.001, optimizer='Adam',
            validationEvery=100, checkpointSelection='minimum validation BCE + successful-time MSE / train-time variance; earliest tie',
            loss='masked BCE + masked successful-time standardized MSE; no failed/censored time targets',
            classificationThreshold=.5, clipGradient=1., device='cpu', threads=1,
            normalization='per arm, training only; population std; constant dimension scale=1',
            sampling='uniform shuffled complete cycles; no class balancing or positive-only sampling',
            inferenceSelection='capture probability >=0.5 then longest predicted successful time; otherwise highest capture probability; candidateId tie break',
            baseline='constant train capture rate and successful time mean; global MLP receives same global static features',
            authorizedRuns=9, maximumOptimizerSteps=5400, hyperparameterSearch=False,
            independentThreeLayerValidation=False, testOpeningAuthorized=False, frontendReplacement=False)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')

def jsonlines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]

def validate_targets(inputs, labels):
    if [x['candidateId'] for x in inputs] != [x['candidateId'] for x in labels]:
        raise ValueError('input/label identities or order differ')
    for y in labels:
        s=y['status']; cls=y['classificationMask']; reg=y['timeRegressionMask']; val=y['captureLabel']; t=y['successfulEffectiveMotionTime_s']
        if s=='success' and not (cls is True and reg is True and val==1 and isinstance(t,(int,float)) and math.isfinite(t) and t>0):
            raise ValueError('invalid success target')
        if s=='failure' and not (cls is True and reg is False and val==0 and t is None):
            raise ValueError('invalid failure target')
        if s in ('censored','execution-error') and not (cls is False and reg is False and val is None and t is None):
            raise ValueError('invalid censored/error target')
        if s not in ('success','failure','censored','execution-error'): raise ValueError('unknown label status')

def _stats(tensors):
    sums=torch.zeros(tensors[0].shape[-1],dtype=torch.float64); squares=sums.clone(); count=0
    for t in tensors:
        a=t.double().reshape(-1,len(sums)); sums+=a.sum(0); squares+=(a*a).sum(0); count+=len(a)
    mean=sums/count; variance=(squares/count-mean*mean).clamp_min(0); scale=variance.sqrt()
    scale=torch.where(scale<1e-8,torch.ones_like(scale),scale)
    return dict(mean=mean.tolist(),std=scale.tolist(),count=count)

def raw_graphs(inputs, vocabulary):
    output=[]
    for r in inputs:
        g=graph_from_row(r,vocabulary)
        output.append(dict(candidateId=r['candidateId'],componentId=r['componentId'],
            layers=len({v['baseLayer'] for v in r['static']['visits']}),
            functional=sum(e['modelName']!='1.glb' for e in r['static']['entities']),
            x=torch.tensor(g['nodeRaw'],dtype=torch.float32),edgeAttr=torch.tensor(g['edgeRaw'],dtype=torch.float32),
            globalAttr=torch.tensor(g['globalRaw'],dtype=torch.float32),model=torch.tensor(g['nodeModel']),
            mode=torch.tensor(g['nodeMode']),edgeIndex=torch.tensor(g['edgeIndex']).T.contiguous(),edgeType=torch.tensor(g['edgeType'])))
    return output

def fit_normalizer(graphs, labels):
    targets=[float(y['successfulEffectiveMotionTime_s']) for y in labels if y['timeRegressionMask']]
    if not targets: raise ValueError('no successful training times')
    mean=sum(targets)/len(targets); std=math.sqrt(sum((t-mean)**2 for t in targets)/len(targets)) or 1.
    return dict(node=_stats([g['x'] for g in graphs]),edge=_stats([g['edgeAttr'] for g in graphs]),
                globalAttr=_stats([g['globalAttr'] for g in graphs]),time=dict(mean=mean,std=std,count=len(targets)),
                fitCandidateIds=[g['candidateId'] for g in graphs],validationOrTestFitted=False)

def normalize(graphs, normalizer):
    for g in graphs:
        g['kind']=g['x'][:,:2].clone()
        for k,n in [('x','node'),('edgeAttr','edge'),('globalAttr','globalAttr')]:
            stat=normalizer[n]; g[k]=(g[k]-torch.tensor(stat['mean']))/torch.tensor(stat['std'])
    return graphs

def collate(graphs):
    b={}; offset=0; edges=[]
    for g in graphs:
        edges.append(g['edgeIndex']+offset); offset+=len(g['x'])
    for k in ('x','edgeAttr','model','mode','edgeType','kind'): b[k]=torch.cat([g[k] for g in graphs])
    b['globalAttr']=torch.stack([g['globalAttr'] for g in graphs]); b['edgeIndex']=torch.cat(edges,dim=1)
    b['graphIndex']=torch.repeat_interleave(torch.arange(len(graphs)),torch.tensor([len(g['x']) for g in graphs]))
    b['candidateId']=[g['candidateId'] for g in graphs]
    return b

class PlatformOrderedGNN(nn.Module):
    """Same three message rounds and ordered GRU backbone; two platform target heads."""
    def __init__(self,vocabulary,hidden=24):
        super().__init__()
        self.model_emb=nn.Embedding(len(vocabulary['model']),6); self.mode_emb=nn.Embedding(len(vocabulary['mode']),8)
        self.edge_emb=nn.Embedding(len(vocabulary['edge']),4); self.node_in=nn.Linear(29+14,hidden)
        self.messages=nn.ModuleList(nn.Linear(hidden+17+4,hidden) for _ in range(3))
        self.updates=nn.ModuleList(nn.Linear(hidden*2,hidden) for _ in range(3))
        self.norms=nn.ModuleList(nn.LayerNorm(hidden) for _ in range(3)); self.visit_sequence=nn.GRU(hidden,hidden,batch_first=True)
        self.graph=nn.Sequential(nn.Linear(hidden*3+134,hidden*2),nn.ReLU(),nn.Linear(hidden*2,hidden),nn.ReLU())
        self.time=nn.Linear(hidden,1); self.capture=nn.Linear(hidden,1)

    def forward(self,b):
        h=F.relu(self.node_in(torch.cat((b['x'],self.model_emb(b['model']),self.mode_emb(b['mode'])),1)))
        src,dst=b['edgeIndex']; edge=torch.cat((b['edgeAttr'],self.edge_emb(b['edgeType'])),1)
        degree=torch.zeros(len(h)).index_add(0,dst,torch.ones_like(dst,dtype=h.dtype)).clamp_min(1).unsqueeze(1)
        for message,update,norm in zip(self.messages,self.updates,self.norms):
            msg=F.relu(message(torch.cat((h[src],edge),1))); agg=torch.zeros_like(h).index_add(0,dst,msg)/degree
            h=norm(h+F.relu(update(torch.cat((h,agg),1))))
        pools=[]; count=len(b['candidateId'])
        for kind in (0,1):
            mask=b['kind'][:,kind]; total=torch.zeros(count,h.shape[1]).index_add(0,b['graphIndex'],h*mask[:,None])
            denom=torch.zeros(count).index_add(0,b['graphIndex'],mask).clamp_min(1); pools.append(total/denom[:,None])
        seq=[]
        for i in range(count):
            indices=((b['graphIndex']==i)&(b['kind'][:,1]==1)).nonzero().flatten()
            seq.append(h[indices[b['x'][indices,21].argsort()]])
        _,last=self.visit_sequence(pack_sequence(seq,enforce_sorted=False))
        rep=self.graph(torch.cat((*pools,last[-1],b['globalAttr']),1))
        return dict(time=self.time(rep).squeeze(1),capture=self.capture(rep).squeeze(1))

class GlobalMLP(nn.Module):
    def __init__(self,vocabulary=None,hidden=24):
        super().__init__(); self.net=nn.Sequential(nn.Linear(134,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,2))
    def forward(self,b):
        out=self.net(b['globalAttr']); return dict(time=out[:,0],capture=out[:,1])

def masked_loss(out, labels, stats):
    cm=torch.tensor([y['classificationMask'] for y in labels]); tm=torch.tensor([y['timeRegressionMask'] for y in labels])
    loss=out['capture'].sum()*0+out['time'].sum()*0
    if cm.any():
        target=torch.tensor([float(y['captureLabel'] or 0) for y in labels]); loss=loss+F.binary_cross_entropy_with_logits(out['capture'][cm],target[cm])
    if tm.any():
        target=torch.tensor([((y['successfulEffectiveMotionTime_s'] or stats['mean'])-stats['mean'])/stats['std'] for y in labels])
        loss=loss+F.mse_loss(out['time'][tm],target[tm])
    return loss

@torch.no_grad()
def predict(model, graphs, stats):
    model.eval(); preds=[]
    for start in range(0,len(graphs),32):
        group=graphs[start:start+32]; out=model(collate(group))
        times=out['time'].tolist(); probs=out['capture'].sigmoid().tolist()
        preds.extend(dict(candidateId=g['candidateId'],componentId=g['componentId'],layers=g['layers'],functional=g['functional'],
                          captureProbability=p,predictedSuccessfulTime_s=t*stats['std']+stats['mean']) for g,t,p in zip(group,times,probs))
    return preds

def metrics(predictions, labels):
    valid=[(p,y) for p,y in zip(predictions,labels) if y['classificationMask']]
    times=[(p,y) for p,y in zip(predictions,labels) if y['timeRegressionMask']]
    if not valid: return dict(classified=0,successfulTimes=len(times))
    eps=1e-7; bce=sum(-(y['captureLabel']*math.log(max(eps,min(1-eps,p['captureProbability'])))+(1-y['captureLabel'])*math.log(max(eps,min(1-eps,1-p['captureProbability'])))) for p,y in valid)/len(valid)
    recalls=[]
    for c in (0,1):
        rows=[(p,y) for p,y in valid if y['captureLabel']==c]
        if rows: recalls.append(sum((p['captureProbability']>=.5)==bool(c) for p,y in rows)/len(rows))
    mse=sum((p['predictedSuccessfulTime_s']-y['successfulEffectiveMotionTime_s'])**2 for p,y in times)/len(times) if times else None
    mae=sum(abs(p['predictedSuccessfulTime_s']-y['successfulEffectiveMotionTime_s']) for p,y in times)/len(times) if times else None
    score_groups=defaultdict(list)
    for p,y in valid: score_groups[p['captureProbability']].append(y['captureLabel'])
    positive=sum(y['captureLabel'] for p,y in valid); hits=seen=0; ap=0.
    for score in sorted(score_groups,reverse=True):
        ys=score_groups[score]; found=sum(ys); hits+=found; seen+=len(ys)
        if positive: ap+=(found/positive)*(hits/seen)
    return dict(classified=len(valid),positive=positive,successfulTimes=len(times),bce=bce,
                balancedAccuracy=sum(recalls)/len(recalls),averagePrecision=ap if positive else None,timeMAE_s=mae,timeMSE_s2=mse,timeRMSE_s=math.sqrt(mse) if mse is not None else None)

def report_metrics(predictions,labels):
    result=dict(overall=metrics(predictions,labels),byLayer={})
    for layer in (1,2,3):
        rows=[(p,y) for p,y in zip(predictions,labels) if p['layers']==layer]
        result['byLayer'][str(layer)]=metrics([p for p,y in rows],[y for p,y in rows])
    groups=defaultdict(list)
    for p,y in zip(predictions,labels): groups[p['componentId']].append((p,y))
    selected=[]
    for component,rows in sorted(groups.items()):
        eligible=[(p,y) for p,y in rows if p['captureProbability']>=.5]
        candidates=eligible or rows
        chosen=min(candidates,key=lambda py:(-py[0]['predictedSuccessfulTime_s'] if eligible else -py[0]['captureProbability'],py[0]['candidateId']))
        successful=[y['successfulEffectiveMotionTime_s'] for p,y in rows if y['timeRegressionMask']]
        p,y=chosen
        selected.append(dict(componentId=component,total=len(rows),positiveCandidates=len(successful),selected=p['candidateId'],
                             selectedStatus=y['status'],oracleTime_s=max(successful) if successful else None,
                             regret_s=max(successful)-y['successfulEffectiveMotionTime_s'] if successful and y['timeRegressionMask'] else None))
    result['componentSelection']=selected
    result['rankingScope']='top one among validation candidates only; five inherited components, not global optimum'
    return result

def constant_predictions(graphs,labels):
    valid=[y for y in labels if y['classificationMask']]; p=sum(y['captureLabel'] for y in valid)/len(valid)
    times=[y['successfulEffectiveMotionTime_s'] for y in labels if y['timeRegressionMask']]; t=sum(times)/len(times)
    return [dict(candidateId=g['candidateId'],componentId=g['componentId'],layers=g['layers'],functional=g['functional'],
                 captureProbability=p,predictedSuccessfulTime_s=t) for g in graphs]

def train_one(method,seed,train,train_labels,val,val_labels,vocabulary,normalizer,outdir):
    random.seed(seed); torch.manual_seed(seed)
    model=GlobalMLP() if method=='expanded-global-mlp' else PlatformOrderedGNN(vocabulary)
    optimizer=torch.optim.Adam(model.parameters(),lr=SPEC['learningRate'])
    generator=torch.Generator().manual_seed(seed+617); order=[]; cursor=0; best=float('inf'); best_state=None; history=[]; best_step=None
    for step in range(1,SPEC['steps']+1):
        batch=[]
        while len(batch)<SPEC['batchSize']:
            if cursor==len(order): order=torch.randperm(len(train),generator=generator).tolist(); cursor=0
            n=min(SPEC['batchSize']-len(batch),len(order)-cursor); batch+=order[cursor:cursor+n]; cursor+=n
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss=masked_loss(model(collate([train[i] for i in batch])),[train_labels[i] for i in batch],normalizer['time'])
        if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),SPEC['clipGradient']); optimizer.step()
        if step%SPEC['validationEvery']==0:
            predictions=predict(model,val,normalizer['time']); m=metrics(predictions,val_labels)
            criterion=m['bce']+(m['timeMSE_s2'] or 0)/normalizer['time']['std']**2
            history.append(dict(step=step,criterion=criterion,trainBatchLoss=float(loss.detach()),validation=m))
            if criterion<best:
                best=criterion; best_state=copy.deepcopy(model.state_dict()); best_step=step
            print(method,seed,'step',step,'validation MAE',round(m['timeMAE_s'],4),'BCE',round(m['bce'],4),flush=True)
    model.load_state_dict(best_state); predictions=predict(model,val,normalizer['time'])
    folder=Path(outdir)/method/str(seed); folder.mkdir(parents=True,exist_ok=False)
    checkpoint=folder/'model.pt'; torch.save(dict(state_dict=best_state,method=method,vocabulary=vocabulary,normalizer=normalizer,spec=SPEC),checkpoint)
    loaded=torch.load(checkpoint,map_location='cpu',weights_only=True)
    reload_model=GlobalMLP() if method=='expanded-global-mlp' else PlatformOrderedGNN(loaded['vocabulary'])
    reload_model.load_state_dict(loaded['state_dict']); after=predict(reload_model,val,loaded['normalizer']['time'])
    if predictions!=after: raise ValueError('checkpoint reload prediction mismatch')
    result=dict(method=method,seed=seed,selectedStep=best_step,criterion=best,validation=report_metrics(predictions,val_labels),
                optimizerSteps=SPEC['steps'],checkpointSHA256=file_sha(checkpoint),checkpointReloadParity=True)
    write(folder/'validation-predictions.json',predictions); write(folder/'history.json',history); write(folder/'report.json',result)
    return result

def offline_predict(bundle,inputs):
    loaded=torch.load(bundle,map_location='cpu',weights_only=True)
    graphs=normalize(raw_graphs(inputs,loaded['vocabulary']),loaded['normalizer'])
    model=GlobalMLP() if loaded['method']=='expanded-global-mlp' else PlatformOrderedGNN(loaded['vocabulary'])
    model.load_state_dict(loaded['state_dict'])
    return predict(model,graphs,loaded['normalizer']['time'])
