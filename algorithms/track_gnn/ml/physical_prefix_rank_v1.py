"""Action-conditioned graph ranker and recorded-success decision metrics."""
import math
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F


def stats(tensors):
    x=torch.cat([t.double().reshape(-1,t.shape[-1]) for t in tensors]);m=x.mean(0);s=x.std(0,unbiased=False)
    s=torch.where(s<1e-8,torch.ones_like(s),s)
    return dict(mean=m.tolist(),std=s.tolist(),count=len(x))


def standardize(x,s):return (x-torch.tensor(s['mean'],dtype=x.dtype))/torch.tensor(s['std'],dtype=x.dtype)


def tensor_graph(raw,aid,vocab):
    return dict(actionId=aid,x=torch.tensor(raw['nodeRaw'],dtype=torch.float32),edge=torch.tensor(raw['edgeRaw'],dtype=torch.float32),
        index=torch.tensor(raw['edgeIndex'],dtype=torch.long).T.contiguous(),
        model=torch.tensor([vocab['model'].index(v) if v in vocab['model'] else 0 for v in raw['nodeModels']]),
        relation=torch.tensor([vocab['edge'].index(v) if v in vocab['edge'] else 0 for v in raw['edgeTypes']]),
        globalRaw=torch.tensor(raw['globalRaw'],dtype=torch.float32),candidate=raw['candidateChannelNode'])


def mlp_raw(g,vocab):
    counts=torch.bincount(g['model'],minlength=len(vocab['model'])).float()/len(g['model'])
    candidate=F.one_hot(g['model'][g['candidate']],num_classes=len(vocab['model'])).float()
    return torch.cat((g['x'].mean(0),g['x'].max(0).values,g['x'][g['candidate']],g['globalRaw'],counts,candidate))


def normalize_graphs(fit,dev,vocab):
    normalizer={k:stats([g[k] for g in fit]) for k in ('x','edge','globalRaw')}
    for g in fit+dev:g['mlp']=mlp_raw(g,vocab)
    normalizer['mlp']=stats([g['mlp'] for g in fit]);normalizer['fitActionIds']=[g['actionId'] for g in fit]
    for g in fit+dev:
        g['global']=standardize(g['globalRaw'],normalizer['globalRaw'])
        g['mlp']=standardize(g['mlp'],normalizer['mlp']);g['x']=standardize(g['x'],normalizer['x']);g['edge']=standardize(g['edge'],normalizer['edge'])
    return normalizer


def collate(graphs):
    xs=[];es=[];indices=[];models=[];relations=[];owners=[];candidates=[];offset=0
    for i,g in enumerate(graphs):
        xs.append(g['x']);es.append(g['edge']);indices.append(g['index']+offset);models.append(g['model']);relations.append(g['relation'])
        owners.append(torch.full((len(g['x']),),i,dtype=torch.long));candidates.append(offset+g['candidate']);offset+=len(g['x'])
    return dict(x=torch.cat(xs),edge=torch.cat(es),index=torch.cat(indices,1),model=torch.cat(models),relation=torch.cat(relations),
        owner=torch.cat(owners),candidate=torch.tensor(candidates),globalAttr=torch.stack([g['global'] for g in graphs]),mlp=torch.stack([g['mlp'] for g in graphs]))


class PrefixRankGNN(nn.Module):
    def __init__(self,vocab,mlp_dim=None):
        super().__init__();h=32
        self.models=nn.Embedding(len(vocab['model']),8);self.relations=nn.Embedding(len(vocab['edge']),4)
        self.input=nn.Linear(24+8,h)
        self.messages=nn.ModuleList(nn.Linear(h+5+4,h) for _ in range(2))
        self.updates=nn.ModuleList(nn.Linear(h*2,h) for _ in range(2))
        self.norms=nn.ModuleList(nn.LayerNorm(h) for _ in range(2))
        self.readout=nn.Sequential(nn.Linear(h*2+63,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,b):
        x=torch.relu(self.input(torch.cat((b['x'],self.models(b['model'])),1)));src,dst=b['index']
        for message,update,norm in zip(self.messages,self.updates,self.norms):
            msg=torch.relu(message(torch.cat((x[src],b['edge'],self.relations(b['relation'])),1)))
            aggregate=torch.zeros_like(x).index_add_(0,dst,msg)
            degree=torch.bincount(dst,minlength=len(x)).clamp_min(1).unsqueeze(1)
            x=norm(x+torch.relu(update(torch.cat((x,aggregate/degree),1))))
        pooled=torch.zeros((len(b['candidate']),32),dtype=x.dtype).index_add_(0,b['owner'],x)
        pooled=pooled/torch.bincount(b['owner']).unsqueeze(1)
        return self.readout(torch.cat((x[b['candidate']],pooled,b['globalAttr']),1)).squeeze(1)


class PrefixRankMLP(nn.Module):
    def __init__(self,vocab,mlp_dim):
        super().__init__();self.net=nn.Sequential(nn.Linear(mlp_dim,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,b):return self.net(b['mlp']).squeeze(1)


def model(kind,vocab,mlp_dim):
    if kind not in ('gnn','mlp'):raise ValueError('unknown model')
    return (PrefixRankGNN if kind=='gnn' else PrefixRankMLP)(vocab,mlp_dim)


def preference_loss(scores,pairs):
    a=torch.tensor([p[0] for p in pairs]);b=torch.tensor([p[1] for p in pairs])
    return F.softplus(-(scores[a]-scores[b])).mean() if pairs else scores.sum()*0


@torch.no_grad()
def predict(net,graphs):
    net.eval();result={}
    for start in range(0,len(graphs),64):
        batch=graphs[start:start+64];values=net(collate(batch)).tolist()
        for g,v in zip(batch,values):
            if not math.isfinite(v):raise ValueError('nonfinite score')
            result[g['actionId']]=v
    return result


def mean(values):return sum(values)/len(values) if values else None


def metrics(scores,groups,targets):
    details=[];micro=[]
    for g in groups:
        pairs=g['successfulObservedPreferences'];rows=[]
        for a,b in pairs:
            delta=scores[a]-scores[b];accuracy=.5 if abs(delta)<=1e-9 else float(delta>0)
            rows.append(dict(accuracy=accuracy,logLoss=math.log1p(math.exp(-abs(delta)))+max(-delta,0)));micro.append(accuracy)
        positive=g['successfulActionIds'];best=max(targets[a]['bestObservedFullRouteTime_s'] for a in positive)
        maximum=max(scores[a] for a in positive);selected=[a for a in positive if abs(scores[a]-maximum)<=1e-9]
        values=[targets[a]['bestObservedFullRouteTime_s'] for a in selected]
        all_max=max(scores[a] for a in g['observedActionIds']);all_selected=[a for a in g['observedActionIds'] if abs(scores[a]-all_max)<=1e-9]
        details.append(dict(stateId=g['stateId'],componentIds=g['componentIds'],prefixVisits=g['prefixVisits'],workspaceLayers=g['workspaceLayers'],
            recordedActions=len(g['observedActionIds']),successfulActions=len(positive),pairs=len(pairs),
            pairAccuracy=mean([x['accuracy'] for x in rows]),pairLogLoss=mean([x['logLoss'] for x in rows]),
            selectedSuccessfulActionIds=selected,observedBestTime_s=best,selectedObservedTime_s=mean(values),
            observedRegret_s=best-mean(values),observedBestHit=sum(abs(v-best)<=1e-9 for v in values)/len(values),
            within005s=sum(best-v<=.05+1e-9 for v in values)/len(values),
            allRecordedSelectionHasSuccessWitness=sum(targets[a]['witnessMask'] for a in all_selected)/len(all_selected)))
    def summary(ds):
        return dict(states=len(ds),pairAccuracy=mean([d['pairAccuracy'] for d in ds]),pairLogLoss=mean([d['pairLogLoss'] for d in ds]),
            observedRegret_s=mean([d['observedRegret_s'] for d in ds]),observedBestHit=mean([d['observedBestHit'] for d in ds]),
            within005s=mean([d['within005s'] for d in ds]),selectedObservedTime_s=mean([d['selectedObservedTime_s'] for d in ds]),
            allRecordedSelectionHasSuccessWitness=mean([d['allRecordedSelectionHasSuccessWitness'] for d in ds]))
    components=sorted({c for d in details for c in d['componentIds']})
    return dict(overall={**summary(details),**dict(pairs=len(micro),pairMicroAccuracy=mean(micro))},
        byComponent={c:summary([d for d in details if c in d['componentIds']]) for c in components},
        byWorkspaceLayers={str(n):summary([d for d in details if d['workspaceLayers']==n]) for n in (2,3,4)},
        details=details,scope='primary chooses only recorded-success actions; secondary records witness availability among all observed actions; neither is physical search success')


def ensemble(members):
    if any(set(m)!=set(members[0]) for m in members):raise ValueError('ensemble action identity')
    return {a:sum(m[a] for m in members)/len(members) for a in members[0]}
