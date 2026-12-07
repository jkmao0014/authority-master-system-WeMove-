"""Pair batching and smoke only. No optimizer steps or saved weights."""
from pathlib import Path
from dataclasses import dataclass
import json
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from ideal_motion_graph_v1 import collate,IdealMotionGNN,read_json,read_jsonl,write_json,sha256_file,set_seed
from prepare_ideal_length_graph_v2 import verify

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'ml/data/phase6-ideal-conditional-development/v2'
PAIRS=ROOT/'ml/data/phase6-ideal-conditional-pairs/v2'
OUT=ROOT/'ml/data/phase6-ideal-conditional-interface/v2'

class PairDataset(Dataset):
    def __init__(self,split):
        if split not in ['train','validation']:raise ValueError('test-closed')
        verify(DATA);verify(PAIRS)
        self.graphs={g['sampleId']:g for g in read_jsonl(DATA/'graphs.jsonl')}
        self.rows=[p for p in read_jsonl(PAIRS/'pairs.jsonl') if p['split']==split]
        for p in self.rows:
            a,b=[self.graphs[p[k]] for k in ['winnerSampleId','loserSampleId']]
            if a['split']!=split or b['split']!=split or a['taskId']!=b['taskId'] or len(a['nodeFeatures'])!=len(b['nodeFeatures']):raise ValueError('pair-context-mismatch')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        p=self.rows[i];return p,self.graphs[p['winnerSampleId']],self.graphs[p['loserSampleId']]

def collate_pairs(items):
    unique={}
    for _,a,b in items:
        unique.setdefault(a['sampleId'],a);unique.setdefault(b['sampleId'],b)
    ids=list(unique);lookup={id:i for i,id in enumerate(ids)}
    return {'graphs':collate(list(unique.values())),'winners':torch.tensor([lookup[a['sampleId']] for _,a,_ in items]),'losers':torch.tensor([lookup[b['sampleId']] for _,_,b in items]),'pairs':[p for p,_,_ in items]}

def loader(split,seed=20261007,batch_size=32):
    return DataLoader(PairDataset(split),batch_size=batch_size,shuffle=split=='train',generator=torch.Generator().manual_seed(seed),collate_fn=collate_pairs)

class ConditionalModel(nn.Module):
    def __init__(self,kind='gnn'):
        super().__init__();self.kind=kind
        if kind=='gnn':
            self.network=IdealMotionGNN(21,4,16,hidden=32,layers=2);self.network.head[-1]=nn.Linear(32,4)
        elif kind=='mlp':self.network=nn.Sequential(nn.Linear(58,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,4))
        else:raise ValueError('unknown-model')
    def forward(self,batch):
        if self.kind=='gnn':return self.network(batch)
        means=torch.stack([batch.nodes[batch.node_batch==i].mean(0) for i in range(len(batch.records))]);last=torch.stack([batch.nodes[batch.node_batch==i][-1] for i in range(len(batch.records))])
        return self.network(torch.cat([means,last,batch.global_features],1))

def pair_loss(output,batch):
    values=nn.functional.softplus(output[batch['losers'],3]-output[batch['winners'],3])
    groups={}
    for i,p in enumerate(batch['pairs']):groups.setdefault((p['taskId'],p['prefixDepth']),[]).append(i)
    return torch.stack([values[indices].mean() for indices in groups.values()]).mean()

def smoke():
    if OUT.exists():raise ValueError('output-exists')
    set_seed(20261007);batch=next(iter(loader('train')))
    repeat=next(iter(loader('train')))
    if [p['pairId'] for p in batch['pairs']]!=[p['pairId'] for p in repeat['pairs']]:raise ValueError('shuffle-nondeterministic')
    a=[p['pairId'] for b in loader('validation') for p in b['pairs']];b=[p['pairId'] for b in loader('validation',seed=1) for p in b['pairs']]
    if a!=b:raise ValueError('validation-order')
    reports=[]
    for kind in ['gnn','mlp']:
        set_seed(20261007);model=ConditionalModel(kind);output=model(batch['graphs']);loss=pair_loss(output,batch);loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
        if output.shape!=(len(batch['graphs'].records),4) or not torch.isfinite(output).all() or not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):raise ValueError('nonfinite-smoke')
        reports.append({'kind':kind,'outputShape':list(output.shape),'loss':float(loss.detach()),'finiteGradients':True})
    # Pair ordering has a positive, monotonic loss and no target-length proxy.
    synthetic=torch.zeros(2,4,requires_grad=True);sb={'winners':torch.tensor([0]),'losers':torch.tensor([1]),'pairs':[{'taskId':'s','prefixDepth':3}]};l=pair_loss(synthetic,sb);l.backward()
    if not (synthetic.grad[0,3]<0 and synthetic.grad[1,3]>0):raise ValueError('rank-gradient-direction')
    report={'trainPairs':len(PairDataset('train')),'validationPairs':len(PairDataset('validation')),'batchPairs':len(batch['pairs']),'uniqueBatchGraphs':len(batch['graphs'].records),'models':reports,'fixedShuffle':True,'validationOrderFixed':True,'rankingGradientCorrect':True,'optimizerSteps':0,'weightsSaved':False,'trainingPerformed':False,'testUsed':False,'formalTrainingEligible':False}
    OUT.mkdir(parents=True);write_json(OUT/'smoke-report.json',report);write_json(OUT/'manifest.json',{'dataManifestHash':sha256_file(DATA/'manifest.json'),'pairManifestHash':sha256_file(PAIRS/'manifest.json'),'codeHashes':{'ml/ideal_conditional_pair_interface.py':sha256_file(Path(__file__)),'ml/ideal_motion_graph_v1.py':sha256_file(ROOT/'ml/ideal_motion_graph_v1.py')},'files':{'smoke-report.json':sha256_file(OUT/'smoke-report.json')}});print(json.dumps(report))

if __name__=='__main__':smoke()
