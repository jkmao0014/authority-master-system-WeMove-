"""Matched readout heads: same GNN and parameter count, static summary on or off."""
import torch
from torch import nn
from drop_context_ablation import DropContextGNN
from train_three_layer_repair import collate as graph_collate

ARMS=('zero-shortcut','local-shortcut')

class LocalShortcutGNN(DropContextGNN):
    def __init__(self,vocabulary,hidden=24):
        super().__init__(vocabulary,hidden)
        # Parent forward returns its graph representation in the capture slot.
        # No copy of message-passing or GRU code is needed.
        self.capture=nn.Identity()
        self.readout=nn.Sequential(nn.Linear(hidden+85,32),nn.ReLU(),nn.Linear(32,1))
        self.time.requires_grad_(False)

    def forward(self,b):
        base=super().forward(b)
        local=b['localContext']
        if local.shape!=(len(b['candidateId']),85):raise ValueError('route context shape')
        return dict(time=base['time'],capture=self.readout(torch.cat((base['capture'],local),1)).squeeze(1))

def attach_context(graphs,contexts,arm):
    if arm not in ARMS or contexts.shape!=(len(graphs),85):raise ValueError('context arm/shape')
    return [{**g,'localContext':c.clone() if arm=='local-shortcut' else torch.zeros_like(c)} for g,c in zip(graphs,contexts)]

def collate(graphs):
    b=graph_collate(graphs);b['localContext']=torch.stack([g['localContext'] for g in graphs]);return b

@torch.no_grad()
def predict(net,graphs,frozen):
    if [g['candidateId'] for g in graphs]!=[p['candidateId'] for p in frozen]:raise ValueError('time identity/order')
    net.eval();scores=[]
    for start in range(0,len(graphs),32):scores+=net(collate(graphs[start:start+32]))['capture'].sigmoid().tolist()
    return [{**p,'captureProbability':q} for p,q in zip(frozen,scores)]
