"""57-dimension node-input GNN, matched padding control and static-only feature ablations."""
import torch
from torch import nn
from platform_training import PlatformOrderedGNN,normalize
from train_three_layer_repair import raw_graphs as base_graphs
from platform_drop_context_graph_v4 import graph_from_row,static_drop_contexts,NODE_FEATURES,PORT_FEATURES
ARMS=('padded-v3','ports-only','prefix-only','ports-and-prefix')

class DropContextGNN(PlatformOrderedGNN):
    def __init__(self,vocabulary,hidden=24):
        super().__init__(vocabulary,hidden)
        self.node_in=nn.Linear(NODE_FEATURES+14,hidden)

def raw_graphs(rows,vocabulary):
    graphs=base_graphs(rows,vocabulary,graph_from_row)
    for r,g in zip(rows,graphs):
        indices=set(static_drop_contexts(r['static']));offset=len(r['static']['entities'])
        g['dropContextMask']=torch.tensor([i>=offset and i-offset in indices for i in range(len(g['x']))],dtype=torch.bool)
    return graphs

def normalized_graphs(graphs,stats):
    normalize(graphs,stats)
    for g in graphs:g['x'][~g['dropContextMask'],29:]=0.
    return graphs

def ablate(graphs,arm):
    if arm not in ARMS:raise ValueError('unknown feature arm')
    out=[];split=29+len(PORT_FEATURES)
    for g in graphs:
        item={**g,'x':g['x'].clone()}
        if arm in ('padded-v3','prefix-only'):item['x'][:,29:split]=0.
        if arm in ('padded-v3','ports-only'):item['x'][:,split:]=0.
        out.append(item)
    return out
