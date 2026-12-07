"""Raw, masked protocol inputs only. Not an observed-label training dataset."""
from copy import deepcopy
import torch
from torch.utils.data import Dataset,DataLoader
from extended_scope_graph import collate_raw
from horizon120_protocol_graph import VERSION

ROLES=('train-new','validation-new','test-sealed-new')


class ProtocolInputDataset(Dataset):
    def __init__(self,graphs,role):
        if role not in ROLES or len({g['candidateId'] for g in graphs})!=len(graphs):
            raise ValueError('P54A role or duplicate ID')
        if any(g['tensorVersion']!=VERSION or g['reservedRole'] not in ROLES
               or any(g['labels']['regressionMask']) or any(g['labels']['classificationObservedMask']) for g in graphs):
            raise ValueError('P54A prelabel dataset cannot admit observations')
        self.graphs=deepcopy([g for g in graphs if g['reservedRole']==role])
        if not self.graphs: raise ValueError('P54A empty role')
        self.role=role

    def __len__(self): return len(self.graphs)
    def __getitem__(self,index): return self.graphs[index]


def make_protocol_loader(dataset,batch_size=8,seed=20261023,shuffle=False):
    if shuffle: raise ValueError('P54A prelabel checks preserve frozen order')
    return DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,
                      generator=torch.Generator().manual_seed(seed),collate_fn=collate_raw)
