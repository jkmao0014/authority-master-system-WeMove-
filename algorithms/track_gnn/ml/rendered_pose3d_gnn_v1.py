"""Offline, full cube-pose typed-edge message-passing baseline (no PyG).

The action heads predict ONE observed continuation, not an optimal Q value.
No targets or sample identifiers are accepted by the network input adapter.
"""
import torch
from torch import nn
from torch.nn import functional as F
from rendered_pose3d_features_v1 import NODE_DIM, EDGE_DIM, GLOBAL_DIM, VERSION

EDGE_TYPES = ['entity-to-channel', 'channel-to-entity', 'ordered-next',
              'ordered-previous', 'body-neighbor', 'bearing-below-to-above',
              'bearing-above-to-below']
MODEL_VERSION = 'rendered-pose3d-observed-witness-gnn-v1'


def tensor_graph(g):
    assert g['version'] == VERSION
    x = torch.tensor(g['nodeRaw'], dtype=torch.float32).reshape(-1, NODE_DIM)
    edges = torch.tensor(g['edgeIndex'], dtype=torch.long).reshape(-1, 2)
    attrs = torch.tensor(g['edgeRaw'], dtype=torch.float32).reshape(-1, EDGE_DIM)
    types = torch.tensor([EDGE_TYPES.index(t) for t in g['edgeTypes']], dtype=torch.long)
    global_ = torch.tensor(g['globalRaw'], dtype=torch.float32)
    assert len(x) and len(edges) == len(attrs) == len(types)
    assert global_.shape == (GLOBAL_DIM,)
    assert all(torch.isfinite(t).all() for t in (x, attrs, global_))
    assert not edges.numel() or (edges.min() >= 0 and edges.max() < len(x))
    candidate = g['candidateChannelNode']
    assert candidate is None or 0 <= candidate < len(x)
    return dict(x=x, edges=edges, attrs=attrs, types=types, global_=global_, candidate=candidate)


def batch_graphs(graphs):
    xs, edges, attrs, types, owners, candidates, masks = [], [], [], [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        xs.append(g['x']); edges.append(g['edges']+offset)
        attrs.append(g['attrs']); types.append(g['types'])
        owners.append(torch.full((len(g['x']),), i, dtype=torch.long))
        candidates.append(offset + (g['candidate'] or 0))
        masks.append(float(g['candidate'] is not None))
        offset += len(g['x'])
    return dict(x=torch.cat(xs), edges=torch.cat(edges), attrs=torch.cat(attrs),
                types=torch.cat(types), owners=torch.cat(owners),
                candidates=torch.tensor(candidates), candidate_mask=torch.tensor(masks)[:, None],
                global_=torch.stack([g['global_'] for g in graphs]), size=len(graphs))


class Pose3DGNN(nn.Module):
    def __init__(self, hidden=32, rounds=2):
        super().__init__()
        self.hidden, self.rounds = hidden, rounds
        self.node = nn.Sequential(nn.Linear(NODE_DIM, hidden), nn.SiLU())
        self.relation = nn.Embedding(len(EDGE_TYPES), 8)
        self.messages = nn.ModuleList(nn.Sequential(nn.Linear(hidden+8+EDGE_DIM, hidden),
                                                   nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(rounds))
        self.updates = nn.ModuleList(nn.Sequential(nn.Linear(hidden*2, hidden), nn.SiLU(),
                                                  nn.Linear(hidden, hidden), nn.LayerNorm(hidden)) for _ in range(rounds))
        self.readout = nn.Sequential(nn.Linear(hidden*3+GLOBAL_DIM, hidden*2), nn.SiLU(),
                                     nn.Linear(hidden*2, hidden), nn.SiLU(), nn.Linear(hidden, 4))

    def forward(self, b):
        h = self.node(b['x'])
        src, dst = b['edges'].unbind(1)
        degree = torch.bincount(dst, minlength=len(h)).clamp_min(1)[:, None]
        relation = self.relation(b['types'])
        for message, update in zip(self.messages, self.updates):
            m = message(torch.cat((h[src], relation, b['attrs']), dim=1))
            summed = torch.zeros_like(h).index_add(0, dst, m)
            h = F.silu(h + update(torch.cat((h, summed/degree), dim=1)))
        summed = h.new_zeros((b['size'], self.hidden)).index_add(0, b['owners'], h)
        count = torch.bincount(b['owners'], minlength=b['size'])[:, None]
        candidate = h[b['candidates']]*b['candidate_mask']
        # The sum retains physical body/channel counts; mean and candidate retain local context.
        return self.readout(torch.cat((summed/count, summed/16, candidate, b['global_']), dim=1))


def decoded(output):
    """Columns: route validity/log1p(time), action witness validity/log1p(time)."""
    return dict(routeProbability=output[:, 0].sigmoid(),
                routeMovingTime_s=torch.expm1(F.softplus(output[:, 1])),
                actionProbability=output[:, 2].sigmoid(),
                actionWitnessMovingTime_s=torch.expm1(F.softplus(output[:, 3])))


def supervised_loss(output, targets, task):
    # Task membership and masks are checked outside the network, never fed as features.
    if task in ('route-class', 'action-class'):
        col = 0 if task == 'route-class' else 2
        return F.binary_cross_entropy_with_logits(output[:, col], targets)
    col = 1 if task == 'route-time' else 3
    return F.smooth_l1_loss(F.softplus(output[:, col]), torch.log1p(targets), beta=.1)


def preference_score(output):
    d = decoded(output)
    return d['actionProbability']*d['actionWitnessMovingTime_s']
