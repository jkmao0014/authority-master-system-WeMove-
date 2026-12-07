"""Route-level diagnostic controls. Inputs contain planned geometry only."""
from collections import defaultdict
import torch
from torch import nn
from platform_drop_context_graph_v4 import static_drop_contexts, PORT_FEATURES, PREFIX_FEATURES
from platform_candidate_graph_v3 import graph_from_row
from platform_training import _stats

ARMS = ('local-logistic', 'local-mlp', 'global-local-mlp')
CONTEXT_NAMES = PORT_FEATURES + PREFIX_FEATURES
FEATURE_NAMES = ['dropCountOver8'] + [f'{pool}:{name}' for pool in ('first','mean','max') for name in CONTEXT_NAMES]

def aggregate_contexts(contexts):
    rows = [contexts[i] for i in sorted(contexts)]
    if not rows:
        return [0.] * 85
    if any(len(r) != 28 for r in rows):
        raise ValueError('context dimension')
    return [len(rows)/8] + rows[0] + [sum(r[k] for r in rows)/len(rows) for k in range(28)] + [max(r[k] for r in rows) for k in range(28)]

def features(rows, vocabulary):
    # v3 runs all geometry/stock/static-only guards even for local-only arms.
    return torch.tensor([aggregate_contexts(static_drop_contexts(r['static'])) + graph_from_row(r, vocabulary)['globalRaw'] for r in rows], dtype=torch.float32)

def fit_stats(x, rows):
    return dict(**_stats([x]), fitCandidateIds=[r['candidateId'] for r in rows], internalValidationOrTestFitted=False)

def normalize_features(x, stats):
    return (x-torch.tensor(stats['mean']))/torch.tensor(stats['std'])

class LocalStaticClassifier(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('unknown arm')
        self.arm=arm; size=219 if arm=='global-local-mlp' else 85
        self.net=nn.Linear(size,1) if arm=='local-logistic' else nn.Sequential(nn.Linear(size,32), nn.ReLU(), nn.Linear(32,1))

    def forward(self, x):
        return self.net(x if self.arm=='global-local-mlp' else x[:,:85]).squeeze(-1)

def weighted_loss(logits, labels, weights):
    mask=torch.tensor([y['classificationMask'] for y in labels])
    if not mask.any():
        return logits.sum()*0
    targets=torch.tensor([float(y['captureLabel'] or 0) for y in labels])
    losses=nn.functional.binary_cross_entropy_with_logits(logits[mask], targets[mask], reduction='none')
    return (losses*torch.tensor(weights)[mask]).mean()

def predict(net, x, frozen):
    if len(x)!=len(frozen):
        raise ValueError('prediction length')
    net.eval()
    with torch.no_grad():
        scores=net(x).sigmoid().tolist()
    return [{**r, 'captureProbability':q} for r,q in zip(frozen,scores)]

def collision_audit(x, labels):
    """Exact float32 representation collisions on fit labels only, not a Bayes bound."""
    groups=defaultdict(list)
    for row,y in zip(x.tolist(), labels):
        if y['classificationMask']:
            groups[tuple(row)].append(y)
    mixed=[]
    for ys in groups.values():
        positive=sum(y['captureLabel']==1 for y in ys); negative=len(ys)-positive
        if positive and negative:
            mixed.append(dict(positive=positive,negative=negative,candidateIds=[y['candidateId'] for y in ys]))
    return dict(distinctVectors=len(groups),mixedGroups=len(mixed),mixedRows=sum(v['positive']+v['negative'] for v in mixed),
                minimumUnweightedFitErrors=sum(min(v['positive'],v['negative']) for v in mixed),groups=mixed,
                meaning='lower bound on decided fit errors for deterministic classifiers of this exact compressed representation; no population claim')
