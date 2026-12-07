"""P54-C: explicit observed-label view over unchanged P54-A static features."""
import math
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
import unified_physical_graph as base
import horizon120_protocol_graph as static_codec

VERSION = 'horizon120-observed-entity-visit-graph-p54c-v1'
SOURCE_VERSION = 'horizon120-observed-graph-source-p54c-v1'
LABEL_VERSION = 'ordered-registered-transfers-first-MK-active-scope-120s-diagnostic-p53b-v1'
ROLES = ('train-new', 'validation-new', 'test-sealed-new')
REGRESSIONS = list(base.REGRESSIONS)
NODE_FEATURES, EDGE_FEATURES = base.NODE_FEATURES, base.EDGE_FEATURES
finite = base.finite


def label_values(observation, role, registry):
    finite(observation)
    if observation['reservedRole'] != role or role not in ROLES:
        raise ValueError('observation role')
    status, e = observation['runStatus'], observation.get('evaluation')
    sealed = role == 'test-sealed-new'
    if sealed and (status != 'completed-sealed' or e is not None or observation.get('labelAvailability') != 'sealed-not-opened'):
        raise ValueError('test labels must remain sealed')
    if not sealed and status == 'completed-sealed':
        raise ValueError('sealed role mismatch')
    valid = not sealed and status == 'completed'
    if status not in ('completed', 'completed-sealed', 'not-run', 'execution-error'):
        raise ValueError('unknown execution status')
    if not valid and e is not None:
        raise ValueError('unavailable labels cannot carry outcomes')
    if valid:
        if not isinstance(e, dict) or e.get('labelMask') is not True or not isinstance(e.get('captured'), bool):
            raise ValueError('completed label contract')
        if (e.get('labelVersion') != LABEL_VERSION
                or e.get('observationHorizonSeconds') != 120 or observation.get('executionError') is not None):
            raise ValueError('observed horizon or label version')
        captured = e['captured']; termination = e['termination']
        if termination in ('execution-error', 'not-run'):
            raise ValueError('program errors and not-run are not physical negatives')
        if e['captureLabel'] != int(captured) or (termination == 'captured') != captured or observation['termination'] != termination:
            raise ValueError('capture termination mismatch')
        if any(not isinstance(e.get(k), (int, float)) or isinstance(e[k], bool) or e[k] < 0
               for k in ('effectiveMotionTime', 'trajectoryLength', 'elapsedTime')) or e['elapsedTime'] > 120 + 1e-8 or e['effectiveMotionTime'] > e['elapsedTime'] + 1e-8:
            raise ValueError('physical regression values')
    else:
        captured, termination = False, None
    unknown = termination if valid and termination not in registry['failure'] else None
    censored = bool(valid and e.get('effectiveMotionTimeCensored'))
    raw = [e['effectiveMotionTime'] if captured else None, e['trajectoryLength'] if captured else None,
           e['effectiveMotionTime'] if valid else None, e['trajectoryLength'] if valid else None]
    return dict(classificationRaw=[int(captured) if valid else None, registry['failure'].index(termination if not unknown else 'UNK') if valid else None],
                classificationObservedMask=[valid, valid], classificationLossMask=[valid, valid and unknown is None],
                regressionRaw=raw, regressionMask=[captured, captured, valid, valid],
                regressionLossMask=[captured, captured, valid and not censored, valid and not censored],
                observedTimeCensored=censored, scoreDefined=False, unknownFailureType=unknown,
                labelAvailability='sealed-not-opened' if sealed else 'observed-development' if valid else status)


def graph_from_input(value, registry):
    if value['version'] != SOURCE_VERSION or value['formalTrainingEligible'] is not False:
        raise ValueError('observed source version')
    row, observation = value['geometry'], value['observation']
    if observation['candidateId'] != row['candidateId'] or observation['reservedRole'] != row['reservedRole']:
        raise ValueError('candidate observation correspondence')
    # No observation field enters the old, strict prelabel-only static codec.
    result = static_codec.graph_from_row(row, registry)
    result.update(tensorVersion=VERSION, poolId=row['poolId'], mechanism=row['mechanism'],
                  labels=label_values(observation, row['reservedRole'], registry),
                  observationProvenance={k: observation[k] for k in ('candidateId', 'reservedRole', 'runStatus', 'labelAvailability',
                      'sourcePhysicalContextHash', 'sourceEnvelope', 'sourceEnvelopeSHA256', 'sourceRecordSHA256', 'admission', 'rawSourceFlagsNotRewritten')})
    if result['labels']['unknownFailureType'] is not None:
        result['unknownCategories']['failure'] = [result['labels']['unknownFailureType']]
    validate_graph(result, registry, len(row['static']['basinEvidence']['boundary']), normalized=False)
    return result


def validate_graph(graph, registry, boundary_count, normalized=True):
    finite(graph)
    if graph['tensorVersion'] != VERSION or graph['reservedRole'] not in ROLES:
        raise ValueError('graph version or role')
    # P44's structural validator prohibits classification training by design.
    # Project ONLY its validation view; actual P54-C loss masks remain enabled.
    projection = dict(graph, labels=dict(graph['labels'], classificationLossMask=[False, False]))
    base.validate_graph(projection, registry, boundary_count, normalized=normalized)
    labels = graph['labels']; cls = labels['classificationRaw']; observed = labels['classificationObservedMask']
    if len(labels['regressionLossMask']) != 4 or len(labels['classificationLossMask']) != 2:
        raise ValueError('loss mask dimensions')
    if any(type(m) is not bool for key in ('classificationObservedMask', 'classificationLossMask', 'regressionMask', 'regressionLossMask') for m in labels[key]):
        raise ValueError('mask type')
    if any(loss and not valid for loss, valid in zip(labels['classificationLossMask'], observed, strict=True)) or any(
            loss and not valid for loss, valid in zip(labels['regressionLossMask'], labels['regressionMask'], strict=True)):
        raise ValueError('loss without observed target')
    if observed[0] and (cls[0] not in (0, 1) or not isinstance(cls[1], int) or not 0 <= cls[1] < len(registry['failure'])):
        raise ValueError('classification values')
    captured = observed[0] and cls[0] == 1
    if labels['regressionMask'][:2] != [captured, captured] or labels['regressionMask'][2:] != [observed[0], observed[0]]:
        raise ValueError('successful vs observed regression masks')
    if labels['observedTimeCensored'] and any(labels['regressionLossMask'][2:]):
        raise ValueError('censored targets must not enter exact MSE')
    if graph['reservedRole'] == 'test-sealed-new' and (any(observed) or any(labels['classificationLossMask']) or any(labels['regressionMask'])
            or labels['labelAvailability'] != 'sealed-not-opened'):
        raise ValueError('sealed test graph contains labels')
    return True


def fit_values(values, dim):
    if not values:
        return dict(mean=[0.] * dim, std=[1.] * dim, count=0)
    finite(values)
    mean = [math.fsum(r[i] for r in values) / len(values) for i in range(dim)]
    std = [math.sqrt(math.fsum((r[i] - mean[i]) ** 2 for r in values) / len(values)) for i in range(dim)]
    return dict(mean=mean, std=[s if s > 1e-12 else 1. for s in std], count=len(values))


def fit_normalization(graphs):
    if len(graphs) != 72 or len({g['candidateId'] for g in graphs}) != 72 or any(g['reservedRole'] != 'train-new' or g['tensorVersion'] != VERSION for g in graphs):
        raise ValueError('normalization requires exact72 unique train inputs only')
    if {g['labels']['classificationRaw'][0] for g in graphs} != {0, 1} or any(not all(g['labels']['classificationObservedMask']) for g in graphs):
        raise ValueError('both valid training capture classes required')
    result = dict(version=VERSION, fitRole='train-new', candidateIds=[g['candidateId'] for g in graphs], validationOrTestUsed=False,
                  populationStd=True, nodeWeighting='each training node once', edgeWeighting='each training edge once',
                  node=fit_values([r for g in graphs for r in g['nodeRaw']], 29), edge=fit_values([r for g in graphs for r in g['edgeRaw']], 17),
                  global_=fit_values([g['globalRaw'] for g in graphs], 136),
                  regression=[fit_values([[g['labels']['regressionRaw'][i]] for g in graphs if g['labels']['regressionLossMask'][i]], 1) for i in range(4)],
                  classificationLossEnabled=True, classificationReason='both classes in frozen train-only observations')
    result['global'] = result.pop('global_'); finite(result); return result


def normalize(graph, parameters):
    finite(parameters)
    if parameters['version'] != VERSION or parameters['fitRole'] != 'train-new' or parameters['validationOrTestUsed'] is not False:
        raise ValueError('normalization provenance')
    def transform(values, params):
        if any(s <= 0 for s in params['std']):
            raise ValueError('nonpositive normalization std')
        return [(x - m) / s for x, m, s in zip(values, params['mean'], params['std'], strict=True)]
    result = deepcopy(graph)
    result.update(x=[transform(r, parameters['node']) for r in graph['nodeRaw']], edgeAttr=[transform(r, parameters['edge']) for r in graph['edgeRaw']],
                  globalAttr=transform(graph['globalRaw'], parameters['global']))
    result['labels']['regressionStandardized'] = [transform([v], p)[0] if mask else None for v, mask, p in zip(
        graph['labels']['regressionRaw'], graph['labels']['regressionMask'], parameters['regression'], strict=True)]
    finite(result); return result


def collate(graphs):
    batch = base.collate_graphs(graphs)
    batch['regressionLossMask'] = torch.tensor([g['labels']['regressionLossMask'] for g in graphs], dtype=torch.bool)
    batch['observedTimeCensored'] = torch.tensor([g['labels']['observedTimeCensored'] for g in graphs], dtype=torch.bool)
    for key in ('reservedRole', 'poolId', 'mechanism'):
        batch[key] = [g[key] for g in graphs]
    for value in batch.values():
        if isinstance(value, torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('nonfinite batch')
    return batch


class Horizon120InterfaceGNN(base.UnifiedInterfaceGNN):
    """Same small message-passing architecture; new observed-label task version."""


class Horizon120InterfaceMLP(nn.Module):
    def __init__(self, registry, global_dim=136, hidden=24):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(global_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.regression, self.capture, self.failure = nn.Linear(hidden, 4), nn.Linear(hidden, 1), nn.Linear(hidden, len(registry['failure']))

    def forward(self, batch):
        h = self.encoder(batch['globalAttr'])
        return dict(regression=self.regression(h), capture=self.capture(h).squeeze(1), failure=self.failure(h))


def multitask_loss(output, batch):
    if any(role == 'test-sealed-new' for role in batch['reservedRole']):
        raise ValueError('sealed test inputs cannot be used for loss')
    if not batch['classificationLossMask'].any() and not batch['regressionLossMask'].any():
        raise ValueError('no valid observed training targets')
    terms = {}
    for i in range(4):
        mask = batch['regressionLossMask'][:, i]
        terms[REGRESSIONS[i]] = F.mse_loss(output['regression'][mask, i], batch['regression'][mask, i]) if mask.any() else output['regression'][:, i].sum() * 0
    mask = batch['classificationLossMask'][:, 0]
    terms['capture'] = F.binary_cross_entropy_with_logits(output['capture'][mask], batch['classification'][mask, 0].float()) if mask.any() else output['capture'].sum() * 0
    mask = batch['classificationLossMask'][:, 1]
    terms['failure'] = F.cross_entropy(output['failure'][mask], batch['classification'][mask, 1]) if mask.any() else output['failure'].sum() * 0
    loss = sum(terms[k] for k in REGRESSIONS) + terms['capture'] + .1 * terms['failure']
    if not torch.isfinite(loss):
        raise ValueError('nonfinite multitask loss')
    return loss, {k: float(v.detach()) for k, v in terms.items()}
