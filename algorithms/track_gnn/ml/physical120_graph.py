"""P54-Q observed graph interface; no optimizer, no model selection."""
from copy import deepcopy
import torch
import torch.nn.functional as F
import unified_physical_graph as base
import horizon120_observed_graph as observed
import physical120_static_graph as static

VERSION = 'physical120-observed-entity-visit-graph-p54q-v1'
SOURCE_VERSION = 'physical120-graph-preparation-source-p54q-v1'
ROLES = ('train-new', 'validation-new')
REGRESSIONS = observed.REGRESSIONS
NODE_FEATURES, EDGE_FEATURES = base.NODE_FEATURES, base.EDGE_FEATURES
finite = base.finite


def graph_from_input(value, registry):
    if value['version'] != SOURCE_VERSION or value['formalTrainingEligible'] is not False or value['trainingAuthorized'] is not False:
        raise ValueError('P54Q source/admission contract')
    row, obs = value['geometry'], value['observation']
    if row['reservedRole'] not in ROLES or (obs['candidateId'], obs['reservedRole']) != (row['candidateId'], row['reservedRole']):
        raise ValueError('P54Q ID/role binding')
    if row['reservedRole'] == 'train-new':
        if obs['runStatus'] != 'completed' or obs['sourceDiagnosticOnly'] is not True or obs['sourceTrainingEligible'] is not False or obs['sourceFormalTrainingEligible'] is not False:
            raise ValueError('P54Q raw diagnostic flags changed')
    elif obs['runStatus'] != 'not-run' or obs['evaluation'] is not None:
        raise ValueError('P54Q validation labels not authorized')
    graph = static.graph_from_row(row, registry)
    graph.update(tensorVersion=VERSION, poolId=row['poolId'], mechanism=row['mechanism'], componentId=value['componentId'],
                 labels=observed.label_values(obs, row['reservedRole'], registry), observationProvenance=deepcopy(obs),
                 graphPreparationEligible=True, trainingAuthorized=False,
                 effectiveLabelSemantics=observed.LABEL_VERSION,
                 inheritedPrelabelMetadata=row['provenance']['labelSemanticsVersion'] != observed.LABEL_VERSION)
    if graph['labels']['unknownFailureType'] is not None:
        graph['unknownCategories']['failure'] = [graph['labels']['unknownFailureType']]
    validate_graph(graph, registry, len(row['static']['basinEvidence']['boundary']), normalized=False)
    return graph


def validate_graph(graph, registry, boundary_count, normalized=True):
    if graph['tensorVersion'] != VERSION or graph['reservedRole'] not in ROLES or graph['trainingAuthorized'] is not False:
        raise ValueError('P54Q graph version/role')
    # Validation-only projection into an unchanged structural/mask validator.
    observed.validate_graph(dict(graph, tensorVersion=observed.VERSION), registry, boundary_count, normalized)
    labels = graph['labels']
    if graph['reservedRole'] == 'validation-new' and (any(labels['classificationObservedMask']) or any(labels['regressionMask']) or labels['labelAvailability'] != 'not-run'):
        raise ValueError('P54Q unlabelled validation masks')
    return True


def fit_normalization(graphs):
    if len(graphs) != 120 or len({g['candidateId'] for g in graphs}) != 120 or any(g['reservedRole'] != 'train-new' or g['tensorVersion'] != VERSION for g in graphs):
        raise ValueError('P54Q exact120 TRAIN-only normalization')
    result = dict(version=VERSION, fitRole='train-new', candidateIds=[g['candidateId'] for g in graphs], validationOrTestUsed=False,
                  populationStd=True, node=observed.fit_values([r for g in graphs for r in g['nodeRaw']], 29),
                  edge=observed.fit_values([r for g in graphs for r in g['edgeRaw']], 17),
                  regression=[observed.fit_values([[g['labels']['regressionRaw'][i]] for g in graphs if g['labels']['regressionLossMask'][i]], 1) for i in range(4)])
    result['global'] = observed.fit_values([g['globalRaw'] for g in graphs], 136)
    finite(result)
    return result


def normalize(graph, parameters):
    if graph['tensorVersion'] != VERSION or parameters['version'] != VERSION:
        raise ValueError('P54Q normalization version')
    # Same frozen mathematical transform, without modifying original params or graph.
    return observed.normalize(graph, dict(parameters, version=observed.VERSION))


def collate(graphs):
    if not graphs or any(g['tensorVersion'] != VERSION for g in graphs):
        raise ValueError('P54Q batch contract')
    result = observed.collate(graphs)
    result['componentId'] = [g['componentId'] for g in graphs]
    return result


class Physical120InterfaceGNN(base.UnifiedInterfaceGNN):
    """One message-passing layer, separate entity/visit pooling; smoke use only."""


def multitask_loss(output, batch):
    if any(role != 'train-new' for role in batch['reservedRole']):
        raise ValueError('P54Q losses are TRAIN-only')
    return observed.multitask_loss(output, batch)


def paired_time_loss(output, batch, pairs):
    """Observed successful-time ranking only; unavailable/failed pairs never negative."""
    if any(role != 'train-new' for role in batch['reservedRole']):
        raise ValueError('P54Q pair role')
    ids = {cid: i for i, cid in enumerate(batch['candidateId'])}
    terms = []
    for pair in pairs:
        if not pair['rankingLabelMask'] or not all(cid in ids for cid in pair['candidateIds']):
            continue
        a, b = [ids[cid] for cid in pair['candidateIds']]
        if (not batch['regressionLossMask'][[a, b], 0].all() or pair['rankingTarget'] not in (-1, 1)
                or batch['componentId'][a] != batch['componentId'][b] or batch['componentId'][a] != pair['componentId']):
            raise ValueError('P54Q invalid successful pair mask/component')
        gap = float(batch['regression'][a, 0] - batch['regression'][b, 0])
        if gap * pair['rankingTarget'] <= 0:
            raise ValueError('P54Q pair direction differs from targets')
        terms.append(F.softplus(-pair['rankingTarget'] * (output['regression'][a, 0] - output['regression'][b, 0])))
    return (torch.stack(terms).mean() if terms else output['regression'].sum() * 0), len(terms)
