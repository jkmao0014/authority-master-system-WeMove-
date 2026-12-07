"""P54-U: unchanged physical features, labelled evaluation split, TRAIN-only losses."""
from copy import deepcopy
import torch
import physical120_graph as prior
import horizon120_observed_graph as observed

VERSION = 'physical120-validation36-observed-graph-p54u-v1'
SOURCE_VERSION = 'physical120-validation36-observed-source-p54u-v1'
ROLES = prior.ROLES
REGRESSIONS = prior.REGRESSIONS


def graph_from_input(value, registry):
    if (value['version'] != SOURCE_VERSION or value['trainingAuthorized'] is not False
            or value['formalTrainingEligible'] is not False or value['graphPreparationEligible'] is not True):
        raise ValueError('P54U source admission/version')
    row, obs = value['geometry'], value['observation']
    if row['reservedRole'] not in ROLES or (obs['candidateId'], obs['reservedRole']) != (row['candidateId'], row['reservedRole']):
        raise ValueError('P54U ID/role binding; test forbidden')
    if (obs['sourceDiagnosticOnly'] is not True or obs['sourceTrainingEligible'] is not False
            or obs['sourceFormalTrainingEligible'] is not False or obs['rawSourceFlagsNotRewritten'] is not True):
        raise ValueError('P54U raw diagnostic flags changed')
    result = prior.static.graph_from_row(row, registry)
    result.update(tensorVersion=VERSION, poolId=row['poolId'], mechanism=row['mechanism'], componentId=value['componentId'],
                  labels=observed.label_values(obs, row['reservedRole'], registry), observationProvenance=deepcopy(obs),
                  graphPreparationEligible=True, trainingAuthorized=False, effectiveLabelSemantics=observed.LABEL_VERSION,
                  inheritedPrelabelMetadata=row['provenance']['labelSemanticsVersion'] != observed.LABEL_VERSION,
                  labelUsage='train-only-smoke' if row['reservedRole'] == 'train-new' else 'evaluation-only-no-backward')
    if result['labels']['unknownFailureType'] is not None:
        result['unknownCategories']['failure'] = [result['labels']['unknownFailureType']]
    validate_graph(result, registry, len(row['static']['basinEvidence']['boundary']), normalized=False)
    return result


def validate_graph(graph, registry, boundary_count, normalized=True):
    if (graph['tensorVersion'] != VERSION or graph['reservedRole'] not in ROLES or graph['trainingAuthorized'] is not False
            or graph['formalTrainingEligible'] is not False):
        raise ValueError('P54U graph version/role/admission')
    observed.validate_graph(dict(graph, tensorVersion=observed.VERSION), registry, boundary_count, normalized)
    obs = graph['observationProvenance']
    if (obs['candidateId'], obs['reservedRole']) != (graph['candidateId'], graph['reservedRole']):
        raise ValueError('P54U observation identity')
    expected = observed.label_values(obs, graph['reservedRole'], registry)
    if any(graph['labels'][key] != val for key, val in expected.items()):
        raise ValueError('P54U raw labels/masks differ from source observation')
    return True


def prove_train_normalization(graphs, frozen):
    # Recompute only the original TRAIN120 as an equality proof, never fit on VAL.
    if any(g['tensorVersion'] != VERSION for g in graphs):
        raise ValueError('P54U normalization proof version')
    fitted = prior.fit_normalization([dict(g, tensorVersion=prior.VERSION) for g in graphs])
    if fitted != frozen:
        raise ValueError('P54U original TRAIN120 normalizer changed')
    return True


def normalize(graph, parameters):
    if graph['tensorVersion'] != VERSION or parameters['version'] != prior.VERSION:
        raise ValueError('P54U frozen normalizer version')
    # Version projection is an in-memory math compatibility view, not a rewritten artifact.
    return observed.normalize(graph, dict(parameters, version=observed.VERSION))


def collate(graphs):
    if not graphs or any(g['tensorVersion'] != VERSION or g['reservedRole'] not in ROLES for g in graphs):
        raise ValueError('P54U batch version/role')
    if len({g['reservedRole'] for g in graphs}) != 1:
        raise ValueError('P54U mixed-role batch forbidden')
    batch = observed.collate(graphs)
    batch['componentId'] = [g['componentId'] for g in graphs]
    return batch


class ObservedValidationInterfaceGNN(prior.Physical120InterfaceGNN):
    """Untrained interface model; no optimizer or weight export here."""


def multitask_loss(output, batch):
    if any(role != 'train-new' for role in batch['reservedRole']):
        raise ValueError('P54U validation cannot participate in training loss/backward')
    return observed.multitask_loss(output, batch)


def paired_time_loss(output, batch, pairs):
    if any(p.get('reservedRole', 'train-new') != 'train-new' for p in pairs):
        raise ValueError('P54U validation pairs forbidden in training')
    return prior.paired_time_loss(output, batch, pairs)


def evaluation_forward(model, batch):
    if not batch['reservedRole'] or any(role != 'validation-new' for role in batch['reservedRole']):
        raise ValueError('P54U evaluation requires validation batch')
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            output = model(batch)
        if any(v.requires_grad or not torch.isfinite(v).all() for v in output.values()):
            raise ValueError('P54U validation output gradients/nonfinite')
        return output
    finally:
        model.train(was_training)
