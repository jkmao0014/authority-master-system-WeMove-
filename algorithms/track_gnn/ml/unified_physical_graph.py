"""P44 entity/ordered-visit graph codec; CPU input smoke only, no training loop."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'unified-physical-entity-visit-graph-p44-v1'
SEED = 20261022
ROLES = ('train-new', 'validation-new')
STOCK = [f'{i}.glb' for i in range(1, 13)] + ['MK.glb']
REGRESSIONS = ['successfulEffectiveMotionTime', 'successfulTrajectoryLength', 'observedEffectiveMotionTime', 'observedTrajectoryLength']
NODE_FEATURES = ['isEntity', 'isVisit', 'x', 'y', 'z', 'relativeX', 'relativeY', 'relativeZ', 'sinRotation', 'cosRotation',
                 'inputX', 'inputY', 'inputZ', 'outputX', 'outputY', 'outputZ', 'inputDirX', 'inputDirZ', 'outputDirX', 'outputDirZ',
                 'baseLayer', 'sequenceIndex', 'normalizedSequencePosition', 'isStart', 'isMK', 'isSupport', 'plannedEntityVisitCount', 'hasInput', 'hasOutput']
EDGE_FEATURES = ['deltaX', 'deltaY', 'deltaZ', 'portDistance', 'heightDelta', 'directionErrorDegrees', 'hardConstraintKnown',
                 'hardConstraintPassed', 'forwardSequence', 'requiresAirborne', 'regionKnown', 'minX', 'maxX', 'minY', 'maxY', 'minZ', 'maxZ']
PHYSICS_KEYS = ['cellSize', 'gravityCells', 'friction', 'restitution', 'mass', 'radiusCells', 'initialSpeedCells', 'linearDamping',
                'angularDamping', 'timeStep', 'maxTime', 'stallWait', 'speedThreshold', 'gateHorizontalTolerance', 'gateHeightTolerance',
                'captureRadius', 'captureHeightTolerance', 'startInsetCells', 'startRadiusLift']
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def encode(value):
    return (stable(value) + '\n').encode('utf8')


def sha(value):
    return hashlib.sha256(encode(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('nonfinite numeric value')
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite(child)


def global_features(boundary_count):
    return (['workspaceCols', 'workspaceRows', 'workspaceLayers'] + ['inventory:' + m for m in STOCK] + ['used:' + m for m in STOCK]
            + ['functionalEntityMaximum', 'functionalEntities', 'supportEntities', 'orderedVisits', 'plannedReusedEntities', 'functionalInventoryUtilization']
            + ['physics:' + k for k in PHYSICS_KEYS] + ['initialX', 'initialY', 'initialZ', 'initialVelocityX', 'initialVelocityY', 'initialVelocityZ']
            + ['basinFloorHeight', 'basinCaptureRadius', 'basinHeightTolerance', 'basinFloorContactTolerance', 'basinBallRadius', 'basinBoundaryCount']
            + [f'basinBoundary:{i}:{axis}' for i in range(boundary_count) for axis in ('x', 'z')])


def validate_roles(source):
    rows, reservation = source['rows'], source['reservation']
    ids = [r['candidateId'] for r in rows]
    if len(ids) != 60 or len(set(ids)) != 60 or set(ids) != set(reservation['assignments']):
        raise ValueError('exact60 correspondence')
    owners = {}
    for r in rows:
        role = r['reservedRole']
        if role not in ROLES or reservation['assignments'][r['candidateId']] != role:
            raise ValueError('inherited role changed')
        for key in ('taskId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId'):
            for val in (r.get(key), (r.get('ancestry') or {}).get(key)):
                if val and owners.setdefault(key + ':' + val, role) != role:
                    raise ValueError('lineage leakage: ' + key)
        parent = (r.get('ancestry') or {}).get('candidateId')
        if parent and reservation['assignments'].get(parent) != role:
            raise ValueError('parent-child leakage')
    if Counter(r['reservedRole'] for r in rows) != {'train-new': 46, 'validation-new': 14}:
        raise ValueError('46/14 reservation changed')
    groups = reservation['groups']
    if len(groups) != 24 or sum(g['role'] == 'validation-new' for g in groups) != 7:
        raise ValueError('structural groups changed')
    grouped = [i for g in groups for i in g['candidateIds']]
    if len(grouped) != 60 or set(grouped) != set(ids) or len(set(grouped)) != 60:
        raise ValueError('group coverage')
    for g in groups:
        if any(reservation['assignments'][i] != g['role'] for i in g['candidateIds']):
            raise ValueError('group crosses roles')
    return True


def load_source(directory):
    directory = Path(directory).resolve()
    if directory.parent != (ROOT / 'output/unified-graph-source/p44-v1').resolve():
        raise ValueError('source directory scope')
    manifest, context = read(directory / 'output-manifest.json'), read(directory / 'context.json')
    if manifest['contextHash'] != file_sha(directory / 'context.json') or directory.name != manifest['contextHash'][:16]:
        raise ValueError('source context hash')
    if set(manifest['files']) != {'graph-source.json', 'context.json'}:
        raise ValueError('source manifest scope')
    for f, h in manifest['files'].items():
        if file_sha(directory / f) != h:
            raise ValueError('source file hash')
    if file_sha(directory / 'graph-source.json') != context['sourceSHA256']:
        raise ValueError('source payload hash')
    for f, h in context['sourceHashes'].items():
        if file_sha(ROOT / f) != h:
            raise ValueError('exporter source changed')
    source = read(directory / 'graph-source.json')
    finite(source)
    if source['version'] != 'unified-static-transfer-graph-source-p44-v1' or source['physicalTrialsExecuted'] != 0 or source['formalTrainingEligible'] is not False:
        raise ValueError('source contract')
    registry = source['registry']
    if registry['validationOrTestUsedToFit'] is not False or registry['outcomeLabelsUsedToFit'] is not False:
        raise ValueError('registry fit leakage')
    for key in ('model', 'mode', 'edge', 'failure'):
        if len(registry[key]) != len(set(registry[key])) or 'UNK' not in registry[key]:
            raise ValueError('registry UNK or duplicate')
    for row in source['rows']:
        p = row['provenance']; path = (ROOT / p['originalEnvelope']).resolve()
        if not path.is_relative_to(ROOT.resolve()) or file_sha(path) != p['originalEnvelopeSHA256'] or context['originalResultHashes'].get(p['originalEnvelope']) != p['originalEnvelopeSHA256']:
            raise ValueError('original result hash')
        record = read(path)['record']
        if (record['candidateId'] != row['candidateId'] or record['candidateSHA256'] != p['candidateSHA256']
                or record['physicalContextHash'] != p['physicalContextHash'] or record['reservedRole'] != row['reservedRole']
                or record['evaluation'] != row['label']['evaluation'] or record['runStatus'] != 'completed'
                or record['physics'] != row['static']['physics'] or record['evaluation']['labelMask'] is not True):
            raise ValueError('original label/identity/physics mismatch')
    validate_roles(source)
    return source, manifest


def category(value, values, unknown, group, observations):
    if value in values:
        return values.index(value)
    observations.setdefault(group, []).append(value)
    return values.index(unknown)


def label_values(label, registry):
    e = label.get('evaluation') or {}
    valid = label.get('runStatus') == 'completed' and e.get('labelMask') is True
    captured = valid and e.get('captured') is True
    if valid and (not isinstance(e.get('captured'), bool) or e.get('captureLabel') != int(captured)):
        raise ValueError('capture label mismatch')
    raw = [e.get('effectiveMotionTime') if captured else None, e.get('trajectoryLength') if captured else None,
           e.get('effectiveMotionTime') if valid else None, e.get('trajectoryLength') if valid else None]
    failure = e.get('termination') if valid else None
    cls = [int(captured) if valid else None, registry['failure'].index(failure) if failure in registry['failure'] else 0 if valid else None]
    return {'classificationRaw': cls, 'classificationObservedMask': [valid, valid], 'classificationLossMask': [False, False],
            'regressionRaw': raw, 'regressionMask': [captured, captured, valid, valid],
            'observedTimeCensored': bool(valid and e.get('effectiveMotionTimeCensored')), 'scoreDefined': False,
            'unknownFailureType': failure if valid and failure not in registry['failure'] else None}


def graph_from_row(row, registry):
    """ONLY row.static enters x/edges/globals. IDs, roles and labels stay metadata."""
    s = row['static']; finite(s)
    entities, visits, transitions = s['entities'], s['visits'], s['transitions']
    if not s['noOutcomeDerivedInputs'] or not visits or len(transitions) != len(visits) - 1:
        raise ValueError('static visit/transition contract')
    entity_ids = [e['instanceId'] for e in entities]
    if len(set(entity_ids)) != len(entity_ids) or sum(e['modelName'] == 'MK.glb' for e in entities) != 1:
        raise ValueError('unique entities/MK')
    counts = Counter(v['instanceId'] for v in visits)
    if any(v['instanceId'] not in entity_ids or v['index'] != i for i, v in enumerate(visits)):
        raise ValueError('visit identity/order')
    holes = [(v['instanceId'], v['physicalChannelId']) for v in visits]
    if len(holes) != len(set(holes)):
        raise ValueError('repeated same physical hole')
    if len(visits) > 32 or not visits[-1]['terminal'] or any(v['terminal'] for v in visits[:-1]):
        raise ValueError('ordered terminal')
    initial, node_raw, model_ids, mode_ids, metadata, unknown = s['initialPosition'], [], [], [], [], {}
    def node(entity, visit=None):
        e, v = entity, visit
        position = [e['col'] + .5, e['layer'] + .5, e['row'] + .5]
        inp = [v['input'][k] for k in ('x', 'y', 'z')] if v else [0., 0., 0.]
        out = [v['output'][k] for k in ('x', 'y', 'z')] if v and v['output'] is not None else [0., 0., 0.]
        di = DIRS[v['inputDir']] if v else (0, 0); do = DIRS[v['outputDir']] if v and v['outputDir'] is not None else (0, 0)
        raw = [float(v is None), float(v is not None), *position, *[position[i] - initial[k] for i, k in enumerate(('x', 'y', 'z'))],
               math.sin(e['rotation']), math.cos(e['rotation']), *inp, *out, *di, *do, e['layer'], v['index'] if v else -1,
               v['index'] / max(1, len(visits) - 1) if v else 0., float(v['index'] == 0 if v else e['instanceId'] == visits[0]['instanceId']),
               float(e['modelName'] == 'MK.glb'), float(e['modelName'] == '1.glb'), counts[e['instanceId']], float(v is not None), float(v is not None and v['output'] is not None)]
        node_raw.append(raw); model_ids.append(category(e['modelName'], registry['model'], 'UNK', 'model', unknown))
        mode_ids.append(category(v['modeId'], registry['mode'], 'UNK', 'mode', unknown) if v else registry['mode'].index('NONE'))
        metadata.append({'kind': 'visit' if v else 'entity', 'instanceId': e['instanceId'], 'sequenceIndex': v['index'] if v else None,
                         'physicalChannelId': v['physicalChannelId'] if v else None})
    for e in entities:
        node(e)
    for v in visits:
        node(entities[entity_ids.index(v['instanceId'])], v)
    edge_index, edge_raw, edge_types = [], [], []
    def edge(a, b, kind, delta=(0., 0., 0.), error=0., hard=None, forward=False, airborne=False, region=None):
        r = region or {}
        values = [*delta, math.sqrt(sum(v * v for v in delta)), delta[1], error, float(hard is not None), float(hard is True),
                  float(forward), float(airborne), float(region is not None), *[r.get(k, 0.) for k in ('minX', 'maxX', 'minY', 'maxY', 'minZ', 'maxZ')]]
        edge_index.append([a, b]); edge_raw.append(values); edge_types.append(category(kind, registry['edge'], 'UNK', 'edge', unknown))
    offset = len(entities)
    for i, v in enumerate(visits):
        e = entity_ids.index(v['instanceId']); edge(e, offset + i, 'entity-to-visit'); edge(offset + i, e, 'visit-to-entity')
    for i, t in enumerate(transitions):
        if t['fromIndex'] != i or t['toIndex'] != i + 1:
            raise ValueError('transition order')
        a, b = visits[i], visits[i + 1]
        delta = tuple(b['input'][k] - a['output'][k] for k in ('x', 'y', 'z'))
        da, db = DIRS[a['outputDir']], DIRS[b['inputDir']]
        error = math.degrees(math.acos(max(-1., min(1., da[0] * db[0] + da[1] * db[1]))))
        kind = {'measured-port-contact': 'sequence-contact', 'registered-passive-flight': 'sequence-registered-flight',
                'terminal-contact': 'terminal-contact', 'terminal-passive-flight': 'terminal-passive-flight'}.get(t['type'], 'UNK')
        if t['requireAirborneThenReceiverContact'] and t['hardConstraintPassed'] is not None:
            raise ValueError('flight forged as hard contact')
        if kind in ('sequence-contact', 'terminal-contact') and (math.sqrt(sum(x * x for x in delta)) > 1e-6 or t['hardConstraintPassed'] is not True):
            raise ValueError('unverified port contact')
        edge(offset + i, offset + i + 1, kind, delta, error, t['hardConstraintPassed'], True, t['requireAirborneThenReceiverContact'], t['flightRegion'])
        edge(offset + i + 1, offset + i, 'reverse-' + kind, tuple(-d for d in delta), error, t['hardConstraintPassed'], False, t['requireAirborneThenReceiverContact'], t['flightRegion'])
    for i, a in enumerate(entities):
        for j, b in enumerate(entities):
            delta = tuple(b[k] - a[k] for k in ('col', 'layer', 'row'))
            if sum(abs(d) for d in delta) == 1:
                edge(i, j, 'entity-adjacency', delta)
    used = Counter(e['modelName'] for e in entities); functional = sum(e['modelName'] != '1.glb' for e in entities)
    for name, n in used.items():
        if n > s['inventory'].get(name, 0):
            raise ValueError('inventory overuse')
    if not 6 <= functional <= 16 or s['workspace']['layers'] > 2:
        raise ValueError('scope')
    p, basin, rule = s['physics'], s['basinEvidence'], s['basinRule']; d = DIRS[visits[0]['inputDir']]
    global_raw = [s['workspace'][k] for k in ('cols', 'rows', 'layers')] + [s['inventory'].get(m, 0) for m in STOCK] + [used[m] for m in STOCK]
    global_raw += [s['functionalEntityMaximum'], functional, used['1.glb'], len(visits), sum(n > 1 for n in counts.values()),
                   functional / max(1, sum(n for m, n in s['inventory'].items() if m != '1.glb'))]
    global_raw += [p[k] for k in PHYSICS_KEYS] + [initial[k] for k in ('x', 'y', 'z')] + [d[0] * p['initialSpeedCells'], 0., d[1] * p['initialSpeedCells']]
    global_raw += [basin['floorCellHeight'], rule['captureRadiusCells'], rule['captureHeightToleranceCells'], rule['floorContactToleranceCells'], rule['ballRadiusCells'], len(basin['boundary'])]
    global_raw += [coord / p['cellSize'] for pair in basin['boundary'] for coord in pair]
    result = {k: row[k] for k in ('candidateId', 'taskId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId', 'reservedRole', 'ancestry', 'provenance')}
    result.update(nodeRaw=node_raw, nodeModel=model_ids, nodeMode=mode_ids, nodeMetadata=metadata, entityCount=len(entities), visitCount=len(visits),
                  visitEntityIndex=[entity_ids.index(v['instanceId']) for v in visits], edgeIndex=edge_index, edgeRaw=edge_raw, edgeType=edge_types,
                  globalRaw=global_raw, labels=label_values(row['label'], registry), unknownCategories=unknown,
                  tensorVersion=VERSION, formalTrainingEligible=False)
    if result['labels']['unknownFailureType'] is not None:
        unknown['failure'] = [result['labels']['unknownFailureType']]
    validate_graph(result, registry, len(basin['boundary']), normalized=False)
    return result


def fit_normalization(graphs):
    if not graphs or any(g['reservedRole'] != 'train-new' for g in graphs):
        raise ValueError('train-only normalization')
    if len({g['candidateId'] for g in graphs}) != len(graphs):
        raise ValueError('duplicate normalization sample')
    def fit(values, dim):
        if not values:
            return {'mean': [0.] * dim, 'std': [1.] * dim, 'count': 0}
        mean = [sum(v[i] for v in values) / len(values) for i in range(dim)]
        std = [math.sqrt(sum((v[i] - mean[i]) ** 2 for v in values) / len(values)) for i in range(dim)]
        return {'mean': mean, 'std': [s if s > 1e-12 else 1. for s in std], 'count': len(values)}
    result = {'version': VERSION, 'fitRole': 'train-new', 'candidateIds': [g['candidateId'] for g in graphs],
              'validationOrTestUsed': False, 'populationStd': True,
              'node': fit([r for g in graphs for r in g['nodeRaw']], len(NODE_FEATURES)),
              'edge': fit([r for g in graphs for r in g['edgeRaw']], len(EDGE_FEATURES)),
              'global': fit([g['globalRaw'] for g in graphs], len(graphs[0]['globalRaw']))}
    result['regression'] = [fit([[g['labels']['regressionRaw'][i]] for g in graphs if g['labels']['regressionMask'][i]], 1) for i in range(4)]
    result['classificationLossEnabled'] = False
    result['classificationReason'] = 'single-positive-class; observed-labels-retained-not-a-valid-discrimination-task'
    return result


def normalize(graph, normalizer):
    finite(graph); finite(normalizer)
    if normalizer['fitRole'] != 'train-new' or normalizer['validationOrTestUsed'] is not False:
        raise ValueError('normalizer provenance')
    def transform(value, params):
        return [(x - m) / s for x, m, s in zip(value, params['mean'], params['std'], strict=True)]
    out = dict(graph)
    out.update(x=[transform(r, normalizer['node']) for r in graph['nodeRaw']], edgeAttr=[transform(r, normalizer['edge']) for r in graph['edgeRaw']],
               globalAttr=transform(graph['globalRaw'], normalizer['global']))
    out['labels'] = dict(graph['labels'])
    out['labels']['regressionStandardized'] = [transform([v], p)[0] if mask else None for v, mask, p in zip(
        graph['labels']['regressionRaw'], graph['labels']['regressionMask'], normalizer['regression'], strict=True)]
    finite(out)
    return out


def validate_graph(g, registry, boundary_count, normalized=True):
    finite(g)
    n, e = g['entityCount'] + g['visitCount'], len(g['edgeIndex'])
    if len(g['nodeRaw']) != n or len(g['nodeModel']) != n or len(g['nodeMode']) != n or len(g['nodeMetadata']) != n:
        raise ValueError('node count')
    if any(len(r) != len(NODE_FEATURES) for r in g['nodeRaw']) or any(len(r) != len(EDGE_FEATURES) for r in g['edgeRaw']):
        raise ValueError('feature dimension')
    if len(g['globalRaw']) != len(global_features(boundary_count)) or len(g['edgeRaw']) != e or len(g['edgeType']) != e:
        raise ValueError('edge/global dimension')
    if any(len(pair) != 2 or any(not isinstance(i, int) or not 0 <= i < n for i in pair) for pair in g['edgeIndex']):
        raise ValueError('edge index')
    for key, vocab in [('nodeModel', 'model'), ('nodeMode', 'mode'), ('edgeType', 'edge')]:
        if any(not isinstance(i, int) or not 0 <= i < len(registry[vocab]) for i in g[key]):
            raise ValueError('category index')
    if len(g['visitEntityIndex']) != g['visitCount'] or any(not 0 <= i < g['entityCount'] for i in g['visitEntityIndex']):
        raise ValueError('visit membership')
    forward = [pair for pair, attrs in zip(g['edgeIndex'], g['edgeRaw'], strict=True) if attrs[8] == 1]
    if forward != [[g['entityCount'] + i, g['entityCount'] + i + 1] for i in range(g['visitCount'] - 1)]:
        raise ValueError('forward sequence count')
    if len(set((a, b, k) for (a, b), k in zip(g['edgeIndex'], g['edgeType'], strict=True))) != e:
        raise ValueError('duplicate edge')
    for i, entity_index in enumerate(g['visitEntityIndex']):
        if [entity_index, g['entityCount'] + i] not in g['edgeIndex'] or [g['entityCount'] + i, entity_index] not in g['edgeIndex']:
            raise ValueError('missing membership relation')
    if normalized and (len(g['x']) != n or any(len(r) != len(NODE_FEATURES) for r in g['x']) or len(g['edgeAttr']) != e
                       or any(len(r) != len(EDGE_FEATURES) for r in g['edgeAttr']) or len(g['globalAttr']) != len(g['globalRaw'])):
        raise ValueError('normalized dimension')
    labels = g['labels']
    if len(labels['classificationRaw']) != 2 or len(labels['regressionRaw']) != 4 or len(labels['regressionMask']) != 4:
        raise ValueError('label dimension')
    if len(labels['classificationObservedMask']) != 2 or len(labels['classificationLossMask']) != 2 or any(labels['classificationLossMask']):
        raise ValueError('classification mask')
    if any((v is None) == bool(mask) for v, mask in zip(labels['classificationRaw'], labels['classificationObservedMask'], strict=True)):
        raise ValueError('classification label mask')
    if any((v is None) == bool(mask) for v, mask in zip(labels['regressionRaw'], labels['regressionMask'], strict=True)):
        raise ValueError('label mask')
    if g['formalTrainingEligible'] is not False:
        raise ValueError('formal flag')
    return True


class UnifiedPhysicalDataset(Dataset):
    def __init__(self, directory, role):
        if role not in ROLES:
            raise ValueError('no final test created; role must be train-new or validation-new')
        self.directory, self.role = Path(directory), role
        manifest = read(self.directory / 'data-manifest.json')
        context = read(self.directory / 'context.json')
        if sha(context) != manifest['contextHash'] or self.directory.name != manifest['contextHash'][:16]:
            raise ValueError('graph context hash')
        if file_sha(Path(__file__)) != context['codeHashes']['unified_physical_graph.py']:
            raise ValueError('graph codec changed')
        for f, h in manifest['files'].items():
            if file_sha(self.directory / f) != h:
                raise ValueError('graph output hash')
        if context['dataHashes'] != {f: h for f, h in manifest['files'].items() if f != 'context.json'}:
            raise ValueError('graph data manifest scope')
        self.registry, schema = read(self.directory / 'vocabulary.json'), read(self.directory / 'feature-schema.json')
        self.graphs = [json.loads(s) for s in (self.directory / (role + '.jsonl')).read_text(encoding='utf8').splitlines()]
        for g in self.graphs:
            if g['reservedRole'] != role:
                raise ValueError('dataset role mismatch')
            validate_graph(g, self.registry, schema['basinBoundaryVertices'])
    def __len__(self):
        return len(self.graphs)
    def __getitem__(self, index):
        return self.graphs[index]


def collate_graphs(graphs):
    if not graphs:
        raise ValueError('empty batch')
    x, model, mode, edges, attrs, types, membership, ptr, edge_ptr, visit_entity = [], [], [], [], [], [], [], [0], [0], []
    for graph_id, g in enumerate(graphs):
        offset = len(x); x.extend(g['x']); model.extend(g['nodeModel']); mode.extend(g['nodeMode'])
        edges.extend([[a + offset, b + offset] for a, b in g['edgeIndex']]); attrs.extend(g['edgeAttr']); types.extend(g['edgeType'])
        membership.extend([graph_id] * len(g['x'])); visit_entity.extend(i + offset for i in g['visitEntityIndex']); ptr.append(len(x)); edge_ptr.append(len(edges))
    result = {'x': torch.tensor(x, dtype=torch.float32), 'model': torch.tensor(model), 'mode': torch.tensor(mode),
              'xRawKind': torch.tensor([r[:2] for g in graphs for r in g['nodeRaw']], dtype=torch.float32),
              'edgeIndex': torch.tensor(edges, dtype=torch.long).t().contiguous(), 'edgeAttr': torch.tensor(attrs, dtype=torch.float32), 'edgeType': torch.tensor(types),
              'graphIndex': torch.tensor(membership), 'graphPtr': torch.tensor(ptr), 'edgePtr': torch.tensor(edge_ptr), 'visitEntityIndex': torch.tensor(visit_entity),
              'globalAttr': torch.tensor([g['globalAttr'] for g in graphs], dtype=torch.float32),
              'regression': torch.tensor([[v if v is not None else 0. for v in g['labels']['regressionStandardized']] for g in graphs], dtype=torch.float32),
              'regressionMask': torch.tensor([g['labels']['regressionMask'] for g in graphs], dtype=torch.bool),
              'classification': torch.tensor([[v if v is not None else 0 for v in g['labels']['classificationRaw']] for g in graphs]),
              'classificationObservedMask': torch.tensor([g['labels']['classificationObservedMask'] for g in graphs], dtype=torch.bool),
              'classificationLossMask': torch.tensor([g['labels']['classificationLossMask'] for g in graphs], dtype=torch.bool)}
    for k in ('candidateId', 'taskId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId'):
        result[k] = [g[k] for g in graphs]
    if not torch.equal(result['graphIndex'][result['edgeIndex'][0]], result['graphIndex'][result['edgeIndex'][1]]):
        raise ValueError('batch edge crosses graphs')
    return result


def make_loader(dataset, batch_size=6, seed=SEED, shuffle=None):
    if shuffle is None:
        shuffle = dataset.role == 'train-new'
    if dataset.role != 'train-new' and shuffle:
        raise ValueError('validation shuffle forbidden')
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
                      collate_fn=collate_graphs, num_workers=0)


class UnifiedInterfaceGNN(nn.Module):
    def __init__(self, registry, global_dim, hidden=24):
        super().__init__()
        self.model_emb, self.mode_emb, self.edge_emb = nn.Embedding(len(registry['model']), 6), nn.Embedding(len(registry['mode']), 8), nn.Embedding(len(registry['edge']), 4)
        self.node_in = nn.Linear(len(NODE_FEATURES) + 14, hidden)
        self.message = nn.Linear(hidden + len(EDGE_FEATURES) + 4, hidden)
        self.update = nn.Linear(hidden * 2, hidden)
        self.graph = nn.Linear(hidden * 2 + global_dim, hidden)
        self.regression = nn.Linear(hidden, 4)
        self.capture, self.failure = nn.Linear(hidden, 1), nn.Linear(hidden, len(registry['failure']))
    def forward(self, b):
        h = torch.relu(self.node_in(torch.cat((b['x'], self.model_emb(b['model']), self.mode_emb(b['mode'])), dim=1)))
        src, dst = b['edgeIndex']; message = torch.relu(self.message(torch.cat((h[src], b['edgeAttr'], self.edge_emb(b['edgeType'])), dim=1)))
        agg = torch.zeros_like(h).index_add(0, dst, message)
        degree = torch.zeros(h.shape[0], dtype=h.dtype).index_add(0, dst, torch.ones(dst.shape[0], dtype=h.dtype)).clamp_min(1).unsqueeze(1)
        h = torch.relu(self.update(torch.cat((h, agg / degree), dim=1)))
        # Separate pooling of entities and ordered visits prevents inventory/visit conflation.
        pools = []
        for kind in (0, 1):
            mask = b['xRawKind'][:, kind] if 'xRawKind' in b else None
            if mask is None:
                raise ValueError('raw node-kind mask required for pooling')
            pooled = torch.zeros(len(b['candidateId']), h.shape[1]).index_add(0, b['graphIndex'], h * mask[:, None])
            count = torch.zeros(len(b['candidateId'])).index_add(0, b['graphIndex'], mask).clamp_min(1).unsqueeze(1)
            pools.append(pooled / count)
        representation = torch.relu(self.graph(torch.cat((*pools, b['globalAttr']), dim=1)))
        return {'regression': self.regression(representation), 'capture': self.capture(representation).squeeze(1), 'failure': self.failure(representation)}


def interface_loss(output, batch):
    if batch['classificationLossMask'].any():
        raise ValueError('P44 single-class classification loss must remain disabled')
    mask = batch['regressionMask'].to(output['regression'].dtype)
    if not mask.any():
        raise ValueError('no valid regression targets')
    loss = (((output['regression'] - batch['regression']) ** 2) * mask).sum() / mask.sum()
    if not torch.isfinite(loss):
        raise ValueError('nonfinite loss')
    return loss
