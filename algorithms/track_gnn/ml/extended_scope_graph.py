# P51 independent24-entity codec: frozen P44 math without model execution.
import json
import math
from collections import Counter
from copy import deepcopy
import torch
from torch.utils.data import Dataset, DataLoader
import unified_physical_graph as base

VERSION = 'extended-physical-entity-visit-graph-p51-v1'
SCOPE_VERSION = 'two-layer-6-to24-entities-max32-visits-p51-v1'
OBSERVER_VERSION = 'two-layer-24-entity-observer-p51-v1'
NODE_FEATURES, EDGE_FEATURES = base.NODE_FEATURES, base.EDGE_FEATURES
STOCK, PHYSICS_KEYS, DIRS = base.STOCK, base.PHYSICS_KEYS, base.DIRS
finite, category, label_values = base.finite, base.category, base.label_values
validate_graph = base.validate_graph
EXPECTED_PHYSICS = json.loads('''{"version":"uniform-friction-gravity-60s-p22-v1","cellSize":48,"gravityCells":-1.2,"friction":0.2,"restitution":0.02,"linearDamping":0.0005,"angularDamping":0.04,"radiusCells":0.165,"mass":0.02,"initialSpeedCells":0.7,"startInsetCells":0.22,"startRadiusLift":1.08,"startVerticalMode":"baseline-above-GLB-bounds","timeStep":0.008333333333333333,"maxTime":60,"stallWait":5,"speedThreshold":0.025,"gateHorizontalTolerance":0.25,"gateHeightTolerance":0.16,"captureRadius":0.3,"captureHeightTolerance":0.16,"labelVersion":"ordered-first-MK-basin-within-60s-p22-v1","calibrationStatus":"development-assumption-not-reality-calibrated"}''')

def validate_scope(row):
    s = row['static']; finite(s)
    if row['provenance'].get('scopeVersion') != SCOPE_VERSION or row['provenance'].get('observerVersion') != OBSERVER_VERSION:
        raise ValueError('P51 scope implementation context')
    if s['functionalEntityMaximum'] != 24 or s['workspace']['layers'] != 2 or s['physics'] != EXPECTED_PHYSICS:
        raise ValueError('P51 scope maximum, layers or frozen physics')
    if not 6 <= sum(e['modelName'] != '1.glb' for e in s['entities']) <= 24 or not 1 <= len(s['visits']) <= 32:
        raise ValueError('P51 entity or visit scope')
    occupied = set()
    for e in s['entities']:
        cell = (e['col'], e['row'], e['layer'])
        if any(type(n) is not int for n in cell) or not 0 <= cell[0] < s['workspace']['cols'] or not 0 <= cell[1] < s['workspace']['rows'] or not 0 <= cell[2] < 2:
            raise ValueError('P51 placement bounds')
        if cell in occupied or abs(e['rotation']/(math.pi/2)-round(e['rotation']/(math.pi/2))) > 1e-6:
            raise ValueError('P51 overlap or rotation')
        occupied.add(cell)
    if any((e['col'], e['row'], 0) not in occupied for e in s['entities'] if e['layer'] == 1):
        raise ValueError('P51 missing support')
    visited = {v['instanceId'] for v in s['visits']}
    if any(e['modelName'] != '1.glb' and e['instanceId'] not in visited for e in s['entities']):
        raise ValueError('P51 unused functional entity')
    holes = [(v['instanceId'], tuple(sorted(tuple(round(v[k][a], 8) for a in ('x','y','z')) for k in ('input','output') if v[k] is not None))) for v in s['visits']]
    if len(holes) != len(set(holes)):
        raise ValueError('P51 repeated physical geometry or reverse alias')


def graph_from_row(row, registry):
    """ONLY row.static enters x/edges/globals. IDs, roles and labels stay metadata."""
    validate_scope(row)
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
    if not 6 <= functional <= 24 or s['workspace']['layers'] > 2:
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


class AcceptanceDataset(Dataset):
    """Raw interface fixtures only; not a train/validation/test dataset."""
    def __init__(self, graphs):
        if not graphs or len({g['candidateId'] for g in graphs}) != len(graphs):
            raise ValueError('P51 acceptance unique nonempty graphs')
        if any(g['tensorVersion'] != VERSION or g['reservedRole'] != 'runtime-acceptance-only-unassigned'
               or any(g['labels']['regressionMask']) or any(g['labels']['classificationObservedMask']) for g in graphs):
            raise ValueError('P51 acceptance data cannot contain training roles or valid labels')
        self.graphs = deepcopy(graphs)

    def __len__(self): return len(self.graphs)
    def __getitem__(self, index): return self.graphs[index]


def collate_raw(graphs):
    values = deepcopy(graphs)
    for g in values:
        g['x'], g['edgeAttr'], g['globalAttr'] = g['nodeRaw'], g['edgeRaw'], g['globalRaw']
        g['labels']['regressionStandardized'] = list(g['labels']['regressionRaw'])
    batch = base.collate_graphs(values)
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in batch.values() if isinstance(v, torch.Tensor)):
        raise ValueError('P51 nonfinite batch')
    batch['normalizationApplied'], batch['trainingData'] = False, False
    return batch


def make_acceptance_loader(dataset, batch_size=3, seed=20261023, shuffle=False):
    if shuffle: raise ValueError('P51 acceptance order must be fixed')
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), collate_fn=collate_raw)


