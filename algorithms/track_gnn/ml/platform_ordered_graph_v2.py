"""Platform static codec: equations copied from interactive_physical_static.py.
Adaptations: real platform release, 134 globals (remove two unused legacy release knobs),
1..4 layers, <=32 functional entities, <=40 visits with complete support validation. No labels accepted or read by this module.
"""
import math
from collections import Counter
VERSION = 'platform-static-ordered-graph-v2'
STOCK = [f'{i}.glb' for i in range(1, 13)] + ['MK.glb']
NODE_FEATURES = ['isEntity', 'isVisit', 'x', 'y', 'z', 'relativeX', 'relativeY', 'relativeZ', 'sinRotation', 'cosRotation',
                 'inputX', 'inputY', 'inputZ', 'outputX', 'outputY', 'outputZ', 'inputDirX', 'inputDirZ', 'outputDirX', 'outputDirZ',
                 'baseLayer', 'sequenceIndex', 'normalizedSequencePosition', 'isStart', 'isMK', 'isSupport', 'plannedEntityVisitCount', 'hasInput', 'hasOutput']
EDGE_FEATURES = ['deltaX', 'deltaY', 'deltaZ', 'portDistance', 'heightDelta', 'directionErrorDegrees', 'hardConstraintKnown',
                 'hardConstraintPassed', 'forwardSequence', 'requiresAirborne', 'regionKnown', 'minX', 'maxX', 'minY', 'maxY', 'minZ', 'maxZ']
PHYSICS_KEYS = ['cellSize', 'gravityCells', 'friction', 'restitution', 'mass', 'radiusCells', 'initialSpeedCells', 'linearDamping',
                'angularDamping', 'timeStep', 'maxTime', 'stallWait', 'speedThreshold', 'gateHorizontalTolerance', 'gateHeightTolerance',
                'captureRadius', 'captureHeightTolerance', 'startInsetCells', 'startRadiusLift']
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
PHYSICS_KEYS = PHYSICS_KEYS[:-2]
def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('nonfinite numeric value')
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite(child)

def category(value, values, unknown, group, observations):
    if value in values:
        return values.index(value)
    observations.setdefault(group, []).append(value)
    return values.index(unknown)

FORBIDDEN = {'label','labels','evaluation','observation','prediction','predictions','score','trajectory',
             'captureLabel','captureObserved','captureEvidence','effectiveMotionTime',
             'successfulEffectiveMotionTime','successfulEffectiveMotionTime_s','termination','runStatus','record','results'}
def assert_static(value):
    if isinstance(value,dict):
        if FORBIDDEN.intersection(value): raise ValueError('outcome field in model input')
        for v in value.values(): assert_static(v)
    elif isinstance(value,list):
        for v in value: assert_static(v)

def validate_scope(row):
    s=row['static']; assert_static(s); finite(s)
    p=s['physics']
    expected={'cellSize':48,'gravityCells':-9.81/.048,'friction':.2,'restitution':.05,
              'radiusCells':.008/.048,'initialSpeedCells':.75/.048,'timeStep':1/240,
              'linearDamping':.005,'angularDamping':.04,'maxTime':45,'stallWait':.5,
              'speedThreshold':.025,'gateHorizontalTolerance':.25,'gateHeightTolerance':.16}
    if p.get('version')!='fixed-platform-dataset-physics-v1' or p.get('releasePolicy')!='platform-endpoint-based':
        raise ValueError('real platform physics/release required')
    if any(not math.isclose(p[k],v,rel_tol=1e-12,abs_tol=1e-12) for k,v in expected.items()):
        raise ValueError('fixed platform parameter mismatch')
    if not 1<=s['workspace']['layers']<=4 or s['functionalEntityMaximum'] not in (24,32) or len(s['entities'])>100:
        raise ValueError('platform layer/entity scope')
    occupied=set()
    for e in s['entities']:
        cell=tuple(e[k] for k in ('col','row','layer'))
        if any(type(v) is not int for v in cell) or any(not 0<=cell[i]<s['workspace'][k] for i,k in enumerate(('cols','rows','layers'))):
            raise ValueError('placement bounds')
        if cell in occupied or abs(e['rotation']/(math.pi/2)-round(e['rotation']/(math.pi/2)))>1e-6:
            raise ValueError('overlap/rotation')
        occupied.add(cell)
    for e in s['entities']:
        if any((e['col'],e['row'],h) not in occupied for h in range(e['layer'])):
            raise ValueError('missing support')
    visited={v['instanceId'] for v in s['visits']}
    if any(e['modelName']!='1.glb' and e['instanceId'] not in visited for e in s['entities']):
        raise ValueError('unused functional entity')


def fit_vocabulary(inputs):
    if not inputs: raise ValueError('empty training set')
    models=sorted({e['modelName'] for r in inputs for e in r['static']['entities']})
    modes=sorted({v['modeId'] for r in inputs for v in r['static']['visits']})
    types={'measured-port-contact':'sequence-contact','registered-passive-flight':'sequence-registered-flight',
           'terminal-contact':'terminal-contact','terminal-passive-flight':'terminal-passive-flight'}
    edges={'entity-to-visit','visit-to-entity'}
    for r in inputs:
        s=r['static']
        for t in s['transitions']:
            k=types[t['type']]; edges.update((k,'reverse-'+k))
        if any(sum(abs(a[k]-b[k]) for k in ('col','layer','row'))==1 for a in s['entities'] for b in s['entities']):
            edges.add('entity-adjacency')
    return dict(model=['UNK']+models,mode=['NONE','UNK']+modes,edge=['UNK']+sorted(edges))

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
    holes = [(v['instanceId'], tuple(sorted(tuple(round(v[k][c],6) for c in ('x','y','z')) for k in ('input','output') if v[k] is not None))) for v in visits]
    if len(holes) != len(set(holes)):
        raise ValueError('repeated same physical hole')
    if len(visits) > 40 or max(counts.values()) > 2 or not visits[-1]['terminal'] or any(v['terminal'] for v in visits[:-1]):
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
    if not 6 <= functional <= s['functionalEntityMaximum'] or not 1 <= s['workspace']['layers'] <= 4:
        raise ValueError('scope')
    p, basin, rule = s['physics'], s['basinEvidence'], s['basinRule']; d = DIRS[visits[0]['inputDir']]
    global_raw = [s['workspace'][k] for k in ('cols', 'rows', 'layers')] + [s['inventory'].get(m, 0) for m in STOCK] + [used[m] for m in STOCK]
    global_raw += [s['functionalEntityMaximum'], functional, used['1.glb'], len(visits), sum(n > 1 for n in counts.values()),
                   functional / max(1, sum(n for m, n in s['inventory'].items() if m != '1.glb'))]
    global_raw += [p[k] for k in PHYSICS_KEYS] + [initial[k] for k in ('x', 'y', 'z')] + [d[0] * p['initialSpeedCells'], 0., d[1] * p['initialSpeedCells']]
    global_raw += [basin['floorCellHeight'], rule['captureRadiusCells'], rule['captureHeightToleranceCells'], rule['floorContactToleranceCells'], rule['ballRadiusCells'], len(basin['boundary'])]
    global_raw += [coord / p['cellSize'] for pair in basin['boundary'] for coord in pair]
    result = dict(candidateId=row['candidateId'], nodeRaw=node_raw, nodeModel=model_ids, nodeMode=mode_ids,
                  nodeMetadata=metadata, entityCount=len(entities), visitCount=len(visits),
                  edgeIndex=edge_index, edgeRaw=edge_raw, edgeType=edge_types, globalRaw=global_raw,
                  unknownCategories=unknown, tensorVersion=VERSION)
    if any(len(x) != 29 for x in node_raw) or any(len(x) != 17 for x in edge_raw) or len(global_raw) != 134:
        raise ValueError('platform feature dimensions')
    finite(result)
    return result
