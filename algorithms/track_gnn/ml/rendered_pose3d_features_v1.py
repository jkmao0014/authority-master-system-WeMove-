"""Full SO(3) cube poses and 3D ports for a NEW, offline-only feature contract.

No simulation outcomes, raw traces, future layout length or future bodies are read.
The old yaw-only features/checkpoints and online search are deliberately separate.
"""
import math
from collections import Counter

VERSION = 'rendered-kit16-pose3d-curriculum-v1'
MODELS = [str(i) for i in range(1, 13)] + ['MK']
PHYSICS = dict(gravity_mps2=[0, 0, -9.81], radius_m=.008,
               initial_speed_mps=.85, friction=.2, restitution=.05,
               solverHz=3840, observationHz=240, iterations=8)
NODE_FIELDS = ([f'kind_{x}' for x in ('entity', 'prefix_visit', 'candidate_visit')]
               + [f'model_{m}' for m in MODELS]
               + [f'center_{a}_cells' for a in 'xyz']
               + [f'rotation_{i}{j}' for i in range(3) for j in range(3)]
               + [f'{p}_{a}_cells' for p in ('input', 'output') for a in 'xyz']
               + [f'{p}_normal_{a}' for p in ('input', 'output') for a in 'xyz']
               + ['has_output', 'visit_order_over16'])
EDGE_FIELDS = ['delta_x_cells', 'delta_y_cells', 'delta_z_cells', 'distance_cells', 'candidate']
GLOBAL_FIELDS = ([f'{stage}_{m}' for stage in ('stock', 'before', 'after') for m in MODELS]
                 + ['gravity_x', 'gravity_y', 'gravity_z', 'radius_m', 'initial_speed_mps',
                    'friction', 'restitution', 'solverHz_over3840', 'observationHz_over240', 'iterations']
                 + [f'release_{a}_cells' for a in 'xyz']
                 + [f'release_normal_{a}' for a in 'xyz']
                 + ['max_layers', 'prefix_visit_count_over16', 'before_body_count_over16', 'has_candidate'])
NODE_DIM, EDGE_DIM, GLOBAL_DIM = len(NODE_FIELDS), len(EDGE_FIELDS), len(GLOBAL_FIELDS)


def keys(v, expected):
    if not isinstance(v, dict) or set(v) != set(expected):
        raise ValueError('unexpected static fields: ' + str(set(v) if isinstance(v, dict) else type(v)))


def vector(v, n=3):
    if not isinstance(v, list) or len(v) != n or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
        raise ValueError('invalid finite vector')


def rotation(r):
    if not isinstance(r, list) or len(r) != 3:
        raise ValueError('invalid rotation')
    for row in r:
        vector(row)
        if any(x not in (-1, 0, 1) for x in row):
            raise ValueError('expected a cube rotation')
    if any(sum(r[i][k]*r[j][k] for k in range(3)) != int(i == j) for i in range(3) for j in range(3)):
        raise ValueError('rotation not orthonormal')
    det = sum(r[0][i]*(r[1][(i+1) % 3]*r[2][(i+2) % 3]-r[1][(i+2) % 3]*r[2][(i+1) % 3]) for i in range(3))
    if det != 1:
        raise ValueError('reflections are not physical rotations')


def endpoint(p):
    keys(p, ('portId', 'position_mm', 'normal'))
    if not isinstance(p['portId'], str):
        raise ValueError('port identity')
    vector(p['position_mm']); vector(p['normal'])
    if sum(abs(x) for x in p['normal']) != 1 or any(x not in (-1, 0, 1) for x in p['normal']):
        raise ValueError('invalid world port normal')


def task_check(task):
    keys(task, ('inventory', 'physics', 'maxLayers', 'releasePosition_mm', 'releaseNormal'))
    keys(task['inventory'], MODELS)
    stock = task['inventory']
    if any(type(n) is not int or n < 0 for n in stock.values()) or sum(stock.values()) != 16 or stock['1'] != 1 or stock['MK'] != 1:
        raise ValueError('expected a real 16-body kit')
    if task['physics'] != PHYSICS or task['maxLayers'] != 4:
        raise ValueError('changed physics or workspace contract')
    vector(task['releasePosition_mm']); vector(task['releaseNormal'])


def body_check(e):
    keys(e, ('id', 'model', 'center_mm', 'rotation'))
    if not isinstance(e['id'], str) or e['model'] not in MODELS:
        raise ValueError('unknown body')
    vector(e['center_mm']); rotation(e['rotation'])
    z = e['center_mm'][2]
    if z < 24 or z > 168 or abs((z-24)/48-round((z-24)/48)) > 1e-7:
        raise ValueError('outside four-layer lattice')


def visit_check(v, by_id):
    keys(v, ('entityId', 'input', 'output'))
    if v['entityId'] not in by_id:
        raise ValueError('visit requires a placed body')
    endpoint(v['input'])
    if v['output'] is not None:
        endpoint(v['output'])
    elif by_id[v['entityId']]['model'] != 'MK':
        raise ValueError('only MK can terminate a route')


def used_stock(task, entities):
    if len({e['id'] for e in entities}) != len(entities) or len({tuple(e['center_mm']) for e in entities}) != len(entities):
        raise ValueError('duplicate physical body/cell')
    used = Counter(e['model'] for e in entities)
    result = {m: task['inventory'][m]-used[m] for m in MODELS}
    if min(result.values()) < 0 or len(entities) > 16:
        raise ValueError('stock overflow')
    for e in entities:
        x, y, z = e['center_mm']
        if z > 24 and not any(b['center_mm'] == [x, y, z-48] for b in entities):
            raise ValueError('missing counted bearing body')
    return result


def static_check(s):
    keys(s, ('version', 'task', 'entities', 'visits'))
    if s['version'] != VERSION:
        raise ValueError('feature version mismatch')
    task_check(s['task'])
    for e in s['entities']:
        body_check(e)
    by_id = {e['id']: e for e in s['entities']}
    used_stock(s['task'], s['entities'])
    for i, v in enumerate(s['visits']):
        visit_check(v, by_id)
        if i:
            a, b = s['visits'][i-1]['output'], v['input']
            if a is None or math.dist(a['position_mm'], b['position_mm']) > .00002 or any(x != -y for x, y in zip(a['normal'], b['normal'])):
                raise ValueError('disconnected ordered ports')
    return by_id


def graph(input_value, decision=False):
    if decision:
        keys(input_value, ('state', 'action'))
        state, action = input_value['state'], input_value['action']
        by_id = static_check(state)
        keys(action, ('kind', 'newEntities', 'visit'))
        for e in action['newEntities']:
            body_check(e)
            if e['id'] in by_id:
                raise ValueError('existing body must not be charged twice')
        placed = action['visit']['entityId'] in by_id
        visited = any(v['entityId'] == action['visit']['entityId'] for v in state['visits'])
        expected = 'reuse-visited-entity' if visited else 'visit-preplaced-entity' if placed else 'place-with-bearing-prerequisites'
        if action['kind'] != expected:
            raise ValueError('incorrect physical placement/reuse action')
        entities = state['entities'] + action['newEntities']
        visits = state['visits'] + [action['visit']]
        static_check(dict(version=VERSION, task=state['task'], entities=entities, visits=visits))
        task, before_entities = state['task'], state['entities']
        candidate = len(visits)-1
    else:
        state = input_value
        static_check(state)
        entities, visits, task = state['entities'], state['visits'], state['task']
        before_entities, candidate = entities, None
    before, after = used_stock(task, before_entities), used_stock(task, entities)
    nodes, edges, types, attrs = [], [], [], []
    by_id = {e['id']: i for i, e in enumerate(entities)}

    def node(e, v=None, index=0):
        kind = 0 if v is None else 2 if index == candidate else 1
        position = lambda k: [x/48 for x in v[k]['position_mm']] if v and v[k] else [0]*3
        normal = lambda k: v[k]['normal'] if v and v[k] else [0]*3
        return ([int(kind == k) for k in range(3)] + [int(e['model'] == m) for m in MODELS]
                + [x/48 for x in e['center_mm']] + [x for row in e['rotation'] for x in row]
                + position('input') + position('output') + normal('input') + normal('output')
                + [int(bool(v and v['output'])), index/16 if v else 0])

    def edge(i, j, relation, is_candidate=False):
        delta = [(entities_pos[j][k]-entities_pos[i][k])/48 for k in range(3)]
        edges.append([i, j]); types.append(relation)
        attrs.append(delta + [math.sqrt(sum(x*x for x in delta)), int(is_candidate)])

    entities_pos = [e['center_mm'] for e in entities] + [entities[by_id[v['entityId']]]['center_mm'] for v in visits]
    nodes.extend(node(e) for e in entities)
    for i, v in enumerate(visits):
        at, owner = len(nodes), by_id[v['entityId']]
        nodes.append(node(entities[owner], v, i))
        edge(owner, at, 'entity-to-channel', i == candidate); edge(at, owner, 'channel-to-entity', i == candidate)
        if i:
            edge(at-1, at, 'ordered-next', i == candidate); edge(at, at-1, 'ordered-previous', i == candidate)
    for i, a in enumerate(entities):
        for j, b in enumerate(entities):
            if i == j:
                continue
            delta = [b['center_mm'][k]-a['center_mm'][k] for k in range(3)]
            if abs(sum(abs(x) for x in delta)-48) < 1e-6:
                edge(i, j, 'body-neighbor')
                if delta == [0, 0, 48]:
                    edge(i, j, 'bearing-below-to-above'); edge(j, i, 'bearing-above-to-below')
    p = task['physics']
    globals_ = ([task['inventory'][m] for m in MODELS] + [before[m] for m in MODELS] + [after[m] for m in MODELS]
                + p['gravity_mps2'] + [p['radius_m'], p['initial_speed_mps'], p['friction'], p['restitution'], p['solverHz']/3840, p['observationHz']/240, p['iterations']]
                + [x/48 for x in task['releasePosition_mm']] + task['releaseNormal']
                + [task['maxLayers'], len(state['visits'])/16, len(before_entities)/16, int(decision)])
    if any(len(v) != NODE_DIM for v in nodes) or any(len(v) != EDGE_DIM for v in attrs) or len(globals_) != GLOBAL_DIM:
        raise ValueError('feature dimensions')
    if not all(math.isfinite(x) for v in nodes+attrs+[globals_] for x in v):
        raise ValueError('nonfinite features')
    return dict(version=VERSION, nodeRaw=nodes, edgeIndex=edges, edgeTypes=types, edgeRaw=attrs, globalRaw=globals_,
                candidateChannelNode=len(nodes)-1 if decision else None, entityNodes=len(entities), prefixVisits=len(state['visits']))


def graph_from_route(value):
    return graph(value)


def graph_from_decision(state, action):
    return graph(dict(state=state, action=action), decision=True)
