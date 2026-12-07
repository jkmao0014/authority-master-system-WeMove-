"""One action graph per partial layout, with separate poses and directed channels."""

from dataclasses import dataclass

import rendered_pose3d_features_v1 as features

VERSION = 'sibling-pose-channel-v1'


def pose_key(body):
    return (body['model'], tuple(body['center_mm']), tuple(map(tuple, body['rotation'])))


def port_key(port):
    if port is None:
        return None
    return (port['portId'], tuple(port['position_mm']), tuple(port['normal']))


@dataclass(frozen=True)
class Branch:
    nodes: tuple
    edges: tuple
    global_raw: list


class CandidateGraph:
    """Keep uncommitted alternatives separate and project the chosen branch on demand."""

    def __init__(self, state, actions):
        if not actions:
            raise ValueError('candidate graph needs at least one legal action')
        self.state = state
        self.node_keys, self.node_raw = [], []
        self.edges, self.branches = [], []
        self.placements_by_cell = {}
        self._nodes, self._edges = {}, {}
        existing = {e['id'] for e in state['entities']}

        for action in actions:
            raw = features.graph_from_decision(state, action)
            entities = state['entities'] + action['newEntities']
            visits = state['visits'] + [action['visit']]
            bodies = {
                e['id']: ('placed', e['id'], pose_key(e)) if e['id'] in existing
                else ('placement', pose_key(e)) for e in entities
            }
            body_keys = [('body', key) for key in bodies.values()]
            visit_keys = [
                ('candidate-channel', bodies[v['entityId']], port_key(v['input']), port_key(v['output']))
                if index == len(visits) - 1
                else ('prefix-visit', index, bodies[v['entityId']], port_key(v['input']), port_key(v['output']))
                for index, v in enumerate(visits)
            ]
            indices = tuple(self._node(key, value) for key, value in zip(body_keys + visit_keys, raw['nodeRaw']))

            for body in action['newEntities']:
                key = bodies[body['id']]
                self.placements_by_cell.setdefault(tuple(body['center_mm']), set()).add(self._nodes[('body', key)])

            branch_edges = tuple(
                self._edge((indices[src], indices[dst], relation, tuple(attr)))
                for (src, dst), relation, attr in zip(raw['edgeIndex'], raw['edgeTypes'], raw['edgeRaw'])
            )
            self.branches.append(Branch(indices, branch_edges, raw['globalRaw']))

    def _node(self, key, raw):
        index = self._nodes.get(key)
        if index is None:
            index = self._nodes[key] = len(self.node_raw)
            self.node_keys.append(key)
            self.node_raw.append(raw)
        elif self.node_raw[index] != raw:
            raise ValueError('shared node has inconsistent features')
        return index

    def _edge(self, key):
        if key not in self._edges:
            self._edges[key] = len(self.edges)
            self.edges.append(key)
        return self._edges[key]

    @property
    def candidate_channel_nodes(self):
        return [branch.nodes[-1] for branch in self.branches]

    def checkpoint_view(self, index):
        """Only the selected branch reaches the existing single-action checkpoint."""
        branch = self.branches[index]
        local = {joint: local for local, joint in enumerate(branch.nodes)}
        edges = [self.edges[i] for i in branch.edges]
        return {
            'version': features.VERSION,
            'nodeRaw': [self.node_raw[i] for i in branch.nodes],
            'edgeIndex': [[local[a], local[b]] for a, b, _, _ in edges],
            'edgeTypes': [relation for _, _, relation, _ in edges],
            'edgeRaw': [list(attr) for _, _, _, attr in edges],
            'globalRaw': branch.global_raw,
            'candidateChannelNode': len(branch.nodes) - 1,
            'entityNodes': len(branch.nodes) - len(self.state['visits']) - 1,
            'prefixVisits': len(self.state['visits']),
        }


def candidate_views(items):
    """Build each shared graph from all matching parent states in this scorer frame."""
    import json

    groups, views = {}, [None] * len(items)
    for index, item in enumerate(items):
        if item['kind'] == 'route':
            views[index] = features.graph_from_route(item['input'])
            continue
        body = item['input']
        features.keys(body, ('state', 'action'))
        key = json.dumps(body['state'], sort_keys=True, separators=(',', ':'))
        groups.setdefault(key, []).append((index, body))

    unique_channels = shared_nodes = largest = 0
    for group in groups.values():
        joint = CandidateGraph(group[0][1]['state'], [body['action'] for _, body in group])
        largest = max(largest, len(group))
        unique_channels += len(set(joint.candidate_channel_nodes))
        shared_nodes += len(joint.node_raw)
        for branch, (index, _) in enumerate(group):
            views[index] = joint.checkpoint_view(branch)

    return views, dict(version=VERSION, parentGraphs=len(groups), largestActionGroup=largest,
                       candidateChannelNodes=unique_channels, totalNodes=shared_nodes)
