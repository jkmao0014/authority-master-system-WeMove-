"""Version-checked CPU loaders. Sealed test access is features-only and opt-in."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import unified_physical_graph as base
from horizon120_observed_graph import VERSION, ROLES, collate, validate_graph

ROOT = Path(__file__).resolve().parent.parent


def load_artifacts(directory):
    directory = Path(directory).resolve()
    if directory.parent != (ROOT / 'ml/data/horizon120-observed-graph/p54c-v1').resolve():
        raise ValueError('P54C graph directory scope')
    manifest, context = base.read(directory / 'data-manifest.json'), base.read(directory / 'context.json')
    if manifest['contextHash'] != base.file_sha(directory / 'context.json') or directory.name != manifest['contextHash'][:16] or context['version'] != VERSION:
        raise ValueError('P54C graph context')
    for f, h in manifest['files'].items():
        path = (directory / f).resolve()
        if path.parent != directory or base.file_sha(path) != h:
            raise ValueError('P54C graph file hash')
    for f, h in context['codeHashes'].items():
        if base.file_sha(ROOT / f) != h:
            raise ValueError('P54C graph implementation changed')
    if context['dataHashes'] != {f: h for f, h in manifest['files'].items() if f != 'context.json'}:
        raise ValueError('P54C graph manifest scope')
    registry, schema, params = [base.read(directory / f) for f in ('vocabulary.json', 'feature-schema.json', 'train-normalization.json')]
    if params['candidateIds'] != context['trainCandidateIds'] or len(params['candidateIds']) != 72 or params['validationOrTestUsed'] is not False or params['fitRole'] != 'train-new':
        raise ValueError('P54C train-only normalization provenance')
    return directory, manifest, context, registry, schema, params


class Horizon120ObservedDataset(Dataset):
    def __init__(self, directory, role, *, allow_sealed_inputs=False):
        if role not in ROLES or role == 'test-sealed-new' and not allow_sealed_inputs:
            raise ValueError('P54C role; sealed tests require explicit features-only access')
        directory, _, context, self.registry, self.schema, self.normalizer = load_artifacts(directory)
        self.graphs = [json.loads(s) for s in (directory / (role + '.jsonl')).read_text(encoding='utf8').splitlines()]
        ids = [g['candidateId'] for g in self.graphs]
        if len(ids) != context['splitCounts'][role] or len(ids) != len(set(ids)) or ids != context['splitCandidateIds'][role]:
            raise ValueError('P54C split correspondence')
        for graph in self.graphs:
            if graph['reservedRole'] != role:
                raise ValueError('P54C mixed roles')
            validate_graph(graph, self.registry, self.schema['basinBoundaryVertices'])
        self.role = role

    def __len__(self): return len(self.graphs)
    def __getitem__(self, index): return self.graphs[index]


def make_loader(dataset, batch_size=8, seed=20261023, shuffle=None):
    if shuffle is None:
        shuffle = dataset.role == 'train-new'
    if dataset.role != 'train-new' and shuffle:
        raise ValueError('validation and sealed test order must remain fixed')
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), collate_fn=collate)
