"""Immutable P54-U Dataset/DataLoader, fixed validation order and no sealed test."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import unified_physical_graph as base
import observed_validation_graph as graph

ROOT = Path(__file__).resolve().parent.parent


def load_artifacts(directory):
    directory = Path(directory).resolve()
    if directory.parent != (ROOT / 'ml/data/observed-validation-graph/p54u-v1').resolve():
        raise ValueError('P54U graph directory scope')
    manifest, context = [base.read(directory / f) for f in ('data-manifest.json', 'context.json')]
    if (manifest['contextHash'] != base.file_sha(directory / 'context.json') or directory.name != manifest['contextHash'][:16]
            or context['version'] != graph.VERSION):
        raise ValueError('P54U context/version')
    for f, h in manifest['files'].items():
        path = (directory / f).resolve()
        if path.parent != directory or base.file_sha(path) != h:
            raise ValueError('P54U file scope/integrity')
    if context['dataHashes'] != {f: h for f, h in manifest['files'].items() if f != 'context.json'}:
        raise ValueError('P54U manifest file coverage')
    for f, h in {**context['codeHashes'], **context['upstreamHashes']}.items():
        path = (ROOT / f).resolve()
        if not path.is_relative_to(ROOT) or base.file_sha(path) != h:
            raise ValueError('P54U source/upstream drift')
    registry, schema, params = [base.read(directory / f) for f in ('vocabulary.json', 'feature-schema.json', 'train-normalization.json')]
    if (params['candidateIds'] != context['splitCandidateIds']['train-new'] or len(params['candidateIds']) != 120
            or params['validationOrTestUsed'] is not False or params['version'] != graph.prior.VERSION):
        raise ValueError('P54U frozen TRAIN-only normalizer')
    return directory, context, registry, schema, params


class ObservedValidationDataset(Dataset):
    def __init__(self, directory, role):
        if role not in graph.ROLES:
            raise ValueError('P54U sealed test is not available')
        directory, context, self.registry, self.schema, self.normalizer = load_artifacts(directory)
        self.graphs = [json.loads(line) for line in (directory / (role + '.jsonl')).read_text(encoding='utf8').splitlines()]
        ids = [g['candidateId'] for g in self.graphs]
        if ids != context['splitCandidateIds'][role] or len(ids) != len(set(ids)):
            raise ValueError('P54U fixed split candidate correspondence')
        for g in self.graphs:
            if g['reservedRole'] != role:
                raise ValueError('P54U mixed split')
            graph.validate_graph(g, self.registry, self.schema['basinBoundaryVertices'])
        self.role = role

    def __len__(self): return len(self.graphs)
    def __getitem__(self, index): return self.graphs[index]


def make_loader(dataset, batch_size=8, seed=20261023, shuffle=None):
    if shuffle is None:
        shuffle = dataset.role == 'train-new'
    if shuffle and dataset.role != 'train-new':
        raise ValueError('P54U validation order must remain fixed')
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), collate_fn=graph.collate)
