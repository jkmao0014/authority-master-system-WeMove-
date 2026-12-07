"""F6-B task-conditioned action regression/ranking development experiment."""
import json
import math
import random
from pathlib import Path
import torch
from torch import nn
from ideal_motion_graph_v1 import IdealMotionGNN, collate, read_json, read_jsonl, sha256_file, write_json, write_jsonl, set_seed

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'ml/data/phase6-ideal-prefix-branch-dev/v1'
OUTPUT = ROOT / 'ml/data/phase6-ideal-prefix-gnn/v1.1'
MODELS = ['UNK', '2.glb', '5.glb', '6.glb', 'MK.glb']
VERSION = '6.3.8-F6-B-prefix-action-gnn-v1.1'


def encode(state, action):
    nodes = state['nodes'] + [action['nextNode']]
    origin = nodes[0]
    features = []
    for i, node in enumerate(nodes):
        ports = node.get('geometryPorts') or {}
        entry, exit = ports.get('input') or {}, ports.get('output') or {}
        features.append([float(node['modelName'] == model) for model in MODELS] +
            [float(node[axis] - origin[axis]) / 14 for axis in ['col', 'row', 'layer']] +
            [math.sin(node['rotation']), math.cos(node['rotation'])] +
            [float(entry.get('direction', -1)) / 4, float(exit.get('direction', -1)) / 4,
             float(entry.get('point', {}).get('y', 0)), float(exit.get('point', {}).get('y', 0)),
             float(i == 0), float(i == len(nodes) - 1), i / 12])
    edges, index = [], []
    for i in range(len(nodes) - 1):
        for a, b in [(i, i + 1), (i + 1, i)]:
            index.append([a, b])
            edges.append([float(a < b)] + [float(nodes[b][axis] - nodes[a][axis]) for axis in ['col', 'row', 'layer']])
    context = state['context']
    inventory = context['remainingInventory']
    global_features = ([inventory.get(model, 0) / 12 for model in MODELS[1:]] +
        [context['targetRouteLength'] / 12, state['prefixLength'] / 12,
         *[value / 14 for value in context['originCell']],
         context['workspace']['gridCols'] / 14, context['workspace']['gridRows'] / 14])
    return {'stateId': state['decisionStateId'], 'actionId': action['actionId'],
        'prefixLength': state['prefixLength'], 'nodeFeatures': features,
        'edgeFeatures': edges, 'edgeIndex': index, 'globalFeatures': global_features}


def normalization(rows):
    values = torch.tensor([row['target'] for row in rows])
    return {'fitSplit': 'train', 'mean': float(values.mean()),
        'std': max(float(values.std(unbiased=False)), 1e-6)}


def evaluate(rows, predictions):
    groups = {}
    for row, prediction in zip(rows, predictions):
        groups.setdefault(row['stateId'], []).append((row, prediction))
    regrets, hits, first_regrets = [], [], []
    for group in groups.values():
        truth = [row['target'] for row, _ in group]
        if len(group) < 2 or max(truth) - min(truth) <= 1e-9:
            continue
        chosen = sorted(group, key=lambda pair: (-pair[1], pair[0]['actionId']))[0][0]
        regret = max(truth) - chosen['target']
        regrets.append(regret); hits.append(float(regret <= 1e-8))
        if chosen['prefixLength'] == 1:
            first_regrets.append(regret)
    return {'actions': len(rows), 'MAECells': sum(abs(row['target'] - pred) for row, pred in zip(rows, predictions)) / len(rows),
        'rankableStates': len(regrets), 'top1ObservedBestRate': sum(hits) / len(hits) if hits else None,
        'meanObservedRegretCells': sum(regrets) / len(regrets) if regrets else None,
        'firstStepRankableStates': len(first_regrets),
        'firstStepMeanRegretCells': sum(first_regrets) / len(first_regrets) if first_regrets else None}


class ActionModel(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind = kind
        if kind == 'gnn':
            self.network = IdealMotionGNN(17, 4, 11, hidden=32, layers=2)
        else:
            self.network = nn.Sequential(nn.Linear(17 * 2 + 11, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, batch):
        if self.kind == 'gnn':
            return self.network(batch)[:, 0]
        pooled = torch.stack([batch.nodes[batch.node_batch == i].mean(0) for i in range(len(batch.records))])
        last = torch.stack([batch.nodes[batch.node_batch == i][-1] for i in range(len(batch.records))])
        return self.network(torch.cat([pooled, last, batch.global_features], 1))[:, 0]


def predict(model, rows, norm):
    model.eval()
    with torch.no_grad():
        return [float(value) * norm['std'] + norm['mean'] for start in range(0, len(rows), 128)
            for value in model(collate(rows[start:start + 128]))]


def train(kind, seed, training, validation, norm):
    set_seed(seed); model = ActionModel(kind); history = []; best = None; wait = 0
    groups = {}
    for row in training:
        groups.setdefault(row['stateId'], []).append(row)
    batches = list(groups.values()); rng = random.Random(seed)
    for epoch in range(1, 81):
        model.train(); rng.shuffle(batches); losses = []
        # Keep all actions of a state in the same mini-batch for pairwise supervision.
        for start in range(0, len(batches), 32):
            state_groups = batches[start:start + 32]
            rows = [row for group in state_groups for row in group]
            batch = collate(rows); pred = model(batch)
            target = torch.tensor([(row['target'] - norm['mean']) / norm['std'] for row in rows])
            loss = (pred - target).square().mean()
            pair_losses = []; offset = 0
            for group in state_groups:
                for i in range(len(group)):
                    for j in range(i + 1, len(group)):
                        difference = group[i]['target'] - group[j]['target']
                        if abs(difference) > 1e-9:
                            sign = 1 if difference > 0 else -1
                            pair_losses.append(torch.nn.functional.softplus(-sign * (pred[offset + i] - pred[offset + j])))
                offset += len(group)
            if pair_losses:
                loss = loss + 0.2 * torch.stack(pair_losses).mean()
            if not torch.isfinite(loss):
                raise ValueError('non-finite loss')
            model.zero_grad(); loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise ValueError('non-finite gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.mul_(1 - 0.01 * 1e-4); p.add_(p.grad, alpha=-0.01)
            losses.append(float(loss.detach()))
        predictions = predict(model, validation, norm); metrics = evaluate(validation, predictions)
        key = (metrics['meanObservedRegretCells'], metrics['MAECells'])
        history.append({'epoch': epoch, 'trainLoss': sum(losses) / len(losses), 'validation': metrics})
        if best is None or key < best['key']:
            best = {'key': key, 'epoch': epoch, 'metrics': metrics,
                'state': {k: v.clone() for k, v in model.state_dict().items()}}; wait = 0
        else:
            wait += 1
            if wait >= 15:
                break
    model.load_state_dict(best['state'])
    directory = OUTPUT / f'{kind}-{seed}'; directory.mkdir(parents=True, exist_ok=True)
    torch.save({'version': VERSION, 'kind': kind, 'seed': seed, 'epoch': best['epoch'],
        'state': best['state'], 'normalization': norm}, directory / 'checkpoint.pt')
    write_json(directory / 'history.json', history)
    write_jsonl(directory / 'validation-predictions.jsonl', [dict(stateId=row['stateId'], actionId=row['actionId'],
        truth=row['target'], predicted=value) for row, value in zip(validation, predict(model, validation, norm))])
    return {'kind': kind, 'seed': seed, 'bestEpoch': best['epoch'], 'validation': best['metrics'],
        'checkpoint': str((directory / 'checkpoint.pt').relative_to(OUTPUT)),
        'sha256': sha256_file(directory / 'checkpoint.pt')}


def main():
    manifest = read_json(SOURCE / 'manifest.json')
    for name, expected in manifest['files'].items():
        if sha256_file(SOURCE / name) != expected:
            raise ValueError(f'source hash mismatch: {name}')
    source_report = read_json(SOURCE / 'quality-report.json')
    if not source_report['qualityPassed'] or not source_report['actionRankingGate']:
        raise ValueError('A3 quality gate failed')
    states = read_jsonl(SOURCE / 'decision-states.jsonl')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prereg = {'version': VERSION, 'sourceManifestSha256': sha256_file(SOURCE / 'manifest.json'),
        'scriptSha256': sha256_file(Path(__file__)), 'seeds': [20261021, 20261022, 20261023],
        'maxEpochs': 80, 'patience': 15, 'selection': 'validation-observed-regret-then-MAE',
        'testLabelsUsed': False, 'formalTrainingEligible': False}
    if (OUTPUT / 'preregistration.json').exists():
        if read_json(OUTPUT / 'preregistration.json') != prereg:
            raise ValueError('output context mismatch; use new version')
        if (OUTPUT / 'report.json').exists():
            stored = read_json(OUTPUT / 'manifest.json')
            for name, expected in stored['files'].items():
                if sha256_file(OUTPUT / name) != expected:
                    raise ValueError(f'output hash mismatch: {name}')
            print(json.dumps(read_json(OUTPUT / 'report.json'), ensure_ascii=False)); return
    write_json(OUTPUT / 'preregistration.json', prereg)
    splits = {name: [] for name in ['train', 'validation', 'test']}
    for state in states:
        if not state['stateLabelMask']:
            continue
        for action in state['actions']:
            row = encode(state, action)
            if state['split'] != 'test':
                row['target'] = action['bestObservedRemainingLengthCells']
            splits[state['split']].append(row)
    norm = normalization(splits['train']); write_json(OUTPUT / 'normalization.json', norm)
    for name, rows in splits.items():
        write_jsonl(OUTPUT / f'{name}-graphs.jsonl', rows)
    write_json(OUTPUT / 'feature-schema.json', {'version': VERSION, 'models': MODELS,
        'nodeDimension': 17, 'edgeDimension': 4, 'globalDimension': 11,
        'regressionTarget': 'best-observed-remaining-centerline-length-cells',
        'featuresUseLabelsOrIds': False, 'testTargetsExported': False})
    runs = []
    for kind in ['gnn', 'mlp']:
        for seed in prereg['seeds']:
            run = train(kind, seed, splits['train'], splits['validation'], norm)
            runs.append(run); print(f"{kind} seed {seed}: {run['validation']}", flush=True)
    selected = min((run for run in runs if run['kind'] == 'gnn'),
        key=lambda run: (run['validation']['meanObservedRegretCells'], run['validation']['MAECells'], run['seed']))
    validation = splits['validation']
    rule_predictions = [1 if row['nodeFeatures'][-1][MODELS.index('2.glb')] else math.pi / 4 for row in validation]
    rng = random.Random(20261021)
    report = {'version': VERSION, 'sourceHashesVerified': True,
        'graphCounts': {name: len(rows) for name, rows in splits.items()},
        'stateCounts': source_report['bySplit'], 'featureDimensions': {'node': 17, 'edge': 4, 'global': 11},
        'normalizationFitSplit': 'train', 'runs': runs, 'selectedGnn': selected,
        'simpleLengthRuleValidation': evaluate(validation, rule_predictions),
        'fixedRandomValidation': evaluate(validation, [rng.random() for _ in validation]),
        'testEvaluated': False, 'testTargetsExported': False, 'allLossesAndGradientsFinite': True,
        'formalTrainingEligible': False, 'geometryNovelGeneralizationSupported': False,
        'limitation': 'Validation contains only three first-step states; results are exploratory.'}
    write_json(OUTPUT / 'report.json', report)
    files = [path for path in OUTPUT.rglob('*') if path.is_file() and path.name != 'manifest.json']
    write_json(OUTPUT / 'manifest.json', {'version': VERSION, 'files': {
        str(path.relative_to(OUTPUT)).replace('\\', '/'): sha256_file(path) for path in files}})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
