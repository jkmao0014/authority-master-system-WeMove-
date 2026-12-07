"""F6-D: bounded-proof completion labels; unknowns never become negative labels."""
import json
import random
from pathlib import Path
import torch
from torch import nn
from train_ideal_prefix_gnn import encode
from ideal_motion_graph_v1 import (IdealMotionGNN, collate, read_json, read_jsonl,
    sha256_file, write_json, write_jsonl, set_seed)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'ml/data/phase6-ideal-prefix-feasibility-dev/v1.1'
OUTPUT = ROOT / 'ml/data/phase6-ideal-prefix-feasibility-gnn/v1'
VERSION = '6.3.8-F6-D-feasibility-gnn-v1'


def encode_record(row):
    graph = encode(row['state'], row['action'])
    nodes = row['state']['nodes'] + [row['action']['nextNode']]
    space = row['state']['context']['workspace']
    # Explicit wall distances are geometric inputs, not search/oracle outputs.
    for node, features in zip(nodes, graph['nodeFeatures']):
        features.extend([node['col'] / space['gridCols'], node['row'] / space['gridRows'],
            (space['gridCols'] - 1 - node['col']) / space['gridCols'],
            (space['gridRows'] - 1 - node['row']) / space['gridRows']])
    graph['globalFeatures'].extend([len(nodes) / (space['gridCols'] * space['gridRows']),
        (row['state']['context']['targetRouteLength'] - len(nodes)) / 12])
    return dict(graph, target=row['feasibilityLabel'], labelMask=row['feasibilityMask'],
        completionStatus=row['completionStatus'], split=row['split'], taskId=row['taskId'],
        taskFamilyId=row['taskFamilyId'], formalTrainingEligible=False)


class CompletionModel(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind = kind
        self.network = (IdealMotionGNN(21, 4, 13, hidden=32, layers=2) if kind == 'gnn' else
            nn.Sequential(nn.Linear(21 * 2 + 13, 32), nn.ReLU(), nn.Linear(32, 1)))

    def forward(self, batch):
        if self.kind == 'gnn':
            return self.network(batch)[:, 0]
        pooled = torch.stack([batch.nodes[batch.node_batch == i].mean(0) for i in range(len(batch.records))])
        last = torch.stack([batch.nodes[batch.node_batch == i][-1] for i in range(len(batch.records))])
        return self.network(torch.cat([pooled, last, batch.global_features], 1))[:, 0]


def predict(model, rows):
    model.eval()
    with torch.no_grad():
        return [float(value) for start in range(0, len(rows), 128)
            for value in torch.sigmoid(model(collate(rows[start:start + 128])))]


def metrics(rows, probabilities):
    truth = [row['target'] for row in rows]
    tp = sum(label == 1 and value >= .5 for label, value in zip(truth, probabilities))
    tn = sum(label == 0 and value < .5 for label, value in zip(truth, probabilities))
    positives = sum(truth); negatives = len(truth) - positives
    recall = tp / positives if positives else None
    specificity = tn / negatives if negatives else None
    bce = sum(-label * __import__('math').log(max(value, 1e-7))
        - (1-label) * __import__('math').log(max(1-value, 1e-7))
        for label, value in zip(truth, probabilities)) / len(rows)
    groups = {}
    for row, value in zip(rows, probabilities):
        groups.setdefault(row['stateId'], []).append((row, value))
    mixed = [group for group in groups.values() if {row['target'] for row, _ in group} == {0, 1}]
    hits = [sorted(group, key=lambda pair: (-pair[1], pair[0]['actionId']))[0][0]['target'] for group in mixed]
    return {'actions': len(rows), 'positive': positives, 'negative': negatives,
        'accuracy': (tp + tn) / len(rows), 'balancedAccuracy': (recall + specificity) / 2
            if recall is not None and specificity is not None else None,
        'recall': recall, 'specificity': specificity, 'BCE': bce,
        'confusionMatrix': [[tn, negatives-tn], [positives-tp, tp]],
        'mixedDecisionStates': len(mixed), 'top1FeasibleActionRate': sum(hits)/len(hits) if hits else None}


def train(kind, seed, training, validation):
    set_seed(seed); model = CompletionModel(kind); rng = random.Random(seed)
    positive = sum(row['target'] for row in training)
    weight = torch.tensor((len(training)-positive)/positive)
    best = None; history = []; waiting = 0
    for epoch in range(1, 61):
        model.train(); order = list(training); rng.shuffle(order); losses = []
        for start in range(0, len(order), 64):
            rows = order[start:start+64]
            prediction = model(collate(rows)); target = torch.tensor([row['target'] for row in rows], dtype=torch.float32)
            loss = nn.functional.binary_cross_entropy_with_logits(prediction, target, pos_weight=weight)
            if not torch.isfinite(loss): raise ValueError('nonfinite-loss')
            model.zero_grad(); loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise ValueError('nonfinite-gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.mul_(1-.01*1e-4); p.add_(p.grad, alpha=-.01)
            losses.append(float(loss.detach()))
        result = metrics(validation, predict(model, validation))
        key = (-result['balancedAccuracy'], result['BCE'])
        history.append({'epoch': epoch, 'trainLoss': sum(losses)/len(losses), 'validation': result})
        if best is None or key < best['key']:
            best = {'key': key, 'epoch': epoch, 'metrics': result,
                'state': {key: value.clone() for key, value in model.state_dict().items()}}; waiting = 0
        else:
            waiting += 1
            if waiting >= 12: break
    directory = OUTPUT / f'{kind}-{seed}'; directory.mkdir(parents=True, exist_ok=True)
    torch.save({'version': VERSION, 'kind': kind, 'seed': seed, 'epoch': best['epoch'],
        'state': best['state'], 'classificationThreshold': .5}, directory/'checkpoint.pt')
    model.load_state_dict(best['state'])
    write_json(directory/'history.json', history)
    write_jsonl(directory/'validation-predictions.jsonl', [dict(stateId=row['stateId'], actionId=row['actionId'],
        truth=row['target'], probability=value) for row, value in zip(validation, predict(model, validation))])
    return {'kind': kind, 'seed': seed, 'bestEpoch': best['epoch'], 'validation': best['metrics'],
        'checkpoint': str((directory/'checkpoint.pt').relative_to(OUTPUT)), 'sha256': sha256_file(directory/'checkpoint.pt')}


def main():
    manifest = read_json(SOURCE/'manifest.json')
    for name, expected in manifest['files'].items():
        if sha256_file(SOURCE/name) != expected: raise ValueError(f'source-hash-mismatch:{name}')
    quality = read_json(SOURCE/'quality-report.json')
    if not quality['qualityPassed']: raise ValueError('source-quality-failed')
    prereg = {'version': VERSION, 'sourceManifestSha256': sha256_file(SOURCE/'manifest.json'),
        'scriptSha256': sha256_file(Path(__file__)),
        'encoderSha256': sha256_file(ROOT/'ml/train_ideal_prefix_gnn.py'),
        'architectureSha256': sha256_file(ROOT/'ml/ideal_motion_graph_v1.py'),
        'seeds': [20261029, 20261030, 20261031], 'maxEpochs': 60, 'patience': 12,
        'learningRate': .01, 'weightDecay': 1e-4, 'clipGradient': 1,
        'selection': 'validation-balanced-accuracy-then-BCE', 'classificationThreshold': .5,
        'classWeightFitSplit': 'train', 'unknownsExcluded': True,
        'normalization': 'fixed-geometric-divisors-no-data-fit',
        'testLabelsUsed': False, 'formalTrainingEligible': False}
    if (OUTPUT/'preregistration.json').exists():
        if read_json(OUTPUT/'preregistration.json') != prereg: raise ValueError('model-context-mismatch')
        if (OUTPUT/'report.json').exists():
            for name, expected in read_json(OUTPUT/'manifest.json')['files'].items():
                if sha256_file(OUTPUT/name) != expected: raise ValueError('output-hash-mismatch')
            print(json.dumps(read_json(OUTPUT/'report.json'), ensure_ascii=False)); return
    write_json(OUTPUT/'preregistration.json', prereg)
    graphs = [encode_record(row) for row in read_jsonl(SOURCE/'action-records.jsonl')]
    write_jsonl(OUTPUT/'graphs.jsonl', graphs)
    splits = {split: [row for row in graphs if row['split'] == split and row['labelMask']]
        for split in ['train', 'validation']}
    for split, rows in splits.items():
        if {row['target'] for row in rows} != {0, 1}: raise ValueError(f'missing-class:{split}')
    owners = {}
    for row in graphs:
        for key in ['taskFamilyId', 'stateId']:
            identity = (key, row[key])
            if identity in owners and owners[identity] != row['split']: raise ValueError('split-leakage')
            owners[identity] = row['split']
    results = []
    for kind in ['gnn', 'mlp']:
        for seed in prereg['seeds']:
            result = train(kind, seed, splits['train'], splits['validation']); results.append(result)
            print(json.dumps(result), flush=True)
    choose = lambda row: (-row['validation']['balancedAccuracy'], row['validation']['BCE'], row['seed'])
    report = {'version': VERSION, 'graphs': len(graphs),
        'labeled': {key: len(value) for key, value in splits.items()},
        'unknownExcluded': sum(not row['labelMask'] for row in graphs), 'dimensions': [21, 4, 13],
        'models': results, 'selectedGnn': min([row for row in results if row['kind']=='gnn'], key=choose),
        'selectedMlp': min([row for row in results if row['kind']=='mlp'], key=choose),
        'constantPriorBaseline': metrics(splits['validation'],
            [sum(row['target'] for row in splits['train'])/len(splits['train'])]*len(splits['validation'])),
        'testLabelsUsed': False, 'formalTrainingEligible': False, 'qualityPassed': True,
        'limitations': ['development-validation-not-independent-test',
            'shared-prefix-geometries-exist', 'completion-probability-is-not-physical-capture-probability',
            'search-benefit-not-yet-tested']}
    write_json(OUTPUT/'report.json', report)
    files = [path for path in OUTPUT.rglob('*') if path.is_file() and path.name!='manifest.json']
    write_json(OUTPUT/'manifest.json', {'files': {str(path.relative_to(OUTPUT)): sha256_file(path) for path in files}})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
