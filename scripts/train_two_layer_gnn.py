"""Train the staged pose GNN on default-clock, formal-stock two-layer rollouts."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = ROOT / 'output/two-layer-gnn-training'
MODULES = ROOT / 'algorithms/track_gnn/ml'
sys.path.insert(0, str(MODULES))

import torch
from torch.nn import functional as F
import rendered_pose3d_features_v1 as features
from rendered_pose3d_gnn_v1 import (
    MODEL_VERSION, Pose3DGNN, batch_graphs, decoded, preference_score, supervised_loss, tensor_graph,
)
from rendered_natural_drop_features_v1 import drop_check

SPEC = {
    'seed': 20261121, 'steps': 600, 'hidden': 32, 'rounds': 2,
    'batchPerTask': 20, 'rankBatch': 12, 'learningRate': .001,
    'weightDecay': .0001, 'gradientClip': 2., 'rankWeight': .15,
    'rankTemperature_s': .15, 'minimumObservedRankGap_s': .15,
}
TASKS = ('route-class', 'route-time', 'action-class', 'action-time')


def read_rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def hash_value(graph):
    data = json.dumps(graph, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def graphs_for_split(records, feature_keys):
    samples = []
    actions = {}
    for row in records:
        raw = features.graph_from_route(row['input'])
        feature_keys.add(hash_value(raw))
        success = row['completed']
        samples.append({'kind': 'route', 'graph': tensor_graph(raw), 'y': float(success),
                        'time': row['time_s'], 'id': row['id'], 'group': row['family'],
                        'stock': row['stock'], 'count': row['count'],
                        'upper': sum(entity['center_mm'][2] == 72 for entity in row['input']['entities'])})
        state = row['seed']
        placed = {entity['id']: entity for entity in state['entities']}
        visits = list(state['visits'])
        for step in row['steps']:
            key, action = step['inputKey'], step['action']
            before = {**state, 'entities': sorted(placed.values(), key=lambda entity: entity['id']),
                      'visits': list(visits)}
            if key not in actions:
                raw = features.graph_from_decision(before, action)
                feature_keys.add(hash_value(raw))
                actions[key] = {'kind': 'action', 'graph': tensor_graph(raw), 'id': key,
                                'group': step['stateKey'], 'trials': 0, 'successes': 0, 'time_sum': 0.}
            observed = actions[key]
            observed['trials'] += 1
            if success:
                observed['successes'] += 1
                observed['time_sum'] += row['time_s']
            for entity in action['newEntities']:
                placed[entity['id']] = entity
            visits.append(action['visit'])
        assert visits == row['input']['visits'] and len(placed) == len(row['input']['entities'])
    for action in actions.values():
        action['y'] = action['successes'] / action['trials']
        action['time'] = action['time_sum'] / action['successes'] if action['successes'] else None
        samples.append(action)
    return samples


def rank_pairs(samples):
    states = defaultdict(list)
    for index, sample in enumerate(samples):
        if sample['kind'] == 'action':
            states[sample['group']].append(index)
    pairs = []
    for state, indices in states.items():
        for a, b in itertools.combinations(indices, 2):
            score_a = samples[a]['time_sum'] / samples[a]['trials']
            score_b = samples[b]['time_sum'] / samples[b]['trials']
            if abs(score_a - score_b) >= SPEC['minimumObservedRankGap_s']:
                pairs.append((a, b, state) if score_a > score_b else (b, a, state))
    return pairs


def sampling_tasks(samples):
    result = {}
    for task in TASKS:
        kind, target = task.split('-')
        indices = [i for i, s in enumerate(samples) if s['kind'] == kind and
                   (target == 'class' or s['time'] is not None)]
        groups = Counter(samples[i]['group'] for i in indices)
        weights = [1 / groups[samples[i]['group']] for i in indices]
        if target == 'class':
            mass = defaultdict(float)
            for i, weight in zip(indices, weights):
                mass[samples[i]['y'] > 0.] += weight
            assert len(mass) == 2, task
            weights = [w / mass[samples[i]['y'] > 0.] for i, w in zip(indices, weights)]
        assert indices, task
        result[task] = (indices, weights)
    return result


def predict(net, samples):
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(batch_graphs([s['graph'] for s in samples[i:i + 64]]))
                          for i in range(0, len(samples), 64)])


def mean(values):
    numbers = list(values)
    return sum(numbers) / len(numbers) if numbers else None


def prediction_metrics(pred, samples, indices, kind, training_mean):
    prob_key, time_key = ('routeProbability', 'routeMovingTime_s') if kind == 'route' else (
        'actionProbability', 'actionWitnessMovingTime_s')
    timed = [i for i in indices if samples[i]['time'] is not None]
    record = {'count': len(indices), 'timeLabels': len(timed),
              'brier': mean((pred[prob_key][i] - samples[i]['y']) ** 2 for i in indices),
              'timeMae_s': mean(abs(pred[time_key][i] - samples[i]['time']) for i in timed)}
    if kind == 'route':
        correct = lambda i: (pred[prob_key][i] >= .5) == bool(samples[i]['y'])
        recalls = [mean(correct(i) for i in indices if samples[i]['y'] == label) for label in (0, 1)]
        record.update(accuracy=mean(correct(i) for i in indices),
                      balancedAccuracy=mean(recalls) if all(r is not None for r in recalls) else None,
                      failedRecall=recalls[0], successRecall=recalls[1],
                      constantMeanTimeMae_s=mean(abs(training_mean - samples[i]['time']) for i in timed))
    return record


def evaluate(outputs, samples, pairs, training_mean, by_upper=False):
    pred = {key: value.tolist() for key, value in decoded(outputs).items()}
    route_indices = [i for i, row in enumerate(samples) if row['kind'] == 'route']
    action_indices = [i for i, row in enumerate(samples) if row['kind'] == 'action']
    result = {'route': prediction_metrics(pred, samples, route_indices, 'route', training_mean),
              'action': prediction_metrics(pred, samples, action_indices, 'action', training_mean)}
    if by_upper:
        groups = defaultdict(list)
        for i in route_indices:
            groups[samples[i]['upper']].append(i)
        result['upperBlocks'] = {str(count): prediction_metrics(pred, samples, indices, 'route', training_mean)
                                 for count, indices in sorted(groups.items())}
    rank, by_state = preference_score(outputs).tolist(), defaultdict(list)
    for good, other, state in pairs:
        by_state[state].append(1. if rank[good] > rank[other] else .5 if rank[good] == rank[other] else 0.)
    result['siblingPreference'] = {'pairs': len(pairs), 'states': len(by_state),
                                   'stateBalancedAccuracy': sum(sum(v) / len(v) for v in by_state.values()) / len(by_state)
                                   if by_state else None}
    return result


def train(fit, pairs):
    rng = random.Random(SPEC['seed'])
    torch.manual_seed(SPEC['seed'])
    net = Pose3DGNN(hidden=SPEC['hidden'], rounds=SPEC['rounds'])
    initial = {key: value.clone() for key, value in net.state_dict().items()}
    optimizer = torch.optim.AdamW(net.parameters(), lr=SPEC['learningRate'], weight_decay=SPEC['weightDecay'])
    task_data = sampling_tasks(fit)
    pair_counts = Counter(state for _, _, state in pairs)
    pair_weights = [1 / pair_counts[state] for _, _, state in pairs]
    history, began = [], time.perf_counter()
    for step in range(1, SPEC['steps'] + 1):
        net.train()
        optimizer.zero_grad()
        selections, targets = [], {}
        for task, (indices, weights) in task_data.items():
            start = len(selections)
            picked = rng.choices(indices, weights=weights, k=SPEC['batchPerTask'])
            field = 'y' if task.endswith('class') else 'time'
            selections.extend(picked)
            targets[task] = (slice(start, len(selections)), torch.tensor([fit[i][field] for i in picked], dtype=torch.float32))
        pair_start = len(selections)
        if pairs:
            selections.extend(index for a, b, _ in rng.choices(pairs, weights=pair_weights, k=SPEC['rankBatch']) for index in (a, b))
        prediction = net(batch_graphs([fit[i]['graph'] for i in selections]))
        losses = {task: supervised_loss(prediction[indices], target, task) for task, (indices, target) in targets.items()}
        if pairs:
            rank = preference_score(prediction[pair_start:]).reshape(-1, 2)
            losses['rank'] = SPEC['rankWeight'] * F.softplus(-(rank[:, 0] - rank[:, 1]) / SPEC['rankTemperature_s']).mean()
        loss = sum(losses.values())
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), SPEC['gradientClip'])
        optimizer.step()
        if step == 1 or step % 100 == 0:
            row = {'step': step, 'loss': float(loss.detach()), 'elapsed_s': time.perf_counter() - began}
            history.append(row)
            print(json.dumps(row), flush=True)
    changed = sum(not torch.equal(before, net.state_dict()[key]) for key, before in initial.items())
    assert changed
    return net, history, changed


def load_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['modelVersion'] == MODEL_VERSION and saved['featureVersion'] == features.VERSION
    model = Pose3DGNN(hidden=saved['spec']['hidden'], rounds=saved['spec']['rounds'])
    model.load_state_dict(saved['state_dict'])
    return model


def compare_previous(dir, evaluation):
    previous = TRAINING_ROOT / 'v1'
    report = json.loads((previous / 'report.json').read_text(encoding='utf-8'))
    old_model_path = previous / 'model.pt'
    assert sha_file(old_model_path) == report['checkpointSHA256']
    assert sha_file(dir / 'validation.jsonl.gz') == report['dataPins']['validation.jsonl.gz']
    old_fit = previous / 'fit.jsonl.gz'
    assert sha_file(old_fit) == report['dataPins']['fit.jsonl.gz']
    old_rows = read_rows(old_fit)
    old_mean = mean(row['time_s'] for row in old_rows if row['completed'])
    old_model = load_checkpoint(old_model_path)
    metrics = {name: evaluate(predict(old_model, samples), samples, pairs, old_mean, name == 'novel-validation')
               for name, (samples, pairs) in evaluation.items()}
    for key, value in report['validation']['route'].items():
        assert math.isclose(metrics['validation']['route'][key], value, rel_tol=1e-9), key
    old_families = {row['family'] for row in old_rows}
    novel_records = read_rows(dir / 'novel-validation.jsonl.gz')
    return {'checkpointSHA256': report['checkpointSHA256'], 'metrics': metrics,
            'novelFamilyOverlapWithPreviousFit': sum(row['family'] in old_families for row in novel_records)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=('v1', 'v2'), default='v1')
    args = parser.parse_args()
    out = TRAINING_ROOT / args.version
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    features.static_check = drop_check
    data_audit = json.loads((out / 'data-audit.json').read_text(encoding='utf-8'))
    names = ['fit', 'validation'] + (['novel-validation'] if args.version == 'v2' else [])
    files = [out / (name + '.jsonl.gz') for name in names]
    splits, seen = {}, set()
    for name, path in zip(names, files):
        feature_keys = set()
        samples = graphs_for_split(read_rows(path), feature_keys)
        assert not seen.intersection(feature_keys), 'Cross-split encoded feature overlap'
        seen.update(feature_keys)
        splits[name] = (samples, rank_pairs(samples))
    def counts(rows):
        return {kind: sum(s['kind'] == kind for s in rows) for kind in ('route', 'action')}
    print(json.dumps({'stage': 'graphs-ready', 'splits': {name: {**counts(samples), 'pairs': len(pairs)}
                      for name, (samples, pairs) in splits.items()}}), flush=True)
    fit, fit_pairs = splits.pop('fit')
    baseline = compare_previous(out, splits) if args.version == 'v2' else None
    net, history, changed = train(fit, fit_pairs)
    fit_mean = mean(s['time'] for s in fit if s['kind'] == 'route' and s['time'] is not None)
    data_pins = {p.name: sha_file(p) for p in [*files, out / 'data-audit.json']}
    checkpoint = {'modelVersion': MODEL_VERSION, 'featureVersion': features.VERSION,
                  'trainingVersion': 'two-layer-natural-drop-' + args.version,
                  'spec': SPEC, 'state_dict': net.state_dict(), 'dataPins': data_pins}
    model_path = out / 'model.pt'
    outputs = {name: predict(net, samples) for name, (samples, _) in splits.items()}
    torch.save(checkpoint, model_path)
    replay = load_checkpoint(model_path)
    assert all(torch.equal(outputs[name], predict(replay, samples)) for name, (samples, _) in splits.items())
    validation = {name: evaluate(outputs[name], samples, pairs, fit_mean, name == 'novel-validation')
                  for name, (samples, pairs) in splits.items()}
    results = {'trainingScope': 'formal-stock, 12–16 placed blocks, two layers, one planned natural drop, default solver step',
               'labels': {'route': 'Observed complete run and time to MK. Time trained on successful routes.',
                          'action': 'Empirical completion frequency and conditional mean time in the observed continuations of that state and action.',
                          'ranking': 'Same-state decisions compared by expected utility of their observed continuations.'},
               'spec': SPEC, 'dataAudit': data_audit, 'dataPins': data_pins, 'trainerSHA256': sha_file(Path(__file__)),
               'checkpointSHA256': sha_file(model_path), 'checkpointReplayExact': True, 'updatedParameterTensors': changed,
               'crossSplitExactFeatureOverlap': 0, 'reservedTestInventoriesEvaluated': False,
               'fit': evaluate(predict(net, fit), fit, fit_pairs, fit_mean), 'history': history, **validation}
    if baseline:
        results['previousModel'] = baseline
    save_json(out / 'report.json', results)
    print(json.dumps({'stage': 'finished', **validation}), flush=True)


if __name__ == '__main__':
    main()
