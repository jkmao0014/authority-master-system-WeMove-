"""Structure-grouped development retraining with the existing four-head GNN."""
import hashlib
import argparse
import itertools
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'algorithms/track_gnn'
sys.path.insert(0, str(MODULE / 'ml'))
import torch
from torch.nn import functional as F
import rendered_pose3d_features_v1 as features
from serve_rendered_pose3d_boundary_v1 import roundoff_static_check
from rendered_pose3d_gnn_v1 import Pose3DGNN, tensor_graph, batch_graphs, MODEL_VERSION, supervised_loss, preference_score
from train_rendered_pose3d_v1 import evaluate, physical_weights, predict, decoded_predictions, pair_metrics

features.static_check = roundoff_static_check
DATA = ROOT / 'output/gnn-long-training/v1/data'
OUT = ROOT / 'output/gnn-long-training/v1/model'
OLD = MODULE / 'ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048'
SPEC = dict(seeds=[2026111801, 2026111802, 2026111803], steps=800, hidden=32, rounds=2,
            learningRate=.001, weightDecay=.0001, batchPerTask=24, rankBatch=32,
            gradientClip=2., rankLossWeight=.25, rankTemperature_s=.1, rankMinimumGap_s=.1,
            selection='Final fixed step, equal mean of all three predetermined fresh seeds',
            timeTarget='One physically observed successful full completion, retaining the best observed witness for duplicate actions',
            newActionLabels='Positive actions have a measured successful full-completion witness. New negative action labels apply only to terminal actions.',
            tasks=['route-class', 'route-time', 'action-class', 'action-time'])


def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def rows(file):
    return [json.loads(line) for line in file.read_text(encoding='utf-8-sig').splitlines() if line]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def canonical_structure(input_):
    first = next(body for body in input_['entities'] if body['id'] == input_['visits'][0]['entityId'])
    anchor = first['center_mm']
    turns = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
             [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]]
    variants = []
    for rotation in turns:
        bodies = {}
        for body in input_['entities']:
            point = [value - anchor[index] if index < 2 else value for index, value in enumerate(body['center_mm'])]
            coordinates = [round(sum(a * b for a, b in zip(row, point)), 6) for row in rotation]
            bodies[body['id']] = dict(model=body['model'],
                center=[int(value) if value == int(value) else value for value in coordinates],
                rotation=[[sum(rotation[i][k] * body['rotation'][k][j] for k in range(3)) for j in range(3)] for i in range(3)])
        visits = [dict(entity=bodies[visit['entityId']], input=visit['input']['portId'],
                       output=visit['output']['portId'] if visit['output'] else None) for visit in input_['visits']]
        variants.append(digest(dict(entities=sorted(bodies.values(), key=digest), visits=visits)))
    return min(variants)


def route_topology_key(input_):
    models = {body['id']: body['model'] for body in input_['entities']}
    order = {}
    visits = []
    for visit in input_['visits']:
        id_ = visit['entityId']
        order.setdefault(id_, len(order))
        visits.append([models[id_], order[id_]])
    supports = Counter(model for id_, model in models.items() if id_ not in order)
    return digest(dict(visits=visits, supports=sorted(supports.items())))


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != root:
            next_value = self.parent[value]
            self.parent[value] = root
            value = next_value
        return root

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def prepare():
    samples = []
    components = Components()
    family_groups, feature_groups, state_groups, topology_groups = {}, {}, {}, {}
    physical_targets = defaultdict(set)

    def add(kind, id_, input_, y, target, cls, timed, physical, family, layers, total, old_fit=False):
        graph = features.graph_from_route(input_) if kind == 'routes' else features.graph_from_decision(**input_)
        key = kind + ':' + digest(graph)
        state_key = None if kind == 'routes' else digest(features.graph_from_route(input_['state']))
        components.find(physical)
        if kind == 'routes':
            topology = route_topology_key(input_)
            if topology in topology_groups:
                components.join(physical, topology_groups[topology])
            else:
                topology_groups[topology] = physical
        for mapping, group in ((family_groups, family), (feature_groups, key), (state_groups, state_key)):
            if group is None:
                continue
            if group in mapping:
                components.join(physical, mapping[group])
            else:
                mapping[group] = physical
        samples.append(dict(kind=kind, id=id_, input=input_, physical=physical, family=family,
            featureKey=key, stateKey=state_key, graph=tensor_graph(graph), y=y, time=target,
            classificationMask=bool(cls), timeMask=bool(timed), layers=layers, total=total, oldFit=old_fit))
        if kind == 'routes' and cls:
            physical_targets[physical].add(y)

    legacy = DATA / 'legacy'
    contexts = {(value['sourceDataset'], value['id']): value for value in read(legacy / 'contexts.json')['contexts']}
    route_inputs = {}
    for kind in ('routes', 'decisions'):
        labels = {value['sampleId']: value for value in rows(legacy / (kind + '.labels.jsonl'))}
        for value in rows(legacy / (kind + '.inputs.jsonl')):
            label = labels[value['sampleId']]
            context = contexts[label['sourceDataset'], value['layoutId']]
            route = kind == 'routes'
            physical_input = value['input'] if route else None
            if route:
                route_inputs[label['sourceDataset'], value['layoutId']] = physical_input
            if not route:
                physical_input = route_inputs[label['sourceDataset'], value['layoutId']]
            physical = canonical_structure(physical_input)
            y = label['admissibleLabel'] if route else label['admissibleWitnessLabel']
            target = label['successfulMovingTime_s'] if route else label['observedFullCompletionMovingTime_s']
            timed = label['timeRegressionMask'] if route else y == 1 and target is not None
            add(kind, 'legacy:' + value['sampleId'], value['input'], y, target, label['classificationMask'], timed,
                physical, 'legacy:' + value.get('componentId', context['structureKey']), context['layers'], len(context['plan']['entities']), value['role'] == 'fit')

    for value in rows(DATA / 'qualified-contexts.jsonl'):
        physical = canonical_structure(value['input'])
        add('routes', value['id'] + ':route', value['input'], value['target'], value['time_s'], True, value['target'] == 1,
            physical, 'new:' + value['family'], value['layers'], value['total'])
        for decision in value['decisions']:
            terminal = decision['action']['visit']['output'] is None
            if value['target'] == 0 and not terminal:
                continue
            add('decisions', value['id'] + ':' + str(decision['index']),
                dict(state=decision['state'], action=decision['action']), value['target'], value['time_s'], terminal or value['target'] == 1, value['target'] == 1,
                physical, 'new:' + value['family'], value['layers'], value['total'])

    ambiguous = {physical for physical, targets in physical_targets.items() if len(targets) > 1}
    samples = [sample for sample in samples if sample['physical'] not in ambiguous]
    grouped = defaultdict(list)
    for sample in samples:
        grouped[components.find(sample['physical'])].append(sample)
    forced_fit = {key for key, group in grouped.items() if any(sample['oldFit'] for sample in group)}
    eligible = sorted(set(grouped) - forced_fit, key=lambda key: digest(['20261118', key]))
    holdout_count = max(1, len(eligible) // 4) if eligible else 0
    held_out = set(eligible[:holdout_count])
    assert held_out, 'No isolated structure component available for development holdout'
    for sample in samples:
        sample['role'] = 'held-out-structures' if components.find(sample['physical']) in held_out else 'fit'

    deduplicated = {}
    for sample in samples:
        key = sample['featureKey']
        previous = deduplicated.get(key)
        if previous:
            assert previous['role'] == sample['role']
            # Successful witness regression uses one observed completion, selected on its label only.
            if sample['timeMask'] and (not previous['timeMask'] or sample['time'] > previous['time']):
                deduplicated[key] = sample
        else:
            deduplicated[key] = sample
    samples = list(deduplicated.values())
    decisions = defaultdict(list)
    for index, sample in enumerate(samples):
        if sample['kind'] == 'decisions':
            decisions[sample['stateKey']].append(index)
    pairs = []
    for state_key, indices in decisions.items():
        successes = sorted((i for i in indices if samples[i]['timeMask']), key=lambda i: -samples[i]['time'])[:8]
        failures = [i for i in indices if samples[i]['classificationMask'] and samples[i]['y'] == 0][:2]
        for a, b in itertools.combinations(successes, 2):
            if samples[a]['time'] - samples[b]['time'] >= SPEC['rankMinimumGap_s']:
                pairs.append(dict(winner=a, loser=b, stateKey=state_key, role=samples[a]['role'], reason='separated-observed-successful-times'))
        for a, b in itertools.product(successes, failures):
            pairs.append(dict(winner=a, loser=b, stateKey=state_key, role=samples[a]['role'], reason='observed-success-vs-terminal-failure'))
    physical_roles, feature_roles, state_roles = defaultdict(set), defaultdict(set), defaultdict(set)
    for sample in samples:
        physical_roles[sample['physical']].add(sample['role'])
        feature_roles[sample['featureKey']].add(sample['role'])
        if sample['stateKey']:
            state_roles[sample['stateKey']].add(sample['role'])
    assert all(len(roles) == 1 for mapping in (physical_roles, feature_roles, state_roles) for roles in mapping.values())
    audit = dict(graphs=len(samples), physicalStructures=len(physical_roles), connectedComponents=len(grouped),
        forcedFitComponents=len(forced_fit), heldOutComponents=len(held_out), ambiguousStructuresExcluded=len(ambiguous),
        graphsByRole=dict(Counter(sample['role'] for sample in samples)),
        usableByRole=dict(Counter(sample['role'] for sample in samples if sample['classificationMask'] or sample['timeMask'])),
        physicalByRole=dict(Counter(next(iter(roles)) for roles in physical_roles.values())),
        physicalByLayer=dict(Counter(next(sample['layers'] for sample in samples if sample['physical'] == physical) for physical in physical_roles)),
        physicalBySize=dict(Counter(next(sample['total'] for sample in samples if sample['physical'] == physical) for physical in physical_roles)),
        crossRolePhysicalAliases=0, crossRoleFeatureAliases=0, crossRolePartialStates=0,
        pairsByRole=dict(Counter(pair['role'] for pair in pairs)), independentTest=False,
        grouping='Shared lineage, normalized geometry, ordered model/reuse topology, actual feature graphs and partial-state graphs',
        holdoutUse='Development structure holdout; no optimization, seed or checkpoint choice uses these outcomes')
    return samples, pairs, audit


def evaluate_all(predictions, samples, pairs):
    results = {}
    for role in ('fit', 'held-out-structures'):
        selected_pairs = [pair for pair in pairs if pair['role'] == role]
        ranking = pair_metrics(predictions, selected_pairs) if selected_pairs else None
        if ranking:
            ranking['scope'] = 'Development ' + role + ' observed comparisons'
        results[role] = dict(metrics=evaluate(predictions, samples, role), ranking=ranking)
    return results


def train(seed, samples, pairs, protocol_sha):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    net = Pose3DGNN(hidden=32, rounds=2)
    initial = {key: value.clone() for key, value in net.state_dict().items()}
    optimizer = torch.optim.AdamW(net.parameters(), lr=SPEC['learningRate'], weight_decay=SPEC['weightDecay'])
    tasks = {}
    for task in SPEC['tasks']:
        kind = 'routes' if task.startswith('route') else 'decisions'
        mask = 'classificationMask' if task.endswith('class') else 'timeMask'
        indices = [i for i, sample in enumerate(samples) if sample['role'] == 'fit' and sample['kind'] == kind and sample[mask]]
        assert indices, task
        balance = task.endswith('class') and {samples[i]['y'] for i in indices} == {0, 1}
        tasks[task] = indices, physical_weights(samples, indices, balance=balance)
    fit_pairs = [pair for pair in pairs if pair['role'] == 'fit']
    pair_counts = Counter(pair['stateKey'] for pair in fit_pairs)
    pair_weights = [1 / pair_counts[pair['stateKey']] for pair in fit_pairs]
    history = []
    started = time.perf_counter()
    for step in range(1, SPEC['steps'] + 1):
        net.train()
        optimizer.zero_grad()
        selected, bounds = [], {}
        for task, (indices, weights) in tasks.items():
            start = len(selected)
            selected.extend(rng.choices(indices, weights=weights, k=SPEC['batchPerTask']))
            bounds[task] = start, len(selected)
        rank_start = len(selected)
        chosen_pairs = rng.choices(fit_pairs, weights=pair_weights, k=SPEC['rankBatch']) if fit_pairs else []
        selected.extend(index for pair in chosen_pairs for index in (pair['winner'], pair['loser']))
        output = net(batch_graphs([samples[index]['graph'] for index in selected]))
        losses = {}
        for task, (a, b) in bounds.items():
            field = 'y' if task.endswith('class') else 'time'
            target = torch.tensor([samples[index][field] for index in selected[a:b]], dtype=torch.float32)
            losses[task] = supervised_loss(output[a:b], target, task)
        loss = sum(losses.values())
        if chosen_pairs:
            score = preference_score(output[rank_start:]).reshape(-1, 2)
            rank_loss = F.softplus(-(score[:, 0] - score[:, 1]) / SPEC['rankTemperature_s']).mean()
            loss = loss + SPEC['rankLossWeight'] * rank_loss
        assert torch.isfinite(loss)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), SPEC['gradientClip'])
        assert torch.isfinite(norm)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            row = dict(seed=seed, step=step, loss=float(loss.detach()), elapsed_s=time.perf_counter() - started)
            history.append(row)
            print(json.dumps(row), flush=True)
    net.eval()
    expected = predict(net, samples)
    member = OUT / str(seed)
    member.mkdir(exist_ok=True)
    checkpoint = dict(modelVersion=MODEL_VERSION, featureVersion=features.VERSION, spec=SPEC, seed=seed,
        state_dict=net.state_dict(), protocolSHA256=protocol_sha, selectedStep=SPEC['steps'])
    torch.save(checkpoint, member / 'model.pt')
    loaded = torch.load(member / 'model.pt', weights_only=True)
    replay = Pose3DGNN(hidden=32, rounds=2)
    replay.load_state_dict(loaded['state_dict'])
    replay.eval()
    assert torch.equal(expected, predict(replay, samples))
    changed = sum(not torch.equal(initial[key], value) for key, value in net.state_dict().items())
    assert changed > 0
    write(member / 'history.json', history)
    write(member / 'audit.json', dict(checkpointReplayExact=True, changedTensors=changed, optimizerSteps=SPEC['steps']))
    return decoded_predictions(expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    samples, pairs, audit = prepare()
    if args.prepare_only:
        write(DATA.parent / 'data-precheck.json', audit)
        print(json.dumps(audit), flush=True)
        return
    if (OUT / 'protocol.json').exists() and not (OUT / 'review-manifest.json').exists():
        assert OUT.resolve().parent == (ROOT / 'output/gnn-long-training/v1').resolve()
        archive = OUT.with_name('model-incomplete-' + str(time.time_ns()))
        assert archive.parent == OUT.parent and not archive.exists()
        OUT.rename(archive)
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'protocol.json').exists(), 'This completed experiment directory is reserved'
    data_files = [DATA / 'qualified-contexts.jsonl', DATA / 'qualification.json', DATA / 'legacy-source-pins.json',
                  ROOT / 'output/gnn-cache/v1/api-cases.json', DATA.parent / 'growth-protocol.json',
                  *sorted((DATA / 'legacy').glob('*'))]
    old_manifest = read(OLD / 'review-manifest.json')
    for file, expected in old_manifest['files'].items():
        assert sha(OLD / file) == expected, file
    old_protocol = read(OLD / 'protocol.json')
    sources = [Path(__file__), ROOT / 'scripts/prepare_gnn_long_training.mjs', ROOT / 'scripts/lib/gnn-training-structure.mjs',
        ROOT / 'scripts/lib/gnn-local-extension.mjs', MODULE / 'ml/rendered_pose3d_gnn_v1.py',
        MODULE / 'ml/rendered_pose3d_features_v1.py', MODULE / 'ml/serve_rendered_pose3d_boundary_v1.py',
        OLD / 'review-manifest.json', OLD / 'protocol.json']
    sources.extend(OLD / str(seed) / 'model.pt' for seed in old_protocol['spec']['seeds'])
    protocol = dict(spec=SPEC, audit=audit, featureVersion=features.VERSION, modelVersion=MODEL_VERSION,
        sourcePins={file.relative_to(ROOT).as_posix(): sha(file) for file in sources},
        dataPins={file.relative_to(ROOT).as_posix(): sha(file) for file in data_files},
        physicsSHA256=sha(MODULE / 'assets/vendor/wemove-numerics/v1/marble-sim.mjs'),
        runtimeSHA256=sha(MODULE / 'runtime-manifest.json'), oldModelDirectory=str(OLD),
        qualification='Original six-setting data plus newly measured three-frequency native-order development data',
        independentTest=False, realWorldValidated=False, frozenBeforeOptimizer=True)
    write(OUT / 'protocol.json', protocol)
    write(OUT / 'data-audit.json', audit)
    with (OUT / 'sample-ledger.jsonl').open('w', encoding='utf-8') as stream:
        for sample in samples:
            stream.write(json.dumps({key: value for key, value in sample.items() if key not in ('graph', 'input')}) + '\n')
    old_predictions = []
    for seed in old_protocol['spec']['seeds']:
        checkpoint = torch.load(OLD / str(seed) / 'model.pt', weights_only=True)
        net = Pose3DGNN(hidden=checkpoint['spec']['hidden'], rounds=checkpoint['spec']['rounds'])
        net.load_state_dict(checkpoint['state_dict'])
        old_predictions.append(decoded_predictions(predict(net, samples)))
    def mean(members):
        return [{key: sum(member[index][key] for member in members) / len(members) for key in members[0][index]}
                for index in range(len(samples))]
    baseline = mean(old_predictions)
    print(json.dumps(dict(stage='data-frozen', audit=audit)), flush=True)
    members = [train(seed, samples, pairs, sha(OUT / 'protocol.json')) for seed in SPEC['seeds']]
    prediction = mean(members)
    report = dict(trained=True, deployed=False, audit=audit, spec=SPEC,
        old=evaluate_all(baseline, samples, pairs), new=evaluate_all(prediction, samples, pairs),
        planningEvaluationPending=True, independentTest=False)
    write(OUT / 'report.json', report)
    with (OUT / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for sample, old, new in zip(samples, baseline, prediction):
            stream.write(json.dumps(dict(id=sample['id'], role=sample['role'], physical=sample['physical'],
                                        kind=sample['kind'], old=old, new=new)) + '\n')
    for file, expected in {**protocol['dataPins'], **protocol['sourcePins']}.items():
        assert sha(ROOT / file) == expected
    files = [OUT / 'protocol.json', OUT / 'data-audit.json']
    files.extend(OUT / str(seed) / name for seed in SPEC['seeds'] for name in ('model.pt', 'history.json', 'audit.json'))
    write(OUT / 'review-manifest.json', dict(files={file.relative_to(OUT).as_posix(): sha(file) for file in files}))
    print(json.dumps(dict(finished=True, directory=str(OUT), old=report['old']['held-out-structures'],
                         new=report['new']['held-out-structures'])), flush=True)


if __name__ == '__main__':
    main()
