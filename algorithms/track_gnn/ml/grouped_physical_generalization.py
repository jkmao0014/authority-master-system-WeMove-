"""P54-AI: bounded TRAIN120-only, whole-lineage grouped comparison.

The spatial-sequence baseline keeps coordinates, categories, visit order and
global context, but has no graph messages. It is NOT a global-inventory MLP.
No old/new validation labels are parsed; held-out TRAIN groups are diagnostic.
"""
import argparse
import copy
import io
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_sequence
import physical_learnability_audit as audit
import observed_validation_graph as graph
import horizon120_observed_graph as observed
from horizon120_pair_development import OrderedVisitGNN
import component_supervision_development as objective_source

ROOT = audit.ROOT
VERSION = 'train120-component-heldout-generalization-p54ai-v1'
PARENT = ROOT/'ml/experiments/observed-validation-development/p54ai-v1'
GEOMETRY = Path('output/hard-ranking-gap-fill/p54ag-v1/fc81b36f64720df1')
AH = Path('output/physical-learnability-audit-qa/p54ah-v1/2026-10-24T07-23-56-279Z')
METHODS = ('spatial-sequence', 'ordered-gnn')
SEEDS = (20261024, 20261025)
SPEC = dict(folds=3, componentsPerHeldoutFold=6, seed=20261024, methods=list(METHODS), seeds=list(SEEDS),
    updates=300, maximumNewRuns=12, maximumOptimizerSteps=3600, hidden=24, learningRate=.001,
    optimizer='Adam', weightDecay=0., threads=1, device='cpu', deterministic=True,
    split='label-blind descending group size; SHA tie; greedy route count with six-group capacity; whole expanded-closure groups',
    normalization='new per-fold population statistics fit only on optimization TRAIN IDs; static vocabulary unchanged',
    objective='unchanged P54Z sum4 masked regression MSE + capture BCE +0.1failureCE +0.1component-balanced time pairs +0.1component-balanced capture contrasts',
    pairs='original74 static TRAIN pairs, filter wholly within fold; failure/censored masks unchanged',
    ranking='captureProbability * max(predictedSuccessfulTime,0); stable candidateId ties',
    classificationThreshold=.5, endpoint='fixed final300; no holdout evaluation during training, early stop, checkpoint or seed selection',
    batch='one independently seeded TRAIN-fold permutation, shared across methods; full batch repeated300 times',
    initialization='same seed, construct full ordered GNN then remove graph-only parameters in baseline; retained named initial tensors identical',
    comparison='message-passing encoder bundle vs spatial ordered-sequence baseline; unequal parameters/FLOPs, equal update count',
    interpretation='retrospective development on formerly trained TRAIN120; fresh models, not independent final testing or proof of universal GNN ability',
    newPhysicalRuns=0, oldValidationLabelsParsed=0, reservedValidationLabelsParsed=0, testOpened=False,
    automaticWebPromotion=False, formalTrainingEligible=False)
CODE = ('ml/grouped_physical_generalization.py', 'ml/test_grouped_physical_generalization.py',
        'scripts/run-grouped-physical-generalization.mjs', 'ml/physical_learnability_audit.py',
        'ml/horizon120_pair_development.py', 'ml/component_supervision_development.py',
        'ml/observed_validation_graph.py', 'ml/horizon120_observed_graph.py', 'ml/unified_physical_graph.py')


@contextmanager
def train_source_guard():
    original = Path.read_text
    def guarded(path, *args, **kwargs):
        if path.name in ('validation-new.jsonl', 'test-sealed-new.jsonl') or 'test-v' in path.name:
            raise ValueError('P54AI-non-TRAIN-label-read')
        return original(path, *args, **kwargs)
    with patch.object(Path, 'read_text', guarded):
        yield


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def load_source():
    tracked = {}
    with train_source_guard():
        m = audit.checked_manifest(audit.GRAPH, 'data-manifest.json', tracked)
        audit.require(m['contextHash'] == '9c65047325a2f4d336d35e0eebbe7b18fcd37413595b7e498468e1afa1ad1804', 'source-context')
        audit.checked_manifest(GEOMETRY, 'output-manifest.json', tracked)
        audit.checked_manifest(AH, 'output-manifest.json', tracked)
        q = audit.read(ROOT/AH/'verification-report.json')
        audit.require(q['allChecksPassed'] and q['unitAndFrozenEvidenceTests'] == 30 and not q['testOpened'], 'AH-QA')
        for f, h in q['sourceHashes'].items():
            audit.require(audit.file_sha(ROOT/f) == h, 'AH-code-drift')
        graphs = audit.lines(ROOT/audit.GRAPH/'train-new.jsonl')
        pairs = audit.read(ROOT/audit.GRAPH/'train-pairs.json')
        registry = audit.read(ROOT/audit.GRAPH/'vocabulary.json')
        closure = audit.read(ROOT/GEOMETRY/'component-audit.json')
    audit.require(len(graphs) == 120 and len({g['candidateId'] for g in graphs}) == 120, 'TRAIN120')
    audit.require(all(g['reservedRole'] == 'train-new' and not g['formalTrainingEligible'] for g in graphs), 'source-role')
    audit.require(closure['noCrossRoleLeakage'] and closure['ancestorResourceShapeClosureApplied'], 'expanded-closure')
    owner = {cid: c['componentId'] for c in closure['components'] for cid in c['candidateIds']}
    groups = {g['candidateId']: owner.get(g['candidateId'], g['componentId']) for g in graphs}
    # Old components without any new descendant are absent from AG's new-role
    # component listing. They retain their original closure; never split one.
    old = defaultdict(set)
    for g in graphs:
        old[g['componentId']].add(groups[g['candidateId']])
    audit.require(all(len(v) == 1 for v in old.values()) and len(set(groups.values())) == 18, '18-whole-components')
    return graphs, pairs, registry, groups, tracked


def split_folds(graphs, groups):
    grouped = defaultdict(list)
    for g in graphs:
        grouped[groups[g['candidateId']]].append(g['candidateId'])
    audit.require(len(grouped) == 18, 'split18groups')
    order = sorted(grouped, key=lambda c: (-len(grouped[c]), audit.sha([SPEC['seed'], c])))
    bins = [dict(groups=[], ids=[]) for _ in range(3)]
    for component in order:
        eligible = [i for i, b in enumerate(bins) if len(b['groups']) < 6]
        i = min(eligible, key=lambda j: (len(bins[j]['ids']), len(bins[j]['groups']), j))
        bins[i]['groups'].append(component)
        bins[i]['ids'].extend(grouped[component])
    folds = []
    for i, b in enumerate(bins):
        held = set(b['ids'])
        folds.append(dict(fold=i, heldoutComponentIds=sorted(b['groups']),
            heldoutCandidateIds=[g['candidateId'] for g in graphs if g['candidateId'] in held],
            optimizationCandidateIds=[g['candidateId'] for g in graphs if g['candidateId'] not in held]))
    audit.require(CounterIds(folds) == CounterIdsFromGraphs(graphs), 'each-route-heldout-once')
    for f in folds:
        for key in ('taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId'):
            train = {g[key] for g in graphs if g['candidateId'] in f['optimizationCandidateIds']}
            held = {g[key] for g in graphs if g['candidateId'] in f['heldoutCandidateIds']}
            audit.require(train.isdisjoint(held), 'fold-lineage-' + key)
    return folds


def CounterIds(folds):
    from collections import Counter
    return Counter(c for f in folds for c in f['heldoutCandidateIds'])


def CounterIdsFromGraphs(graphs):
    from collections import Counter
    return Counter(g['candidateId'] for g in graphs)


def fit_fold_normalizer(graphs, allowed_ids):
    audit.require([g['candidateId'] for g in graphs] == list(allowed_ids) and len(set(allowed_ids)) == len(allowed_ids), 'normalizer-optimization-IDs')
    audit.require(all(g['reservedRole'] == 'train-new' for g in graphs), 'normalizer-role')
    return dict(version=VERSION, candidateIds=list(allowed_ids), heldoutOrValidationUsed=False,
        node=observed.fit_values([row for g in graphs for row in g['nodeRaw']], 29),
        edge=observed.fit_values([row for g in graphs for row in g['edgeRaw']], 17),
        global_=observed.fit_values([g['globalRaw'] for g in graphs], 136),
        regression=[observed.fit_values([[g['labels']['regressionRaw'][i]] for g in graphs if g['labels']['regressionLossMask'][i]], 1) for i in range(4)])


def normalized(graphs, norm):
    params = dict(norm, version=observed.VERSION, fitRole='train-new', validationOrTestUsed=False)
    params['global'] = params.pop('global_')
    return [observed.normalize(g, params) for g in graphs]


def fold_data(graphs, pairs, fold):
    by = {g['candidateId']: g for g in graphs}
    train = [by[c] for c in fold['optimizationCandidateIds']]
    held = [by[c] for c in fold['heldoutCandidateIds']]
    norm = fit_fold_normalizer(train, fold['optimizationCandidateIds'])
    train_pairs = [p for p in pairs if set(p['candidateIds']) <= set(fold['optimizationCandidateIds'])]
    held_pairs = [p for p in pairs if set(p['candidateIds']) <= set(fold['heldoutCandidateIds'])]
    audit.require(len(train_pairs)+len(held_pairs) == len(pairs), 'no-cross-fold-pairs')
    audit.require({g['labels']['classificationRaw'][0] for g in train} == {0, 1}, 'train-both-classes')
    audit.require(all(p['count'] > 0 for p in norm['regression']), 'nonempty-regression-targets')
    audit.require(any(p['usableObservedTimePair'] for p in train_pairs), 'training-time-pairs')
    return dict(train=normalized(train, norm), heldout=normalized(held, norm), normalization=norm,
                trainPairs=train_pairs, heldoutPairs=held_pairs)


class SpatialSequence(OrderedVisitGNN):
    """Same initial shared tensors, all node spatial features and ordered GRU.

    No adjacency, edge attributes, edge categories or message-passing parameters.
    """
    def __init__(self, registry):
        super().__init__(registry, SPEC['hidden'])
        for name in ('messages', 'updates', 'norms', 'edge_emb'):
            delattr(self, name)

    def forward(self, b):
        h = F.relu(self.node_in(torch.cat((b['x'], self.model_emb(b['model']), self.mode_emb(b['mode'])), dim=1)))
        pools = []
        count = len(b['candidateId'])
        for kind in (0, 1):
            mask = b['xRawKind'][:, kind]
            total = torch.zeros(count, h.shape[1], dtype=h.dtype).index_add(0, b['graphIndex'], h*mask[:, None])
            n = torch.zeros(count, dtype=h.dtype).index_add(0, b['graphIndex'], mask).clamp_min(1)
            pools.append(total/n[:, None])
        sequences = []
        for i in range(count):
            indices = ((b['graphIndex'] == i) & (b['xRawKind'][:, 1] == 1)).nonzero().flatten()
            sequences.append(h[indices[b['x'][indices, 21].argsort()]])
        _, last = self.visit_sequence(pack_sequence(sequences, enforce_sorted=False))
        representation = self.graph(torch.cat((*pools, last[-1], b['globalAttr']), dim=1))
        return dict(regression=self.regression(representation), capture=self.capture(representation).squeeze(1), failure=self.failure(representation))


def build_model(method, registry, seed):
    audit.require(method in METHODS and seed in SEEDS, 'registered-method-seed')
    torch.manual_seed(seed)
    return SpatialSequence(registry) if method == METHODS[0] else OrderedVisitGNN(registry, SPEC['hidden'])


def state_hash(model):
    return audit.sha({k: v.detach().tolist() for k, v in model.state_dict().items()})


def make_batch(rows, seed):
    generator = torch.Generator().manual_seed(seed+617)
    order = torch.randperm(len(rows), generator=generator).tolist()
    return graph.collate([rows[i] for i in order])


def objective(out, batch, pairs, allowed_ids):
    audit.require(set(batch['candidateId']) == set(allowed_ids) and len(batch['candidateId']) == len(allowed_ids), 'optimizer-candidate-scope')
    task, details = graph.multitask_loss(out, batch)
    terms, counts = objective_source.pair_terms(out, batch, pairs)
    loss = task+.1*terms['balancedSuccessTime']+.1*terms['captureContrast']
    return loss, dict(tasks=details, **counts)


def predictions(model, rows, norm):
    model.eval()
    with torch.no_grad():
        output = model(graph.collate(rows))
    audit.require(all(torch.isfinite(t).all() for t in output.values()), 'finite-predictions')
    result = []
    for i, g in enumerate(rows):
        raw = [float(v)*p['std'][0]+p['mean'][0] for v, p in zip(output['regression'][i], norm['regression'], strict=True)]
        probability = float(torch.sigmoid(output['capture'][i]))
        result.append(dict(candidateId=g['candidateId'], reservedRole=g['reservedRole'], componentId=g['componentId'],
            poolId=g['poolId'], mechanism=g['mechanism'], captureProbability=probability, regressionRaw=raw,
            selectionValue=probability*max(raw[0], 0), formalTrainingEligible=False))
    audit.prediction_map(rows, result)
    return result


def run_ids():
    return [f'fold{fold}-{method}-{seed}' for fold in range(3) for seed in SEEDS for method in METHODS]


def prepare():
    graphs, pairs, registry, groups, inputs = load_source()
    folds = split_folds(graphs, groups)
    # Coverage is reported after the label-blind assignment, never used to retry a split.
    coverage = []
    for fold in folds:
        data = fold_data(graphs, pairs, fold)
        coverage.append(dict(fold=fold['fold'], optimizationGraphs=len(data['train']), heldoutGraphs=len(data['heldout']),
            optimizationCaptured=sum(g['labels']['classificationRaw'][0] for g in data['train']),
            heldoutCaptured=sum(g['labels']['classificationRaw'][0] for g in data['heldout']),
            heldoutUsefulPairs=sum(p['usableObservedTimePair'] for p in data['heldoutPairs']),
            heldoutUsefulPairComponents=len({p['componentId'] for p in data['heldoutPairs'] if p['usableObservedTimePair']})))
    protocol = dict(version=VERSION, specification=SPEC, folds=folds, groupAssignment=groups, coverage=coverage,
        inputHashes=inputs, codeHashes={p: audit.file_sha(ROOT/p) for p in CODE}, runOrder=run_ids(),
        runtime=dict(python=__import__('platform').python_version(), torch=str(torch.__version__), device='cpu'),
        admission=dict(source='user 好的继续 after TRAIN-only grouped comparison proposal', boundedDevelopmentTraining=True,
            maximumNewRuns=12, maximumOptimizerSteps=3600, oldSourceFlagsUnchanged=True,
            originalValidationLabelsAuthorized=False, newValidationLabelsAuthorized=False, testOpeningAuthorized=False),
        formalTrainingEligible=False)
    h = audit.sha(protocol)
    directory = PARENT/h[:16]
    audit.immutable(directory/'protocol.json', protocol)
    if not (directory/'freeze-record.json').exists():
        audit.require(not (directory/'runs').exists(), 'freeze-before-runs')
        audit.immutable(directory/'freeze-record.json', dict(protocolSHA256=h, beforeAnyNewTraining=True,
            frozenAtUtc=datetime.now(timezone.utc).isoformat(), priorTRAINResultsAlreadyKnown=True))
    for fold in folds:
        data = fold_data(graphs, pairs, fold)
        audit.immutable(directory/f'fold{fold["fold"]}-normalization.json', data['normalization'])
    return directory, h, protocol, graphs, pairs, registry


def train_one(directory, h, fold, method, seed, data, registry):
    rid = f'fold{fold["fold"]}-{method}-{seed}'
    rd = directory/'runs'/rid
    if (rd/'run-manifest.json').exists():
        return verify_run(rd, h, fold, method, seed, data, registry), False
    audit.require(not (rd/'claim.json').exists() and not rd.exists(), 'interrupted-run-no-auto-retry')
    audit.immutable(rd/'claim.json', dict(protocolSHA256=h, runId=rid, beforeOptimizer=True,
        startedAtUtc=datetime.now(timezone.utc).isoformat()))
    model = build_model(method, registry, seed)
    initial = state_hash(model)
    batch = make_batch(data['train'], seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=SPEC['learningRate'], weight_decay=0.)
    curve = []
    for step in range(1, 301):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, details = objective(model(batch), batch, data['trainPairs'], fold['optimizationCandidateIds'])
        loss.backward()
        audit.require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), 'finite-all-gradients')
        optimizer.step()
        audit.require(all(torch.isfinite(p).all() for p in model.parameters()), 'finite-weights')
        if step in (1, 10, 50, 100, 200, 300):
            curve.append(dict(step=step, trainingLoss=float(loss.detach()), **details))
    # No held-out forward, label metric or checkpoint selection before this point.
    tr = predictions(model, data['train'], data['normalization'])
    held = predictions(model, data['heldout'], data['normalization'])
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    weight = buffer.getvalue()
    (rd/'final.pt').write_bytes(weight)
    report = dict(runId=rid, fold=fold['fold'], method=method, seed=seed, optimizerSteps=300,
        initialTensorSHA256=initial, finalTensorSHA256=state_hash(model), parameterCount=sum(p.numel() for p in model.parameters()),
        trainBatchIds=batch['candidateId'], normalizationSHA256=audit.sha(data['normalization']),
        train=audit.metrics(data['train'], tr, data['trainPairs']), heldout=audit.metrics(data['heldout'], held, data['heldoutPairs']),
        gradientsFinite=True, heldoutDuringTrainingEvaluations=0, checkpointSelection=False,
        oldOrNewValidationLabelsParsed=0, testOpened=False, formalTrainingEligible=False)
    audit.require(report['initialTensorSHA256'] != report['finalTensorSHA256'], 'weights-must-change')
    for f, value in [('report.json', report), ('learning-curve.json', curve), ('train-predictions.json', tr), ('heldout-predictions.json', held)]:
        audit.immutable(rd/f, value)
    audit.immutable(rd/'run-manifest.json', dict(protocolSHA256=h, files={
        f: audit.file_sha(rd/f) for f in ('claim.json', 'final.pt', 'report.json', 'learning-curve.json', 'train-predictions.json', 'heldout-predictions.json')}))
    return report, True


def verify_run(rd, h, fold, method, seed, data, registry):
    manifest = audit.read(rd/'run-manifest.json')
    audit.require(manifest['protocolSHA256'] == h, 'run-protocol')
    for f, expected in manifest['files'].items():
        audit.require((rd/f).resolve().parent == rd.resolve() and audit.file_sha(rd/f) == expected, 'run-artifact-drift')
    r = audit.read(rd/'report.json')
    audit.require((r['fold'], r['method'], r['seed'], r['optimizerSteps']) == (fold['fold'], method, seed, 300), 'run-identity')
    audit.require(r['normalizationSHA256'] == audit.sha(data['normalization']), 'fold-normalization-drift')
    model = build_model(method, registry, seed)
    audit.require(state_hash(model) == r['initialTensorSHA256'], 'initial-reproduction')
    model.load_state_dict(torch.load(rd/'final.pt', weights_only=True, map_location='cpu'))
    audit.require(state_hash(model) == r['finalTensorSHA256'], 'final-weights-reproduce')
    for role, key in [('train', 'trainPairs'), ('heldout', 'heldoutPairs')]:
        rows = predictions(model, data[role], data['normalization'])
        audit.require(rows == audit.read(rd/f'{role}-predictions.json'), 'saved-predictions-reproduce')
        audit.require(audit.metrics(data[role], rows, data[key]) == r[role], 'saved-metrics-reproduce')
    audit.require(all(p.grad is None for p in model.parameters()), 'verification-no-gradients')
    return r


def aggregate(directory, graphs, pairs, reports):
    results = []
    for method in METHODS:
        for seed in SEEDS:
            selected = [r for r in reports if r['method'] == method and r['seed'] == seed]
            audit.require(len(selected) == 3, 'three-fold-results')
            rows = sum([audit.read(directory/'runs'/r['runId']/'heldout-predictions.json') for r in selected], [])
            metric = audit.metrics(graphs, rows, pairs)
            by_mechanism = {}
            for mechanism in sorted({g['mechanism'] for g in graphs}):
                gs = [g for g in graphs if g['mechanism'] == mechanism]
                ids = {g['candidateId'] for g in gs}
                ps = [p for p in pairs if set(p['candidateIds']) <= ids]
                by_mechanism[mechanism] = audit.metrics(gs, [r for r in rows if r['candidateId'] in ids], ps)
            results.append(dict(method=method, seed=seed, outOfFold=metric, byMechanism=by_mechanism))
    keys = ('balancedAccuracy', 'successfulTimeMAE', 'pairConcordance', 'meanRegretSeconds', 'top1CaptureRate', 'top3AnyCaptureRate')
    means = {m: {k: sum(r['outOfFold'][k] for r in results if r['method'] == m)/2 for k in keys} for m in METHODS}
    base, gnn = (means[m] for m in METHODS)
    direction = gnn['pairConcordance'] > base['pairConcordance'] and gnn['meanRegretSeconds'] < base['meanRegretSeconds'] and gnn['balancedAccuracy'] >= base['balancedAccuracy']
    return dict(version=VERSION, results=results, fixedTwoSeedMeans=means, directionalVsSpatialBaseline=direction,
        statisticalAdvantageEstablished=False, selectedModel=None, independentTest=False,
        completedRuns=len(reports), optimizerSteps=sum(r['optimizerSteps'] for r in reports),
        limitations=['All120 were previously used for research; fresh grouped diagnostic is not independent final evidence.',
            'Two seeds, correlated pairs and3 folds do not establish statistical superiority.',
            'Baseline preserves spatial/ordered features; contrast includes message, edge features and extra parameters/FLOPs.',
            'Unequal fold route counts and per-fold normalizers; each original route held out exactly once.',
            'No old VAL36/new VAL24/test labels, no physical labels or automatic web model replacement.'],
        newPhysicalRuns=0, oldOrNewValidationLabelsParsed=0, testOpened=False, formalTrainingEligible=False)


def execute(mode):
    configure()
    verification_guard = patch.object(torch.optim, 'Adam', side_effect=AssertionError('P54AI verification optimizer forbidden')) if mode == 'verify' else nullcontext()
    with train_source_guard(), verification_guard:
        directory, h, protocol, graphs, pairs, registry = prepare()
        reports = []
        new_runs = 0
        if mode == 'prepare':
            return dict(output=directory.relative_to(ROOT).as_posix(), protocolSHA256=h, coverage=protocol['coverage'],
                plannedRuns=12, plannedOptimizerSteps=3600, newRuns=0, optimizerStepsThisInvocation=0)
        completed_manifest = audit.read(directory/'result-manifest.json') if (directory/'result-manifest.json').exists() else None
        if mode == 'verify':
            audit.require(completed_manifest is not None and completed_manifest['protocolSHA256'] == h, 'completed-experiment-required')
        for fold in protocol['folds']:
            data = fold_data(graphs, pairs, fold)
            for seed in SEEDS:
                for method in METHODS:
                    rd = directory/'runs'/f'fold{fold["fold"]}-{method}-{seed}'
                    if completed_manifest is not None:
                        audit.require(audit.file_sha(rd/'run-manifest.json') == completed_manifest['runs'][rd.name], 'frozen-run-manifest')
                    if mode == 'verify':
                        report, added = verify_run(rd, h, fold, method, seed, data, registry), False
                    else:
                        report, added = train_one(directory, h, fold, method, seed, data, registry)
                    reports.append(report)
                    new_runs += int(added)
                    print(f'{report["runId"]}: '+('完成300步' if added else '只读核验通过'), file=__import__('sys').stderr, flush=True)
        result = aggregate(directory, graphs, pairs, reports)
        for f, expected in protocol['inputHashes'].items():
            audit.require(audit.file_sha(ROOT/f) == expected, 'input-preservation')
        if mode == 'verify':
            m = audit.read(directory/'result-manifest.json')
            for f, expected in m['files'].items():
                audit.require(audit.file_sha(directory/f) == expected, 'result-manifest')
            audit.require(audit.read(directory/'comparison-report.json') == result, 'aggregate-reproduces')
        else:
            audit.immutable(directory/'comparison-report.json', result)
            files = ['protocol.json', 'freeze-record.json', 'comparison-report.json']+[f'fold{i}-normalization.json' for i in range(3)]
            audit.immutable(directory/'result-manifest.json', dict(protocolSHA256=h,
                files={f: audit.file_sha(directory/f) for f in files},
                runs={r['runId']: audit.file_sha(directory/'runs'/r['runId']/'run-manifest.json') for r in reports}))
        return dict(output=directory.relative_to(ROOT).as_posix(), protocolSHA256=h, completedRuns=12,
            newRuns=new_runs, optimizerStepsThisInvocation=new_runs*300,
            fixedTwoSeedMeans=result['fixedTwoSeedMeans'], directionalVsSpatialBaseline=result['directionalVsSpatialBaseline'],
            oldOrNewValidationLabelsParsed=0, newPhysicalRuns=0, testOpened=False, formalTrainingEligible=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    print(__import__('json').dumps(execute('prepare' if args.prepare_only else 'verify' if args.verify_only else 'train'), ensure_ascii=False, indent=2))
