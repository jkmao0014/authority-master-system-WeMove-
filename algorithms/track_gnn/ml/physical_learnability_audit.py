"""P54-AH: standard-library-only audit of frozen inputs and saved predictions.

No torch import, checkpoint loading, inference, optimization or physical execution.
Exact fingerprints describe stored float32 inputs, not graph isomorphism or
physical sufficiency. Existing VAL36 is development data, never a fresh test.
"""
import argparse
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = 'physical120-frozen-learnability-audit-p54ah-v1'
GRAPH = Path('ml/data/observed-validation-graph/p54u-v1/9c65047325a2f4d3')
AE = Path('ml/experiments/observed-validation-development/p54ae-v1/3cc7d5258d238fc2')
AA = Path('ml/experiments/observed-validation-development/p54aa-v1/ff18a429307a1a2b')
V = Path('ml/experiments/observed-validation-development/p54v-v1/511877615fe3c95b')
PARENT = ROOT / 'ml/diagnostics/physical120-learnability-audit/p54ah-v1'
CODE = ('ml/physical_learnability_audit.py', 'ml/test_physical_learnability_audit.py',
        'scripts/run-physical-learnability-audit.mjs')
ROLES = ('train-new', 'validation-new')
SEEDS = (20261024, 20261025)
INPUT_KEYS = ('x', 'nodeModel', 'nodeMode', 'edgeIndex', 'edgeAttr', 'edgeType', 'globalAttr')


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf8')


def sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def lines(path):
    return [json.loads(row) for row in Path(path).read_text(encoding='utf8').splitlines() if row]


def require(value, name):
    if not value:
        raise ValueError('P54AH-' + name)


def finite(value):
    if isinstance(value, float):
        require(math.isfinite(value), 'nonfinite')
    elif isinstance(value, dict):
        for v in value.values():
            finite(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            finite(v)


def float32(value):
    if isinstance(value, list):
        return [float32(v) for v in value]
    number = struct.unpack('<f', struct.pack('<f', value))[0]
    require(math.isfinite(number), 'nonfinite-float32')
    return 0.0 if number == 0 else number


def input_view(g, global_only=False):
    if global_only:
        return float32(g['globalAttr'])
    result = {k: float32(g[k]) if k in ('x', 'edgeAttr', 'globalAttr') else g[k] for k in INPUT_KEYS}
    result['xRawKind'] = float32([row[:2] for row in g['nodeRaw']])
    # Graph offsets are fixed by these shapes for a single graph. The ordered
    # encoder sorts visits by x[:,21]; visitEntityIndex is not read by forward.
    return result


def collision_audit(graphs, global_only=False):
    groups = defaultdict(list)
    for g in graphs:
        groups[sha(input_view(g, global_only))].append(g)
    duplicate, conflicts = [], []
    for key, rows in sorted(groups.items()):
        if len(rows) < 2:
            continue
        success = [g['labels']['regressionRaw'][0] for g in rows if g['labels']['regressionLossMask'][0]]
        captures = {g['labels']['classificationRaw'][0] for g in rows}
        item = dict(fingerprint=key, candidateIds=sorted(g['candidateId'] for g in rows),
                    captureConflict=len(captures) > 1,
                    successfulTimeSpreadSeconds=max(success)-min(success) if success else None)
        duplicate.append(item)
        if item['captureConflict'] or (item['successfulTimeSpreadSeconds'] or 0) > 1e-6:
            conflicts.append(item)
    return dict(graphs=len(graphs), uniqueInputs=len(groups), duplicateGroups=duplicate,
                contradictoryGroups=conflicts, contradictoryGroupCount=len(conflicts),
                scope='exact stored float32 order; not permutation-canonical or a sufficiency proof')


def prediction_map(graphs, predictions):
    ids = [g['candidateId'] for g in graphs]
    pids = [p['candidateId'] for p in predictions]
    require(len(pids) == len(set(pids)) and set(pids) == set(ids), 'prediction-IDs')
    finite(predictions)
    by = {p['candidateId']: p for p in predictions}
    for g in graphs:
        p = by[g['candidateId']]
        require(0 <= p['captureProbability'] <= 1, 'probability-range')
        require(len(p['regressionRaw']) == 4, 'regression-dimension')
        for key in ('reservedRole', 'poolId', 'componentId'):
            require(p[key] == g[key], 'prediction-context-' + key)
        require(abs(p['selectionValue'] - p['captureProbability'] * max(p['regressionRaw'][0], 0)) < 1e-6,
                'selection-value')
    return by


def metrics(graphs, predictions, pairs):
    by = prediction_map(graphs, predictions)
    truth = {g['candidateId']: g for g in graphs}
    positives = [g for g in graphs if g['labels']['classificationRaw'][0] == 1]
    negatives = [g for g in graphs if g['labels']['classificationRaw'][0] == 0]
    correct = lambda g: (by[g['candidateId']]['captureProbability'] >= .5) == bool(g['labels']['classificationRaw'][0])
    recalls = [sum(correct(g) for g in rows)/len(rows) for rows in (positives, negatives) if rows]
    success_errors = [abs(by[g['candidateId']]['regressionRaw'][0] - g['labels']['regressionRaw'][0])
                      for g in graphs if g['labels']['regressionLossMask'][0]]
    pair_rows = []
    for pair in pairs:
        if not pair['usableObservedTimePair']:
            continue
        a, b = pair['candidateIds']
        require(a in truth and b in truth and truth[a]['globalRaw'] == truth[b]['globalRaw'], 'pair-context')
        require(all(truth[c]['labels']['regressionLossMask'][0] for c in (a, b)), 'pair-success-mask')
        gap = truth[a]['labels']['regressionRaw'][0] - truth[b]['labels']['regressionRaw'][0]
        require(abs(gap) >= .5 and abs(gap-pair['firstMinusSecondSuccessfulTime']) < 1e-8, 'pair-label')
        predicted = by[a]['regressionRaw'][0] - by[b]['regressionRaw'][0]
        pair_rows.append(dict(pairId=pair['pairId'], candidateIds=[a, b], componentId=pair['componentId'],
            mechanism=pair['mechanism'], trueGapSeconds=gap, predictedGapSeconds=predicted,
            gapMagnitudeRatio=abs(predicted/gap), correctCredit=.5 if predicted == 0 else float(gap*predicted > 0),
            tie=predicted == 0))
    pools = defaultdict(list)
    for g in graphs:
        pools[g['poolId']].append(g)
    selected = []
    for pool, rows in sorted(pools.items()):
        ranked = sorted(rows, key=lambda g: (-by[g['candidateId']]['selectionValue'], g['candidateId']))
        actual = lambda g: g['labels']['regressionRaw'][0] if g['labels']['regressionLossMask'][0] else 0
        chosen = ranked[0]
        best = max(actual(g) for g in rows)
        selected.append(dict(poolId=pool, candidateId=chosen['candidateId'], candidates=len(rows),
            top1Captured=bool(chosen['labels']['classificationRaw'][0]),
            top3AnyCaptured=any(g['labels']['classificationRaw'][0] for g in ranked[:3]),
            poolHasSuccess=any(g['labels']['classificationRaw'][0] for g in rows),
            regretSeconds=best-actual(chosen)))
    mean = lambda xs: sum(xs)/len(xs) if xs else None
    return dict(graphs=len(graphs), positives=len(positives), negatives=len(negatives), threshold=.5,
        accuracy=mean([correct(g) for g in graphs]), balancedAccuracy=mean(recalls) if len(recalls) == 2 else None,
        successfulTimeMAE=mean(success_errors), successTargets=len(success_errors),
        pairConcordance=mean([p['correctCredit'] for p in pair_rows]), usefulPairs=len(pair_rows),
        pairComponents=len({p['componentId'] for p in pair_rows}), ties=sum(p['tie'] for p in pair_rows),
        meanGapMagnitudeRatio=mean([p['gapMagnitudeRatio'] for p in pair_rows]), pairDetails=pair_rows,
        poolCount=len(selected), poolsWithSuccess=sum(p['poolHasSuccess'] for p in selected),
        top1CaptureRate=mean([p['top1Captured'] for p in selected]),
        top3AnyCaptureRate=mean([p['top3AnyCaptured'] for p in selected]),
        meanRegretSeconds=mean([p['regretSeconds'] for p in selected]), poolDetails=selected)


def coverage(graphs, pairs):
    groups = defaultdict(list)
    for g in graphs:
        groups[g['mechanism']].append(g)
    return dict(graphs=len(graphs), captured=sum(g['labels']['classificationRaw'][0] for g in graphs),
        components=len({g['componentId'] for g in graphs}), staticPairs=len(pairs),
        usefulPairs=sum(p['usableObservedTimePair'] for p in pairs),
        usefulPairComponents=len({p['componentId'] for p in pairs if p['usableObservedTimePair']}),
        byMechanism={k: dict(graphs=len(v), captured=sum(g['labels']['classificationRaw'][0] for g in v),
            components=len({g['componentId'] for g in v})) for k, v in sorted(groups.items())})


def support_audit(train, validation, names):
    ranges = [(min(g['globalAttr'][i] for g in train), max(g['globalAttr'][i] for g in train)) for i in range(136)]
    rows = []
    counts = Counter()
    for g in validation:
        outside = [names[i] for i, (lo, hi) in enumerate(ranges) if not lo-1e-7 <= g['globalAttr'][i] <= hi+1e-7]
        counts.update(outside)
        rows.append(dict(candidateId=g['candidateId'], outsideGlobalFeatures=outside))
    return dict(referenceRole='train-new', refit=False, validationGraphs=len(validation),
        graphsOutsideAnyTrainGlobalRange=sum(bool(r['outsideGlobalFeatures']) for r in rows),
        outsideCounts=dict(sorted(counts.items())), details=rows,
        limitation='coordinatewise range is descriptive, not a density estimate or proof of distribution shift cause')


def checked_manifest(directory, name, tracked):
    path = ROOT / directory / name
    manifest = read(path)
    tracked[path.relative_to(ROOT).as_posix()] = file_sha(path)
    for file, expected in manifest['files'].items():
        target = (path.parent/file).resolve()
        require(target.parent == path.parent.resolve(), 'manifest-path-scope')
        require(file_sha(target) == expected, 'manifest-file-' + file)
        tracked[target.relative_to(ROOT).as_posix()] = expected
    return manifest


def load_evidence():
    tracked = {}
    gm = checked_manifest(GRAPH, 'data-manifest.json', tracked)
    require(gm['contextHash'] == '9c65047325a2f4d336d35e0eebbe7b18fcd37413595b7e498468e1afa1ad1804', 'graph-version')
    graphs = {role: lines(ROOT/GRAPH/(role+'.jsonl')) for role in ROLES}
    pairs = {role: read(ROOT/GRAPH/(role.split('-')[0]+'-pairs.json')) for role in ROLES}
    require([len(graphs[r]) for r in ROLES] == [120, 36], 'fixed-156-graphs')
    all_graphs = sum(graphs.values(), [])
    require(len({g['candidateId'] for g in all_graphs}) == 156, 'unique-IDs')
    for role, rows in graphs.items():
        require(all(g['reservedRole'] == role and not g['formalTrainingEligible'] for g in rows), 'graph-role')
    for key in ('candidateId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId', 'componentId'):
        require({g[key] for g in graphs[ROLES[0]]}.isdisjoint(g[key] for g in graphs[ROLES[1]]), 'split-leak-' + key)
    norm = read(ROOT/GRAPH/'train-normalization.json')
    require(norm['candidateIds'] == [g['candidateId'] for g in graphs['train-new']] and not norm['validationOrTestUsed'], 'train-only-normalizer')
    runs = []
    for method in ('original74', 'expanded108'):
        for seed in SEEDS:
            rd = AE/'runs'/f'{method}-{seed}'
            manifest = checked_manifest(rd, 'run-manifest.json', tracked)
            require(manifest['method'] == method and manifest['seed'] == seed, 'AE-method-seed')
            report = read(ROOT/rd/'report.json')
            require(report['optimizerSteps'] == 300 and report['selectedStep'] == 110 and not report['testOpened'], 'AE-frozen-steps')
            for state in ('selected', 'final'):
                predictions = {r: lines(ROOT/rd/f'{state}-{r.split("-")[0]}-predictions.jsonl') for r in ROLES}
                runs.append(dict(method=method, seed=seed, state=state, report=report, predictions=predictions))
    for seed in SEEDS:
        rd = V/'runs'/f'global-mlp-{seed}'
        checked_manifest(rd, 'run-manifest.json', tracked)
        predictions = {r: lines(ROOT/rd/(r.split('-')[0]+'-predictions.jsonl')) for r in ROLES}
        runs.append(dict(method='historical-global-mlp', seed=seed, state='selected', report=None, predictions=predictions))
    checked_manifest(AA, 'result-manifest.json', tracked)
    aa = read(ROOT/AA/'diagnostic-report.json')
    require(aa['trainingGraphs'] == 16 and aa['captureOnlyBothSeedsPassed'] and not aa['testOpened'], 'AA-memorization-evidence')
    finite([all_graphs, pairs, aa])
    return graphs, pairs, runs, aa, tracked


def compute(graphs, pairs, runs, aa):
    train, val = (graphs[r] for r in ROLES)
    collisions = dict(fullFloat32=collision_audit(train+val), globalOnlyFloat32=collision_audit(train+val, True))
    results = []
    for run in runs:
        evaluated = {r: metrics(graphs[r], run['predictions'][r], pairs[r]) for r in ROLES}
        if run['report'] is not None:
            for role in ROLES:
                key = role.split('-')[0]
                expected = run['report'][key if run['state'] == 'selected' else 'final'+key.title()]
                actual = evaluated[role]
                require(abs(expected['capture']['BalancedAccuracy']-actual['balancedAccuracy']) < 1e-10, 'metric-BA')
                require(abs(expected['successfulEffectiveMotionTime']['MAE']-actual['successfulTimeMAE']) < 1e-10, 'metric-MAE')
                require(abs(expected['routeSelection']['spatialHardPairs']['concordance']-actual['pairConcordance']) < 1e-10, 'metric-pairs')
                require(abs(expected['routeSelection']['meanRegretSeconds']-actual['meanRegretSeconds']) < 1e-10, 'metric-regret')
        results.append(dict(method=run['method'], seed=run['seed'], state=run['state'], metrics=evaluated,
            comparability='AE methods share updates/init/batches; historical MLP has different architecture/budget, descriptive only'))
    schema = read(ROOT/GRAPH/'feature-schema.json')
    decision = dict(
        exactInputConflictsFound=bool(collisions['fullFloat32']['contradictoryGroupCount']),
        trainMemorizationAlreadyDemonstrated=aa['captureOnlyBothSeedsPassed'],
        generalizationAndRankingNotEstablished=True,
        taskProvenImpossible=False, highAccuracyGuaranteed=False,
        singleCauseEstablished=False, newTrainingAuthorized=False, physicsExecutionAuthorized=False,
        nextExperiment='Prepare a bounded TRAIN120-only grouped generalization comparison: whole conservative components held out; fresh initialization; graph model vs a spatial-feature simple baseline; train-fold-only normalization; fixed seeds/budgets, no selection on old VAL36 or new reserved VAL24. Freeze protocol before any fitting.',
        rationale='Capture TRAIN16 already memorized; existing final300 states also fit24-26/27 time pairs. Do not repeat basic memorization or merely add steps. Distinguish representation advantage from cross-component coverage failure.',
        fallback='If graph and spatial baselines both fail held-out TRAIN components, inspect shared information/coverage; if only GNN fails, inspect architecture/objective. Inner TRAIN diagnostics are not a new independent final test.')
    result = dict(version=VERSION, coverage={r: coverage(graphs[r], pairs[r]) for r in ROLES},
        collisions=collisions, support=support_audit(train, val, schema['globalRaw']),
        reusedSmallsetEvidence=aa, frozenPredictionComparisons=results, decision=decision,
        limitations=['Exact stored-input fingerprint is not permutation-canonical, not model indistinguishability or physical sufficiency proof.',
            'Existing VAL36 reused development only; six useful pairs in two components, not independent final testing.',
            'Selected110 vs final300 is retrospective diagnosis, not permission to change checkpoint selection.',
            'Historical MLP is not equal-compute or a newly trained fair baseline; full graph and global-only collisions have different meanings.',
            'No new inference: recomputed metrics come from saved predictions, integrity-bound to old manifests.',
            'No new physical labels, no test access, no chosen best seed or automatic model promotion.'],
        newPhysicalRuns=0, modelForwards=0, optimizerSteps=0, testOpened=False, webReplacementAuthorized=False,
        formalTrainingEligible=False)
    finite(result)
    return result


def immutable(path, data):
    body = encoded(data)
    if path.exists():
        require(path.read_bytes() == body, 'immutable-output-' + path.name)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(body)


def execute(verify_only=False):
    graphs, pairs, runs, aa, inputs = load_evidence()
    protocol = dict(version=VERSION, inputHashes=inputs, codeHashes={p: file_sha(ROOT/p) for p in CODE},
        graphRoles=list(ROLES), fixedSeeds=list(SEEDS), fixedAEStates=['selected110', 'final300'],
        analysis='all156 exact float32 collisions; TRAIN-range coverage; recompute every saved AE state and historical MLP; reuse AA16, no fitting',
        authority=dict(newTraining=False, newInference=False, physicalExecution=False, testOpening=False),
        posthocDevelopmentDiagnostic=True, formalTrainingEligible=False)
    h = sha(protocol)
    directory = PARENT/h[:16]
    if verify_only:
        require((directory/'output-manifest.json').exists(), 'no-completed-audit')
        manifest = read(directory/'output-manifest.json')
        for f, expected in manifest['files'].items():
            require(file_sha(directory/f) == expected, 'output-drift-' + f)
        require(read(directory/'protocol.json') == protocol, 'protocol-drift')
    else:
        immutable(directory/'protocol.json', protocol)
        if not (directory/'freeze-record.json').exists():
            immutable(directory/'freeze-record.json', dict(protocolSHA256=h, beforeAudit=True,
                frozenAtUtc=datetime.now(timezone.utc).isoformat(), posthocNotPreregisteredExperiment=True))
    result = compute(graphs, pairs, runs, aa)
    require(all(file_sha(ROOT/f) == expected for f, expected in inputs.items()), 'source-preservation')
    if verify_only:
        require(read(directory/'audit-report.json') == result, 'result-reproduction')
    else:
        immutable(directory/'audit-report.json', result)
        immutable(directory/'output-manifest.json', dict(protocolSHA256=h, files={
            f: file_sha(directory/f) for f in ('protocol.json', 'freeze-record.json', 'audit-report.json')}))
    return dict(output=directory.relative_to(ROOT).as_posix(), protocolSHA256=h, graphs=156,
        savedModelStates=len(runs), fullInputContradictoryGroups=result['collisions']['fullFloat32']['contradictoryGroupCount'],
        byteReproduced=verify_only, inputFilesUnchanged=len(inputs),
        newPhysicalRuns=0, modelForwards=0, optimizerSteps=0, testOpened=False, formalTrainingEligible=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(execute(args.verify_only), ensure_ascii=False, indent=2))
