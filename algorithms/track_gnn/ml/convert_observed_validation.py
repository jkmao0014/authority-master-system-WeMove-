"""P54-U deterministic labelled validation graph conversion; no training/physics run."""
import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
import torch
import unified_physical_graph as base
import observed_validation_graph as graph
from observed_validation_dataset import ObservedValidationDataset, make_loader
from convert_physical120 import load_source as load_previous, check_split, immutable

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261023
SOURCES = ['ml/convert_observed_validation.py', 'ml/observed_validation_graph.py', 'ml/observed_validation_dataset.py',
           'ml/convert_physical120.py', 'ml/physical120_graph.py', 'ml/physical120_static_graph.py',
           'ml/unified_physical_graph.py', 'ml/horizon120_protocol_graph.py', 'ml/horizon120_observed_graph.py']


def load_source(source):
    directory = (ROOT / source).resolve()
    if directory.parent != (ROOT / 'output/observed-validation-graph-source/p54u-v1').resolve():
        raise ValueError('P54U source directory scope')
    manifest, context = [base.read(directory / f) for f in ('output-manifest.json', 'context.json')]
    if (manifest['contextHash'] != base.file_sha(directory / 'context.json') or directory.name != manifest['contextHash'][:16]
            or context['version'] != graph.SOURCE_VERSION):
        raise ValueError('P54U source context/version')
    for f, h in manifest['files'].items():
        path = (directory / f).resolve()
        if path.parent != directory or base.file_sha(path) != h:
            raise ValueError('P54U source file integrity/scope')
    if context['dataHashes'] != {f: h for f, h in manifest['files'].items() if f != 'context.json'}:
        raise ValueError('P54U source file coverage')
    for f, h in {**context['sourceHashes'], **context['upstreamHashes']}.items():
        path = (ROOT / f).resolve()
        if not path.is_relative_to(ROOT) or base.file_sha(path) != h:
            raise ValueError('P54U source/upstream hash')
    _, _, _, previous, registry = load_previous(context['sourceDirectory'])
    lines = (directory / 'graph-inputs.jsonl').read_bytes().splitlines(keepends=True)
    index = base.read(directory / 'input-index.json')
    if len(lines) != 156 or len(index) != 156:
        raise ValueError('P54U exact156 input rows')
    values = []
    for line, entry, old in zip(lines, index, previous, strict=True):
        v = json.loads(line); row, obs = v['geometry'], v['observation']
        if (hashlib.sha256(line).hexdigest() != entry['inputLineSHA256'] or row['candidateId'] != entry['candidateId']
                or row['reservedRole'] != entry['reservedRole'] or v['componentId'] != entry['componentId']
                or row != old['geometry'] or v['componentId'] != old['componentId']):
            raise ValueError('P54U input identity/order/geometry/component changed')
        if row['reservedRole'] == 'train-new':
            if obs != old['observation']:
                raise ValueError('P54U original TRAIN observation changed')
        elif row['reservedRole'] == 'validation-new':
            path = (ROOT / obs['sourceEnvelope']).resolve()
            if path.parent != (ROOT / context['physicalDirectory'] / 'ledger/results').resolve() or path.name != row['candidateId'] + '.json':
                raise ValueError('P54U validation envelope scope')
            if base.file_sha(path) != obs['sourceEnvelopeSHA256']:
                raise ValueError('P54U raw validation envelope hash')
            envelope = base.read(path); r = envelope['record']
            if (envelope['recordSHA256'] != obs['sourceRecordSHA256'] or r['candidateId'] != row['candidateId']
                    or r['reservedRole'] != 'validation-new' or r['physicalContextHash'] != context['physicalContextHash']
                    or r['physicalContextHash'] != obs['sourcePhysicalContextHash'] or r['candidateSHA256'] != obs['sourceCandidateSHA256']
                    or r['evaluation'] != obs['evaluation'] or r['termination'] != obs['termination'] or r['trialIndex'] != 0
                    or r['runStatus'] != 'completed' or r['executionError'] is not None or r['physics'] != graph.prior.static.EXPECTED_PHYSICS
                    or r['diagnosticOnly'] is not True or r['trainingEligible'] is not False or r['formalTrainingEligible'] is not False):
                raise ValueError('P54U raw validation observation/context')
        else:
            raise ValueError('P54U test label access forbidden')
        values.append(v)
    check_split(values)
    frozen = ROOT / context['previousGraphDirectory']
    for f in ('vocabulary.json', 'train-normalization.json'):
        if (directory / f).read_bytes() != (frozen / f).read_bytes():
            raise ValueError('P54U vocabulary/normalizer must remain byte-identical to Q')
    return directory, manifest, context, values, registry


def validate_pairs(pairs, graphs, role):
    if role not in graph.ROLES:
        raise ValueError('P54U pair role')
    by_id = {g['candidateId']: g for g in graphs}; seen = set()
    for p in pairs:
        if p['pairId'] in seen or len(set(p['candidateIds'])) != 2 or p.get('reservedRole', 'train-new') != role:
            raise ValueError('P54U duplicate/pair role')
        seen.add(p['pairId']); a, b = [by_id[cid] for cid in p['candidateIds']]
        if (a['reservedRole'] != role or b['reservedRole'] != role or a['componentId'] != b['componentId']
                or a['componentId'] != p['componentId'] or a['globalRaw'] != b['globalRaw']):
            raise ValueError('P54U pair component/global/role mismatch')
        both = a['labels']['classificationRaw'][0] == b['labels']['classificationRaw'][0] == 1
        gap = a['labels']['regressionRaw'][0] - b['labels']['regressionRaw'][0] if both else None
        useful = both and abs(gap) >= .5
        if (p['timeComparisonMask'] != both or p['rankingLabelMask'] != useful or p['rankingTarget'] != ((1 if gap > 0 else -1) if useful else None)
                or (gap is None) != (p['firstMinusSecondSuccessfulTime'] is None)
                or (both and abs(gap - p['firstMinusSecondSuccessfulTime']) > 1e-9)):
            raise ValueError('P54U pair masks/gap/target')
    return True


def smoke(graphs, registry, pairs):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(SEED)
    useful = [p for p in pairs if p['rankingLabelMask']]
    chosen = list(dict.fromkeys(cid for p in useful[:4] for cid in p['candidateIds']))
    chosen += [g['candidateId'] for g in graphs if g['reservedRole'] == 'train-new' and g['candidateId'] not in chosen][:max(0, 8-len(chosen))]
    by_id = {g['candidateId']: g for g in graphs}; batch = graph.collate([by_id[cid] for cid in chosen])
    model = graph.ObservedValidationInterfaceGNN(registry, 136)
    def weights_hash(): return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    before = weights_hash(); output = model(batch); task_loss, terms = graph.multitask_loss(output, batch)
    pair_loss, count = graph.paired_time_loss(output, batch, pairs); loss = task_loss + .1 * pair_loss
    loss.backward(); gradients = [p.grad for p in model.parameters()]
    if count < 1 or not torch.isfinite(loss) or any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise ValueError('P54U nonfinite loss/gradients or missing train pairs')
    val = [g for g in graphs if g['reservedRole'] == 'validation-new']; predictions = []
    for start in range(0, len(val), 8):
        b = graph.collate(val[start:start+8]); o = graph.evaluation_forward(model, b)
        n = len(b['candidateId'])
        if tuple(o['capture'].shape) != (n,) or tuple(o['regression'].shape) != (n, 4) or tuple(o['failure'].shape) != (n, len(registry['failure'])):
            raise ValueError('P54U evaluation output shape')
        predictions.append({k: t.tolist() for k, t in o.items()})
    if before != weights_hash(): raise ValueError('P54U smoke changed model weights')
    return dict(seed=SEED, trainingBatchCandidateIds=chosen, trainBatchSize=len(chosen), taskLoss=float(task_loss.detach()),
                rankingLoss=float(pair_loss.detach()), loss=float(loss.detach()), terms=terms, usedTrainPairs=count,
                outputShapes={k: list(v.shape) for k, v in output.items()}, trainPredictionSHA256=base.sha({k: v.detach().tolist() for k, v in output.items()}),
                validationPredictionSHA256=base.sha(predictions), validationForwardGraphs=len(val), validationNoGrad=True,
                gradientSHA256=hashlib.sha256(b''.join(g.numpy().tobytes() for g in gradients)).hexdigest(),
                allGradientsPresentAndFinite=True, backwardPasses=1, optimizerSteps=0, weightsUnchanged=True,
                trainedModels=0, weightsSaved=False, performanceEvaluation=False, testOpened=False, formalTrainingEligible=False)


def convert(source, verify_only=False):
    directory, source_manifest, source_context, values, registry = load_source(source)
    params = base.read(directory / 'train-normalization.json')
    raw = [graph.graph_from_input(v, registry) for v in values]
    graph.prove_train_normalization([g for g in raw if g['reservedRole'] == 'train-new'], params)
    graphs = [graph.normalize(g, params) for g in raw]
    old_dir = ROOT / source_context['previousGraphDirectory']; old_graphs = []
    for role in graph.ROLES:
        old_graphs.extend(json.loads(line) for line in (old_dir / (role + '.jsonl')).read_text(encoding='utf8').splitlines())
    feature_keys = ('nodeRaw', 'edgeRaw', 'globalRaw', 'x', 'edgeAttr', 'globalAttr', 'edgeIndex', 'nodeModel', 'nodeMode', 'edgeType', 'visitEntityIndex')
    boundary = len(values[0]['geometry']['static']['basinEvidence']['boundary'])
    for g, old in zip(graphs, old_graphs, strict=True):
        graph.validate_graph(g, registry, boundary)
        if g['candidateId'] != old['candidateId'] or any(g[k] != old[k] for k in feature_keys):
            raise ValueError('P54U feature tensors differ from Q')
        if g['reservedRole'] == 'train-new' and g['labels'] != old['labels']:
            raise ValueError('P54U TRAIN labels changed')
    pairs = {role: base.read(directory / ('train-pairs.json' if role == 'train-new' else 'validation-pairs.json')) for role in graph.ROLES}
    for role in graph.ROLES: validate_pairs(pairs[role], graphs, role)
    smoke_report = smoke(graphs, registry, pairs['train-new'])
    def coverage(role):
        gs = [g for g in graphs if g['reservedRole'] == role]
        return dict(count=len(gs), capture=dict(Counter(str(g['labels']['classificationRaw'][0]) for g in gs)),
                    failure=dict(Counter(g['observationProvenance']['termination'] for g in gs)),
                    regressionObservedCounts=[sum(g['labels']['regressionMask'][i] for g in gs) for i in range(4)],
                    regressionExactTargetCounts=[sum(g['labels']['regressionLossMask'][i] for g in gs) for i in range(4)],
                    censored=sum(g['labels']['observedTimeCensored'] for g in gs), pairs=len(pairs[role]),
                    usefulPairs=sum(p['rankingLabelMask'] for p in pairs[role]),
                    usefulPairComponents=len({p['componentId'] for p in pairs[role] if p['rankingLabelMask']}))
    quality = dict(version=graph.VERSION, totalGraphs=156, splits={r: coverage(r) for r in graph.ROLES}, nodeDimension=29,
                   edgeDimension=17, globalDimension=136, unknownCategories={g['candidateId']: g['unknownCategories'] for g in graphs if g['unknownCategories']},
                   nanOrInfinity=False, noGeometryOrFeatureChanges=True, trainLabelsUnchanged=True, allFailuresRetained=True,
                   trainOnlyNormalizerEqualityProven=True, vocabularyAndNormalizerByteIdentical=True, splitOrderUnchanged=True,
                   fullClosureNoLeakage=True, validationTrainingLossRejected=True, validationPairsInTrainingRejected=True,
                   validationNoGradSmoke=True, dataloaderVerified=True, readyForBoundedDevelopmentTraining=True,
                   statisticalAdvantageEstablished=False, limitations=['8 validation successes;6 useful validation pairs in only2 components',
                       'randomly initialized smoke predictions are not trained model metrics', 'development data only; sealed test remains unopened'],
                   physicalRuns=0, optimizerSteps=0, trainedModels=0, testExported=0, testOpened=False, trainingAuthorized=False, formalTrainingEligible=False)
    schema = base.read(old_dir / 'feature-schema.json')
    schema.update(version=graph.VERSION, normalizerVersion=graph.prior.VERSION,
                  labelPolicy='completed TRAIN and VAL labels retained; success-only regressions masked on failure; censored exact-MSE off; VAL evaluation-only, never backward',
                  lossMaskMeaning='target validity only; optimization additionally requires train-new role and explicit future training authorization')
    split_ids = {r: [g['candidateId'] for g in graphs if g['reservedRole'] == r] for r in graph.ROLES}
    files = {'feature-schema.json': base.encode(schema), 'quality-report.json': base.encode(quality), 'smoke-report.json': base.encode(smoke_report)}
    for f in ('vocabulary.json', 'train-normalization.json', 'component-audit.json', 'train-pairs.json', 'validation-pairs.json'):
        files[f] = (directory / f).read_bytes()
    for role in graph.ROLES: files[role + '.jsonl'] = b''.join(base.encode(g) for g in graphs if g['reservedRole'] == role)
    context = dict(version=graph.VERSION, sourceDirectory=directory.relative_to(ROOT).as_posix(), sourceContextHash=source_manifest['contextHash'],
                   upstreamHashes={directory.relative_to(ROOT).as_posix() + '/output-manifest.json': base.file_sha(directory / 'output-manifest.json'),
                       **source_context['upstreamHashes']}, codeHashes={f: base.file_sha(ROOT / f) for f in SOURCES},
                   dataHashes={f: hashlib.sha256(c).hexdigest() for f, c in files.items()}, splitCandidateIds=split_ids,
                   splitCounts={r: len(v) for r, v in split_ids.items()}, seed=SEED,
                   runtime=dict(python=platform.python_version(), torch=torch.__version__, device='cpu'),
                   normalizationSourceDirectory=source_context['previousGraphDirectory'], normalizationVersion=graph.prior.VERSION,
                   testPolicy=source_context['testPolicy'], validationPolicy='fixed36 evaluation-only; no fitting/backward',
                   trainingAuthorized=False, formalTrainingEligible=False)
    files['context.json'] = base.encode(context); h = hashlib.sha256(files['context.json']).hexdigest()
    output = ROOT / 'ml/data/observed-validation-graph/p54u-v1' / h[:16]
    if not verify_only: output.mkdir(parents=True, exist_ok=True)
    for f, content in files.items(): immutable(output / f, content, verify_only)
    immutable(output / 'data-manifest.json', base.encode(dict(contextHash=h, files={f: hashlib.sha256(c).hexdigest() for f, c in files.items()})), verify_only)
    train, val = [ObservedValidationDataset(output, r) for r in graph.ROLES]
    a, b = [next(iter(make_loader(train))) for _ in range(2)]
    if a['candidateId'] != b['candidateId'] or [cid for batch in make_loader(val) for cid in batch['candidateId']] != split_ids['validation-new']:
        raise ValueError('P54U deterministic loader/order')
    return dict(output=output.relative_to(ROOT).as_posix(), contextHash=h, **quality, smoke=smoke_report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--source', required=True); parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(); print(json.dumps(convert(args.source, args.verify_only), ensure_ascii=False, indent=2, allow_nan=False))
