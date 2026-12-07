"""P54-Q deterministic graph conversion + one untrained CPU backward smoke."""
import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
import torch
import unified_physical_graph as base
import horizon120_observed_graph as observed
import physical120_graph as graph
from physical120_dataset import Physical120Dataset, make_loader

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261023
SOURCES = ['ml/convert_physical120.py', 'ml/physical120_graph.py', 'ml/physical120_static_graph.py', 'ml/physical120_dataset.py',
           'ml/unified_physical_graph.py', 'ml/horizon120_protocol_graph.py', 'ml/horizon120_observed_graph.py']


def immutable(path, content, verify_only):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError('P54Q immutable mismatch: ' + path.name)
    elif verify_only:
        raise ValueError('P54Q missing output: ' + path.name)
    else:
        with path.open('xb') as stream: stream.write(content)


def check_split(values):
    ids, owners = set(), {}
    if Counter(v['geometry']['reservedRole'] for v in values) != {'train-new': 120, 'validation-new': 36}:
        raise ValueError('P54Q frozen120/36 counts')
    for v in values:
        row, obs = v['geometry'], v['observation']; cid, role = row['candidateId'], row['reservedRole']
        if cid in ids or obs['candidateId'] != cid or obs['reservedRole'] != role:
            raise ValueError('P54Q duplicate/ID correspondence')
        ids.add(cid)
        aliases = ['component:' + v['componentId']]
        for key in ('taskId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId'):
            aliases.extend(key + ':' + val for val in (row.get(key), (row.get('ancestry') or {}).get(key)) if val)
        for alias in aliases:
            if owners.setdefault(alias, role) != role:
                raise ValueError('P54Q component/family leakage')
    return True


def load_source(source):
    directory = (ROOT / source).resolve()
    if directory.parent != (ROOT / 'output/physical120-graph-source/p54q-v1').resolve():
        raise ValueError('P54Q source directory scope')
    manifest, context = [base.read(directory / f) for f in ('output-manifest.json', 'context.json')]
    if manifest['contextHash'] != base.file_sha(directory / 'context.json') or directory.name != manifest['contextHash'][:16] or context['version'] != graph.SOURCE_VERSION:
        raise ValueError('P54Q source manifest/version')
    for f, h in manifest['files'].items():
        path = (directory / f).resolve()
        if path.parent != directory or base.file_sha(path) != h:
            raise ValueError('P54Q source file integrity')
    if context['dataHashes'] != {f: h for f, h in manifest['files'].items() if f != 'context.json'}:
        raise ValueError('P54Q source file coverage')
    for hashes in ('sourceHashes', 'sourceManifests', 'additionalInputHashes'):
        for f, h in context[hashes].items():
            path = (ROOT / f).resolve()
            if not path.is_relative_to(ROOT) or base.file_sha(path) != h:
                raise ValueError('P54Q source upstream hash')
    lines = (directory / 'graph-inputs.jsonl').read_bytes().splitlines(keepends=True)
    index = base.read(directory / 'input-index.json')
    if len(lines) != len(index) or len(lines) != 156:
        raise ValueError('P54Q input correspondence')
    values = []
    for line, entry in zip(lines, index, strict=True):
        value = json.loads(line); row, obs = value['geometry'], value['observation']
        if (hashlib.sha256(line).hexdigest() != entry['inputLineSHA256'] or row['candidateId'] != entry['candidateId']
                or row['reservedRole'] != entry['reservedRole'] or value['componentId'] != entry['componentId']):
            raise ValueError('P54Q input binding')
        # Select TRAIN by public role BEFORE opening any original physical envelope.
        if row['reservedRole'] == 'train-new':
            path = (ROOT / obs['sourceEnvelope']).resolve()
            if not path.is_relative_to(ROOT) or path.name != row['candidateId'] + '.json' or base.file_sha(path) != obs['sourceEnvelopeSHA256']:
                raise ValueError('P54Q envelope hash/scope')
            envelope = base.read(path); record = envelope['record']
            if (envelope['recordSHA256'] != obs['sourceRecordSHA256'] or record['candidateId'] != row['candidateId'] or record['reservedRole'] != 'train-new'
                    or record['physicalContextHash'] != obs['sourcePhysicalContextHash'] or record['candidateSHA256'] != obs['sourceCandidateSHA256']
                    or record['evaluation'] != obs['evaluation'] or record['termination'] != obs['termination']
                    or record['physics'] != row['static']['physics'] or record['physics'] != graph.static.EXPECTED_PHYSICS
                    or record['runStatus'] != obs['runStatus'] or record['executionError'] != obs['executionError']
                    or record['diagnosticOnly'] is not True or record['trainingEligible'] is not False or record['formalTrainingEligible'] is not False
                    or obs['rawSourceFlagsNotRewritten'] is not True):
                raise ValueError('P54Q raw observation truth/context changed')
        elif row['reservedRole'] != 'validation-new' or obs['runStatus'] != 'not-run' or obs['evaluation'] is not None or 'sourceEnvelope' in obs:
            raise ValueError('P54Q validation/test label access rejected')
        values.append(value)
    check_split(values)
    audit = base.read(directory / 'component-audit.json')
    owners = {cid: c['componentId'] for c in audit['allComponents'] for cid in c['candidateIds']}
    if len(owners) != 1689 or any(owners.get(v['geometry']['candidateId']) != v['componentId'] for v in values):
        raise ValueError('P54Q full closure correspondence')
    if set(audit['observedTrainComponents']) & set(audit['validationComponents']) or not audit['ancestorResourceShapeClosureApplied']:
        raise ValueError('P54Q closure leakage')
    registry = base.read(directory / 'vocabulary.json')
    if registry['validationOrTestUsedToFit'] is not False or registry['outcomeLabelsUsedToFit'] is not False:
        raise ValueError('P54Q fixed catalogue provenance')
    for key in ('model', 'mode', 'edge', 'failure'):
        if 'UNK' not in registry[key] or len(set(registry[key])) != len(registry[key]):
            raise ValueError('P54Q category vocabulary')
    return directory, manifest, context, values, registry


def validate_pairs(pairs, graphs):
    by_id = {g['candidateId']: g for g in graphs}; ids = set()
    for p in pairs:
        if p['pairId'] in ids or len(p['candidateIds']) != 2 or p['candidateIds'][0] == p['candidateIds'][1]:
            raise ValueError('P54Q duplicate/invalid pair')
        ids.add(p['pairId']); a, b = [by_id[cid] for cid in p['candidateIds']]
        if a['reservedRole'] != 'train-new' or b['reservedRole'] != 'train-new' or a['componentId'] != b['componentId'] or a['componentId'] != p['componentId'] or a['globalRaw'] != b['globalRaw']:
            raise ValueError('P54Q pair TRAIN/component/global mismatch')
        both = a['labels']['classificationRaw'][0] == b['labels']['classificationRaw'][0] == 1
        gap = a['labels']['regressionRaw'][0] - b['labels']['regressionRaw'][0] if both else None
        useful = both and abs(gap) >= .5
        if p['timeComparisonMask'] != both or p['rankingLabelMask'] != useful or (gap is None) != (p['firstMinusSecondSuccessfulTime'] is None):
            raise ValueError('P54Q failed/unobserved pair incorrectly labelled')
        if both and abs(gap - p['firstMinusSecondSuccessfulTime']) > 1e-9:
            raise ValueError('P54Q time pair gap')
        if p['rankingTarget'] != ((1 if gap > 0 else -1) if useful else None):
            raise ValueError('P54Q time ranking target')
    return True


def smoke(graphs, registry, pairs):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(SEED)
    eligible = [p for p in pairs if p['rankingLabelMask']]
    chosen = list(dict.fromkeys(cid for p in eligible[:4] for cid in p['candidateIds']))
    chosen += [g['candidateId'] for g in graphs if g['reservedRole'] == 'train-new' and g['candidateId'] not in chosen][:max(0, 8-len(chosen))]
    by_id = {g['candidateId']: g for g in graphs}; batch = graph.collate([by_id[cid] for cid in chosen])
    model = graph.Physical120InterfaceGNN(registry, 136)
    output = model(batch); task_loss, terms = graph.multitask_loss(output, batch)
    pair_loss, pair_count = graph.paired_time_loss(output, batch, pairs)
    loss = task_loss + .1 * pair_loss; loss.backward()
    gradients = [p.grad for p in model.parameters()]
    if not pair_count or not all(g is not None and torch.isfinite(g).all() for g in gradients) or not torch.isfinite(loss):
        raise ValueError('P54Q smoke nonfinite/missing gradient or pair')
    if output['capture'].shape != (len(chosen),) or output['regression'].shape != (len(chosen), 4) or output['failure'].shape != (len(chosen), len(registry['failure'])):
        raise ValueError('P54Q forward shapes')
    if not torch.equal(batch['graphIndex'][batch['edgeIndex'][0]], batch['graphIndex'][batch['edgeIndex'][1]]):
        raise ValueError('P54Q cross-graph edge')
    return dict(seed=SEED, cpu=True, batchCandidateIds=chosen, batchSize=len(chosen), taskLoss=float(task_loss.detach()),
                terms=terms, pairLoss=float(pair_loss.detach()), pairCount=pair_count, loss=float(loss.detach()),
                outputs={k: list(v.shape) for k, v in output.items()},
                predictionSHA256=base.sha({k: v.detach().tolist() for k, v in output.items()}),
                gradientSHA256=hashlib.sha256(b''.join(g.detach().numpy().tobytes() for g in gradients)).hexdigest(),
                allGradientsPresentAndFinite=True, backwardPasses=1, optimizerSteps=0, weightsSaved=False,
                formalTrainingRun=False, performanceEvaluation=False, validationOrTestLabelsRead=0, formalTrainingEligible=False)


def convert(source, verify_only=False):
    directory, source_manifest, source_context, values, registry = load_source(source)
    raw = [graph.graph_from_input(v, registry) for v in values]
    train = [g for g in raw if g['reservedRole'] == 'train-new']; params = graph.fit_normalization(train)
    graphs = [graph.normalize(g, params) for g in raw]
    boundary = len(values[0]['geometry']['static']['basinEvidence']['boundary'])
    for g in graphs: graph.validate_graph(g, registry, boundary)
    pairs = base.read(directory / 'spatial-pairs.json'); validate_pairs(pairs, graphs)
    smoke_report = smoke(graphs, registry, pairs)
    classification = Counter(g['observationProvenance']['termination'] for g in train)
    unknown = {g['candidateId']: g['unknownCategories'] for g in graphs if g['unknownCategories']}
    quality = dict(version=graph.VERSION, totalGraphs=len(graphs), labelledTraining=120, unlabelledValidation=36, testExported=0,
                   captureDistribution=dict(Counter(str(g['labels']['classificationRaw'][0]) for g in train)),
                   failureDistribution=dict(classification), regressionObservedCounts=[sum(g['labels']['regressionMask'][i] for g in train) for i in range(4)],
                   regressionLossCounts=[sum(g['labels']['regressionLossMask'][i] for g in train) for i in range(4)],
                   rawNodeDimension=29, rawEdgeDimension=17, globalDimension=136,
                   nodeCountRange=[min(len(g['nodeRaw']) for g in graphs), max(len(g['nodeRaw']) for g in graphs)],
                   edgeCountRange=[min(len(g['edgeRaw']) for g in graphs), max(len(g['edgeRaw']) for g in graphs)],
                   inheritedPrelabelMetadataRows=sum(g['inheritedPrelabelMetadata'] for g in graphs),
                   inheritedMetadataInterpretation='36 I/L/O original prelabel descriptors are 60s; actual physics and admitted observed labels independently verified 120s, originals not rewritten',
                   unknownCategories=unknown, nanOrInfinity=False, trainOnlyNormalization=True, fixedCatalogueNoHeldoutFit=True,
                   fullClosureNoLeakage=True, allFailuresRetained=True, strictPairs=len(pairs), labelledTimePairs=sum(p['rankingLabelMask'] for p in pairs),
                   old96NotRun=96, validationLabelsAvailable=False, readyForIndependentModelSelection=False,
                   newPhysicalRuns=0, optimizerSteps=0, trainedModels=0, trainingAuthorized=False, formalTrainingEligible=False)
    split_ids = {role: [g['candidateId'] for g in graphs if g['reservedRole'] == role] for role in graph.ROLES}
    schema = dict(version=graph.VERSION, nodeRaw=graph.NODE_FEATURES, edgeRaw=graph.EDGE_FEATURES, globalRaw=base.global_features(boundary),
                  nodeCategorical=['model', 'mode'], edgeCategorical=['edge'], classification=['capture', 'failureType'], regression=graph.REGRESSIONS,
                  basinBoundaryVertices=boundary, vocabularyOrigin=registry['origin'], scoreDefined=False,
                  representation='physical entity nodes + ordered visit nodes; support counted separately; shared instance counts inventory once',
                  inputExclusions=['outcomes', 'capture labels', 'trajectory observations', 'component/family IDs', 'source role'],
                  labelPolicy='success time/length only if captured; all valid observed diagnostics retained; censored exact-MSE masks off; validation fully masked')
    files = {'vocabulary.json': (directory / 'vocabulary.json').read_bytes(), 'feature-schema.json': base.encode(schema),
             'train-normalization.json': base.encode(params), 'quality-report.json': base.encode(quality),
             'smoke-report.json': base.encode(smoke_report), 'spatial-pairs.json': base.encode(pairs),
             'component-audit.json': (directory / 'component-audit.json').read_bytes()}
    for role in graph.ROLES:
        files[role + '.jsonl'] = b''.join(base.encode(g) for g in graphs if g['reservedRole'] == role)
    context = dict(version=graph.VERSION, sourceDirectory=directory.relative_to(ROOT).as_posix(), sourceContextHash=source_manifest['contextHash'],
                   sourceManifestSHA256=base.file_sha(directory / 'output-manifest.json'),
                   codeHashes={f: base.file_sha(ROOT / f) for f in SOURCES},
                   dataHashes={f: hashlib.sha256(c).hexdigest() for f, c in files.items()}, splitCandidateIds=split_ids,
                   splitCounts={k: len(v) for k, v in split_ids.items()}, seed=SEED,
                   runtime=dict(python=platform.python_version(), torch=torch.__version__, device='cpu'),
                   sourceProtocolVersions=source_context['sourceProtocols'], validationPolicy=source_context['validationPolicy'],
                   testPolicy=source_context['testPolicy'], trainingAuthorized=False, formalTrainingEligible=False)
    files['context.json'] = base.encode(context); context_hash = hashlib.sha256(files['context.json']).hexdigest()
    output = ROOT / 'ml/data/physical120-graph/p54q-v1' / context_hash[:16]
    if not verify_only: output.mkdir(parents=True, exist_ok=True)
    for f, content in files.items(): immutable(output / f, content, verify_only)
    immutable(output / 'data-manifest.json', base.encode(dict(contextHash=context_hash, files={f: hashlib.sha256(c).hexdigest() for f, c in files.items()})), verify_only)
    train_ds, val_ds = [Physical120Dataset(output, role) for role in graph.ROLES]
    a, b = [next(iter(make_loader(train_ds, seed=SEED))) for _ in range(2)]
    if a['candidateId'] != b['candidateId'] or list(cid for batch in make_loader(val_ds) for cid in batch['candidateId']) != split_ids['validation-new']:
        raise ValueError('P54Q loader seed/order')
    return dict(output=output.relative_to(ROOT).as_posix(), contextHash=context_hash, **quality, smoke=smoke_report, loaderVerified=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--source', required=True); parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(); print(json.dumps(convert(args.source, args.verify_only), ensure_ascii=False, indent=2, allow_nan=False))
