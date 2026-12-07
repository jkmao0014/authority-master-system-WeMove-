"""P54-AL: TRAIN-only observed receiver targets, static-only inference, no updates.

Receiver dynamics are supervision, never graph features. Missing events remain
null with false masks; a missing crossing is not a negative height observation.
This module has no training or physical execution entry point.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import grouped_physical_generalization as grouped
import physical_learnability_audit as audit

ROOT = audit.ROOT
VERSION = 'masked-receiver-auxiliary-interface-p54al-v1'
AK = Path('output/receiver-evidence-curve-plan/p54ak-v1/efb6391469da374e')
AK_HASH = 'efb6391469da374eb49d4cf9235243c878515e428b795cd280b073b7f241c16c'
AI = Path('ml/experiments/observed-validation-development/p54ai-v1/884015bd41ee67f1')
AI_HASH = '884015bd41ee67f1acb139192336c308b089269166276dc6c6f32033cd684e0d'
AK_QA = Path('output/receiver-evidence-curve-plan-qa/p54ak-v1/2026-10-24T08-48-43-168Z')
PARENT = ROOT/'ml/data/receiver-auxiliary-interface/p54al-v1'
DROP = 'registered-drop-to-ground-receiver'
REGRESSION = ('beforeLandingSpeed', 'beforeLandingVerticalVelocity', 'firstReceiverCrossingSignedHeightError')
CLASSIFICATION = ('firstReceiverCrossingHeightPass',)
STATIC_TENSORS = ('x', 'model', 'mode', 'xRawKind', 'edgeIndex', 'edgeAttr', 'edgeType', 'globalAttr', 'graphIndex')
CODE = ('ml/receiver_auxiliary_interface.py', 'ml/test_receiver_auxiliary_interface.py',
        'scripts/verify-receiver-auxiliary-interface.mjs')
SPEC = dict(regression=list(REGRESSION), classification=list(CLASSIFICATION),
    crossingSelection='earliest recorded forward receiver-plane crossing after registered landing, ordered by step/time; never best or capture-conditioned',
    landingSelection='stored sample immediately before observer-registered first landing; not impact restitution or per-block friction',
    masks='event observed only; other mechanisms, absent landing/crossing => null raw target + false mask',
    normalization='separate auxiliary population statistics from optimization IDs only in each unchanged P54AI fold',
    model='unchanged ordered GNN static backbone plus 24->3 regression and 24->1 classification auxiliary heads',
    loss='sum of per-target masked standardized MSE + masked height-pass BCE; smoke total=unchanged P54AI objective + 0.1 auxiliary loss',
    interpretation='posthoc development supervision interface, not evidence of improved prediction accuracy',
    seed=20261024, auxiliaryWeight=.1, optimizerSteps=0, newPhysicalRuns=0,
    formalTrainingEligible=False, testOpened=False, automaticWebPromotion=False,
    trainingAuthorized=False, physicalExecutionAuthorized=False)


def need(value, name):
    if not value:
        raise ValueError('P54AL-' + name)


def load_sources():
    with grouped.train_source_guard():
        graphs, pairs, registry, groups, tracked = grouped.load_source()
        ak = audit.checked_manifest(AK, 'output-manifest.json', tracked)
        ai = audit.checked_manifest(AI, 'result-manifest.json', tracked)
        audit.checked_manifest(AK_QA, 'output-manifest.json', tracked)
        need(ak['protocolSHA256'] == AK_HASH and ai['protocolSHA256'] == AI_HASH, 'frozen-source-versions')
        need(audit.file_sha(ROOT/AI/'protocol.json') == AI_HASH and
             audit.file_sha(ROOT/AK/'protocol.json') == AK_HASH, 'source-protocol-hashes')
        quality = audit.read(ROOT/AK_QA/'verification-report.json')
        need(quality['allChecksPassed'] and quality['nodeTests'] == 61 and not quality['testOpened'], 'AK-QA')
        for protocol, keys in ((audit.read(ROOT/AI/'protocol.json'), ('inputHashes', 'codeHashes')),
                               (audit.read(ROOT/AK/'protocol.json'), ('inputHashes', 'sourceHashes', 'extraHashes'))):
            for key in keys:
                for name, expected in protocol[key].items():
                    need(audit.file_sha(ROOT/name) == expected, 'source-drift-' + name)
                    tracked[name] = expected
        for binding in audit.read(ROOT/AK/'source-bindings.json'):
            need(binding['reservedRole'] == 'train-new', 'receiver-source-TRAIN')
            name = binding['sourceEnvelope']
            need(audit.file_sha(ROOT/name) == binding['envelopeSHA256'], 'trajectory-source-drift')
            tracked[name] = binding['envelopeSHA256']
        folds = grouped.split_folds(graphs, groups)
        need(folds == audit.read(ROOT/AI/'protocol.json')['folds'], 'unchanged-folds')
        cases = audit.lines(ROOT/AK/'receiver-cases.jsonl')
    return graphs, pairs, registry, groups, tracked, folds, cases


def extract_targets(graphs, cases):
    need(len(graphs) == len({g['candidateId'] for g in graphs}), 'duplicate-graph')
    need(len(cases) == len({c['candidateId'] for c in cases}), 'duplicate-case')
    by = {c['candidateId']: c for c in cases}
    expected = {g['candidateId'] for g in graphs if g['mechanism'] == DROP}
    need(set(by) == expected, 'receiver-ID-correspondence')
    rows = []
    for g in graphs:
        need(g['reservedRole'] == 'train-new' and g['formalTrainingEligible'] is False, 'TRAIN-only')
        row = dict(candidateId=g['candidateId'], reservedRole='train-new',
            regressionRaw=[None]*3, regressionMask=[False]*3,
            classificationRaw=[None], classificationMask=[False],
            labelSource='not-applicable' if g['candidateId'] not in by else 'P54AK-observed-trajectory',
            landingStep=None, firstCrossingStep=None, formalTrainingEligible=False,
            rawMetadataPromoted=False, dynamicEvidenceMayEnterInputs=False)
        c = by.get(g['candidateId'])
        if c:
            need(c['originalEvaluationUnchanged'] and c['detail']['instrumentedReplayExactlyMatches'] and
                 not c['formalTrainingEligible'] and not c['newPhysicalRuns'], 'verified-case')
            need(c['termination'] not in ('not-run', 'execution-error'), 'unobserved-result')
            need(int(c['captured']) == g['labels']['classificationRaw'][0], 'original-label-correspondence')
            a = c['arrival']
            crossings = c['detail']['receiverExitCrossingsAfterLanding']
            need(a['registeredLanding'] or not crossings, 'crossing-without-landing')
            if a['registeredLanding']:
                before, at = a['beforeLanding'], a['atLanding']
                need(before is not None and at is not None and before['time'] < at['time'], 'landing-samples')
                row['regressionRaw'][:2] = [before['speed'], before['velocity']['y']]
                row['regressionMask'][:2] = [True, True]
                row['landingStep'] = a['landingStep']
            if crossings:
                first = min(crossings, key=lambda x: (x['step'], x['time']))
                need(first['step'] >= a['landingStep'] and first['heightTolerance'] == .16, 'crossing-context')
                error = first['signedHeightError']
                need(first['heightPass'] == (abs(error) <= first['heightTolerance']), 'height-label-definition')
                row['regressionRaw'][2] = error
                row['regressionMask'][2] = True
                row['classificationRaw'][0] = int(first['heightPass'])
                row['classificationMask'][0] = True
                row['firstCrossingStep'] = first['step']
        validate_target(row)
        rows.append(row)
    return rows


def validate_target(row):
    need(row['reservedRole'] == 'train-new' and row['formalTrainingEligible'] is False, 'target-role')
    for kind, size in (('regression', 3), ('classification', 1)):
        raw, masks = row[kind+'Raw'], row[kind+'Mask']
        need(len(raw) == len(masks) == size, 'target-dimension')
        for value, mask in zip(raw, masks, strict=True):
            need(type(mask) is bool, 'boolean-mask')
            need((value is not None) == mask, 'null-mask-agreement')
            if mask:
                need(type(value) in (int, float), 'numeric-label')
                audit.finite(value)
                if kind == 'classification':
                    need(value in (0, 1), 'binary-label')


def target_map(rows):
    need(len(rows) == len({r['candidateId'] for r in rows}), 'duplicate-target')
    for row in rows:
        validate_target(row)
    return {r['candidateId']: r for r in rows}


def fit_normalizer(rows, optimization_ids):
    by = target_map(rows)
    need(len(optimization_ids) == len(set(optimization_ids)) and set(optimization_ids) <= set(by), 'fit-whitelist')
    selected = [by[c] for c in optimization_ids]
    return dict(version=VERSION, candidateIds=list(optimization_ids), heldoutOrValidationUsed=False,
        targets=[dict(name=name, **grouped.observed.fit_values(
            [[r['regressionRaw'][j]] for r in selected if r['regressionMask'][j]], 1))
            for j, name in enumerate(REGRESSION)])


def collate_targets(rows, candidate_ids, normalizer):
    by = target_map(rows)
    need(len(candidate_ids) == len(set(candidate_ids)) and set(candidate_ids) <= set(by), 'batch-target-IDs')
    selected = [by[c] for c in candidate_ids]
    # Zeros exist only as masked tensor placeholders, never as observed raw labels.
    regression = [[(r['regressionRaw'][j]-p['mean'][0])/p['std'][0]
                   if r['regressionMask'][j] else 0. for j, p in enumerate(normalizer['targets'])] for r in selected]
    result = dict(candidateId=list(candidate_ids),
        regression=torch.tensor(regression, dtype=torch.float32),
        regressionMask=torch.tensor([r['regressionMask'] for r in selected], dtype=torch.bool),
        classification=torch.tensor([[r['classificationRaw'][0] or 0] for r in selected], dtype=torch.float32),
        classificationMask=torch.tensor([r['classificationMask'] for r in selected], dtype=torch.bool))
    need(all(torch.isfinite(v).all() for v in result.values() if isinstance(v, torch.Tensor)), 'finite-target-batch')
    return result


def static_input(batch):
    """Projection is explicit. Even candidate strings become anonymous row IDs."""
    result = {key: batch[key] for key in STATIC_TENSORS}
    result['candidateId'] = list(range(len(batch['candidateId'])))
    need(all(isinstance(result[k], torch.Tensor) and torch.isfinite(result[k]).all() for k in STATIC_TENSORS), 'finite-static-tensors')
    return result


class ReceiverAuxiliaryGNN(nn.Module):
    def __init__(self, registry, seed=SPEC['seed']):
        super().__init__()
        self.backbone = grouped.build_model('ordered-gnn', registry, seed)
        self.receiver_regression = nn.Linear(24, 3)
        self.receiver_classification = nn.Linear(24, 1)

    def forward(self, inputs):
        need(set(inputs) == set(STATIC_TENSORS) | {'candidateId'}, 'static-input-keys-only')
        need(inputs['candidateId'] == list(range(len(inputs['candidateId']))), 'anonymous-input-IDs')
        representation = []
        # Read the existing shared graph representation without modifying the
        # frozen backbone source or passing any labels through its forward API.
        handle = self.backbone.graph.register_forward_hook(lambda _m, _i, out: representation.append(out))
        try:
            out = self.backbone(inputs)
        finally:
            handle.remove()
        need(len(representation) == 1, 'one-representation')
        out['receiverRegression'] = self.receiver_regression(representation[0])
        out['receiverClassification'] = self.receiver_classification(representation[0])
        return out


def auxiliary_loss(output, targets, candidate_ids, optimization_ids):
    need(targets['candidateId'] == list(candidate_ids), 'loss-target-order')
    need(len(candidate_ids) == len(set(candidate_ids)) and set(candidate_ids) == set(optimization_ids) and
         len(candidate_ids) == len(optimization_ids), 'loss-optimization-whitelist')
    pred, logits = output['receiverRegression'], output['receiverClassification']
    need(pred.shape == targets['regression'].shape == targets['regressionMask'].shape and
         logits.shape == targets['classification'].shape == targets['classificationMask'].shape, 'loss-shapes')
    need(all(torch.isfinite(v).all() for v in (pred, logits, targets['regression'], targets['classification'])), 'finite-loss-input')
    need(targets['regressionMask'].dtype == targets['classificationMask'].dtype == torch.bool, 'loss-boolean-masks')
    need(((targets['classification'] == 0) | (targets['classification'] == 1)).all(), 'loss-binary-targets')
    loss = pred.sum()*0 + logits.sum()*0
    counts = []
    for j in range(3):
        mask = targets['regressionMask'][:, j]
        counts.append(int(mask.sum()))
        if mask.any():
            loss = loss + F.mse_loss(pred[mask, j], targets['regression'][mask, j])
    mask = targets['classificationMask']
    if mask.any():
        loss = loss + F.binary_cross_entropy_with_logits(logits[mask], targets['classification'][mask])
    return loss, dict(regressionValid=counts, classificationValid=int(mask.sum()))


def smoke(graphs, pairs, registry, rows, fold):
    data = grouped.fold_data(graphs, pairs, fold)
    norm = fit_normalizer(rows, fold['optimizationCandidateIds'])
    batch = grouped.make_batch(data['train'], SPEC['seed'])
    targets = collate_targets(rows, batch['candidateId'], norm)
    model = ReceiverAuxiliaryGNN(registry)
    initial = grouped.state_hash(model)
    inputs = static_input(batch)
    output = model(inputs)
    base_loss, _ = grouped.objective(output, batch, data['trainPairs'], fold['optimizationCandidateIds'])
    aux_loss, counts = auxiliary_loss(output, targets, batch['candidateId'], fold['optimizationCandidateIds'])
    auxiliary_shared_gradient, = torch.autograd.grad(aux_loss, (model.backbone.node_in.weight,), retain_graph=True)
    need(torch.isfinite(auxiliary_shared_gradient).all() and auxiliary_shared_gradient.abs().sum() > 0,
         'auxiliary-supervision-reaches-static-backbone')
    loss = base_loss + SPEC['auxiliaryWeight']*aux_loss
    gradients = torch.autograd.grad(loss, tuple(model.parameters()))
    need(torch.isfinite(loss) and all(torch.isfinite(g).all() for g in gradients), 'finite-gradient')
    need(initial == grouped.state_hash(model) and all(p.grad is None for p in model.parameters()), 'no-weight-updates')
    need(tuple(output['receiverRegression'].shape) == (len(data['train']), 3) and
         tuple(output['receiverClassification'].shape) == (len(data['train']), 1), 'forward-dimensions')
    return dict(fold=fold['fold'], optimizationGraphs=len(data['train']),
        heldoutGraphs=len(data['heldout']), **counts, totalLoss=float(loss.detach()),
        baseLoss=float(base_loss.detach()), auxiliaryLoss=float(aux_loss.detach()),
        finiteGradients=True, auxiliarySupervisionReachesBackbone=True,
        initialAndFinalStateSHA256=initial, weightsUnchanged=True,
        optimizerSteps=0, checkpointWritten=False), norm


def execute(verify_only=False):
    grouped.configure()
    graphs, pairs, registry, groups, tracked, folds, cases = load_sources()
    before = audit.sha(graphs)
    rows = extract_targets(graphs, cases)
    protocol = dict(version=VERSION, specification=SPEC, inputHashes=tracked,
        codeHashes={p: audit.file_sha(ROOT/p) for p in (*CODE, *grouped.CODE)}, folds=folds,
        groupAssignment=groups, sourceAIHash=AI_HASH, sourceAKHash=AK_HASH,
        authority=dict(newTraining=False, optimizerConstruction=False, weightExport=False, physicalExecution=False, testOpening=False))
    h = audit.sha(protocol)
    directory = PARENT/h[:16]
    need(not verify_only or (directory/'output-manifest.json').exists(), 'completed-interface-required')
    def save(name, value):
        path = directory/name
        if verify_only:
            need(path.exists() and path.read_bytes() == audit.encoded(value), 'reproduced-' + name)
        else:
            audit.immutable(path, value)
    save('protocol.json', protocol)
    save('receiver-targets.json', dict(version=VERSION, rows=rows))
    reports = []
    with grouped.train_source_guard(), patch.object(torch.optim, 'Adam', side_effect=AssertionError('P54AL-no-optimizer')), \
         patch.object(torch.optim, 'AdamW', side_effect=AssertionError('P54AL-no-optimizer')), \
         patch.object(torch.optim, 'SGD', side_effect=AssertionError('P54AL-no-optimizer')), \
         patch.object(torch, 'save', side_effect=AssertionError('P54AL-no-weights')):
        for fold in folds:
            report, norm = smoke(graphs, pairs, registry, rows, fold)
            reports.append(report)
            save(f"fold{fold['fold']}-aux-normalization.json", norm)
            normalized_rows = [dict(r, regressionStandardized=[
                (v-p['mean'][0])/p['std'][0] if mask else None
                for v, mask, p in zip(r['regressionRaw'], r['regressionMask'], norm['targets'], strict=True)]) for r in rows]
            save(f"fold{fold['fold']}-targets.json", dict(fold=fold['fold'], rows=normalized_rows,
                optimizationCandidateIds=fold['optimizationCandidateIds'], heldoutCandidateIds=fold['heldoutCandidateIds'],
                heldoutTargetsForbiddenInLoss=True))
    valid = [sum(r['regressionMask'][i] for r in rows) for i in range(3)]
    binary = [r['classificationRaw'][0] for r in rows if r['classificationMask'][0]]
    quality = dict(version=VERSION, graphs=len(graphs), receiverRoutes=len(cases),
        regressionValid=valid, classificationValid=len(binary), heightPass=sum(binary), heightFail=len(binary)-sum(binary),
        noReceiverScope=80, missingLanding=1, missingCrossingAfterLanding=2,
        noNaNOrInfinity=True, originalGraphsAndLabelsUnchanged=before == audit.sha(graphs),
        foldOnlyNormalization=True, staticInputsOnly=True, finiteGradients=True, weightsUnchanged=True,
        optimizerSteps=0, newPhysicalRuns=0, checkpointWritten=False, testOpened=False,
        oldValidationLabelsParsed=0, reservedValidationLabelsParsed=0, formalTrainingEligible=False,
        predictionImprovementEstablished=False, fullRepositoryRegressionRun=False, browserE2ERun=False)
    need(valid == [39, 39, 37] and (sum(binary), len(binary)-sum(binary)) == (24, 13), 'fixed-observed-counts')
    need(quality['originalGraphsAndLabelsUnchanged'], 'original-mutated')
    save('feature-label-schema.json', dict(version=VERSION, staticTensorKeys=list(STATIC_TENSORS),
        candidateId='anonymous row index only; actual candidate IDs stay outside forward',
        regression=list(REGRESSION), classification=list(CLASSIFICATION),
        forbiddenForwardInputs=['trajectory', 'arrival', 'velocity', 'labels', 'masks', 'captured', 'failureType'],
        rawNullMeans='unobserved or not applicable, never an ordinary physical negative',
        originalFeatureDimensions=dict(node=29, edge=17, global_=136)))
    save('forward-gradient-report.json', dict(smokes=reports, optimizerSteps=0, weightsExported=False))
    save('quality-report.json', quality)
    for name, expected in {**tracked, **protocol['codeHashes']}.items():
        need(audit.file_sha(ROOT/name) == expected, 'source-mutated-' + name)
    files = ['protocol.json', 'receiver-targets.json', 'feature-label-schema.json', 'forward-gradient-report.json', 'quality-report.json']
    files += [f'fold{i}-{suffix}.json' for i in range(3) for suffix in ('aux-normalization', 'targets')]
    save('output-manifest.json', dict(protocolSHA256=h, files={f: audit.file_sha(directory/f) for f in files}))
    return dict(output=directory.relative_to(ROOT).as_posix(), protocolSHA256=h, byteReproduced=verify_only, **quality)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    print(audit.encoded(execute(args.verify_only)).decode('utf8'), end='')
