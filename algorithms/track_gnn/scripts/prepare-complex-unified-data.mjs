import { readFileSync, mkdirSync, existsSync, realpathSync } from 'node:fs';
import { resolve, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadUnifiedInputs, unifiedSnapshot } from './prepare-unified-physical-data.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { generateComplexPreflight, auditComplexRows, P41_VERSION, P41_SEED } from './lib/complex-unified-preflight.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { UNIFIED_LABEL_VERSION, UNIFIED_OBSERVER_VERSION } from '../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';

export const P40_DIRECTORY = 'output/unified-physical-data-preflight/p40-v1/e803fb181ab2da19';
export const complexSnapshot = () => ({ prior: unifiedSnapshot(), p40: treeHashes(resolve(root, P40_DIRECTORY)) });
const histogram = (rows, fn) => rows.reduce((m, r) => { const k = fn(r); m[k] = (m[k] ?? 0) + 1; return m; }, {});
export function complexCoverage(g) {
    const rows = g.rows, byRole = {};
    for (const role of ['train-new', 'validation-new']) {
        const subset = rows.filter(r => r.reservedRole === role);
        byRole[role] = { candidates: subset.length, structuralGroups: g.roots.filter(r => r.role === role).length,
            mechanisms: histogram(subset, r => r.candidate.mechanism), lengths: histogram(subset, r => r.geometryAudit.functionalEntities),
            visitsIncludingMK: histogram(subset, r => r.geometryAudit.visitsIncludingMK) };
    }
    const gaps = [];
    if (!rows.some(r => r.reservedRole === 'validation-new' && r.candidate.mechanism === 'reuse-before-lower-ground-receiver'))
        gaps.push('no-new-structural-root-validation-for-reuse-then-ground-landing-within-current-16-entity-scope');
    return { version: P41_VERSION, total: rows.length, byRole, mechanisms: histogram(rows, r => r.candidate.mechanism),
        functionalEntityCounts: histogram(rows, r => r.geometryAudit.functionalEntities),
        candidatesWithMultipleReusedEntities: rows.filter(r => r.geometryAudit.plannedReusedEntities.length >= 2).length,
        intermediateTransferCandidates: rows.filter(r => r.geometryAudit.intermediateTransfer).length,
        structuralRootGroups: g.roots.length, rootsAbsentFromHistoricalTurnDescriptors: g.roots.filter(r => !r.oldShapeSeen).length,
        physicallyIndependentTasksProven: false, newFinalTestCreated: false, gaps,
        candidatesNotRun: rows.length, physicalResults: 0, physicalSmokeReady: true, bulkPhysicsReady: false, readyForTraining: false,
        nextGates: ['unified-runtime-adapter-and-stratified-real-smoke', 'trajectory-replay-equality',
            'retain-new-validation-role-during-labeling', 'resolve-or-limit-reuse-landing-validation-claim', 'new-static-transition-graph-codec'],
        formalTrainingEligible: false };
}
export function prepareComplex({ verifyOnly = false, ...extra } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(extra).length) throw Error('P41-invalid-options-no-simulation-or-training');
    const before = complexSnapshot(), args = loadUnifiedInputs(), generation = generateComplexPreflight(args);
    auditComplexRows(generation, args);
    const report = complexCoverage(generation), sourceHashes = sourceTreeHashes(fileURLToPath(import.meta.url));
    const protocol = { version: P41_VERSION, authorizedDecision: 'user-confirmed-new-data-protocol-and-new-validation-groups-2026-10-22',
        legacyValidationRoleForNewModels: 'historical-diagnostics-only-not-generalization-or-model-selection',
        legacyDatasetIdsSplitsLabelsAndModels: 'immutable; no old candidate is relabeled or reassigned',
        historicalMechanismKnowledgeAllowedForNewTraining: true, physicalOutcomesCopied: false,
        generationInputs: 'old150-geometry-only + frozen-static-GLB-evidence; no legacy test labels or sealed12 outcomes',
        grouping: 'loop cyclic/reflection/reversal turn class OR joint upper/lower transfer turn class; ignore straight lengths/model variants; parent tails inherit root',
        taskIdentity: 'original-P27-content-hash-of-real-inventory-workspace-start-and-initialization; no split salt',
        inventoryDesign: '24 fixed distinct stock profiles assigned by deterministic structural-root iteration before labels; not random-population samples',
        newValidation: 'geometry-only predeclared novel structural roots; not a final test and not proof of arbitrary-inventory generalization',
        sealedCounterflow12: 'excluded-from-generation-training-selection-and-outcome-analysis',
        noFinalTestOrStatisticalIndependenceClaim: true,
        physics: GENERAL_PHYSICS, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        scope: { layers: 2, functionalEntitiesIncludingMK: [6, 16], visitsIncludingMK: 32, maxTime: 60 },
        labels: { 'not-run': { captureLabel: null, mask: false }, 'execution-error': { captureLabel: null, mask: false },
            completedCaptureClassification: true, successTimeRegression: 'captured-only', timeoutObservedTime: 'censored-not-success-time' },
        trainingAuthorizedThisStage: false, physicalRunsThisStage: 0, formalTrainingEligible: false };
    const models = [...new Set(generation.rows.flatMap(r => r.candidate.graph.entities.map(e => e.modelName)))].sort();
    const context = { version: P41_VERSION, seed: P41_SEED, inputGeometryHashes: args.inputGeometryHashes,
        geometryEvidenceContextHash: args.evidence.evidenceContextHash, basinSHA256: digest(json(args.basinEvidence)),
        sourceHashes, assets: Object.fromEntries(models.map(m => [m, digest(readFileSync(resolve(root, 'assets/models/edited', m)))])),
        protectedSnapshotSHA256: digest(json(before)), protocolSHA256: digest(json(protocol)),
        candidateSetSHA256: digest(json(generation)), reservationSHA256: digest(json(generation.reservation)),
        frozenPhysics: GENERAL_PHYSICS, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        modelTestOpened: false, formalTrainingEligible: false };
    const contextHash = digest(json(context)), output = resolve(root, 'output/complex-unified-data-preflight/p41-v1', contextHash.slice(0, 16));
    const frozenAtUtc = existsSync(resolve(output, 'freeze-record.json')) ? read(resolve(output, 'freeze-record.json')).frozenAtUtc : new Date().toISOString();
    const quality = { version: P41_VERSION, candidateCount: generation.rows.length,
        gates: { candidateIdsUnique: true, noDuplicateOrOldLayout: true, staticRegisteredContractsAccepted: true,
            releaseClearanceAccepted: true, taskIdentityContentHash: true, parentAndChildSameRole: true,
            taskFamilyNoCrossRole: true, routeFamilyNoCrossRole: true, routeLineageNoCrossRole: true,
            novelStructuralValidationRootsOnly: true, rolesFrozenBeforeLabels: true, allLabelsNullAndMasked: true,
            noNaNOrInfinity: true, noOldSplitOrLabelEdits: true, sealed12Excluded: true, frozenPhysicsUnchanged: true },
        geometryAuditDoesNotProveFlightOrCapture: true, provisionalDataOnly: true, trainingReady: false, formalTrainingEligible: false };
    const files = { 'context.json': json(context), 'protocol.json': json(protocol), 'frozen-candidates.json': json(generation),
        'role-reservation.json': json(generation.reservation), 'coverage-report.json': json(report), 'quality-report.json': json(quality),
        'candidate-index.jsonl': generation.rows.map(r => json({ candidateId: r.candidate.candidateId, taskId: r.candidate.taskId,
            taskFamilyId: r.candidate.taskFamilyId, routeFamilyId: r.candidate.routeFamilyId, routeLineageId: r.candidate.routeLineageId,
            structuralRootId: r.structuralRootId, parentCandidateId: r.candidate.ancestry?.candidateId ?? null, reservedRole: r.reservedRole,
            mechanism: r.candidate.mechanism, geometryAudit: r.geometryAudit, runStatus: 'not-run', captureLabel: null, labelMask: false,
            formalTrainingEligible: false })).join(''),
        'freeze-record.json': json({ contextHash, frozenAtUtc, beforeAnyNewPhysicalLabels: true, physicalResultsAvailable: 0,
            reservationSHA256: context.reservationSHA256, modelTestOpened: false, formalTrainingEligible: false }),
        'protected-before.json': json(before) };
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    for (const [name, content] of Object.entries(files)) immutable(resolve(output, name), content, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ contextHash, files: Object.fromEntries(Object.entries(files).map(([n, c]) => [n, digest(c)])) }), verifyOnly);
    if (json(complexSnapshot()) !== json(before) || json(sourceTreeHashes(fileURLToPath(import.meta.url))) !== json(sourceHashes)) throw Error('P41-protected-data-or-source-changed');
    return { output: relative(root, output).replaceAll('\\', '/'), contextHash, candidates: generation.rows.length,
        roles: generation.reservation.counts, structuralRootGroups: generation.roots.length, mechanisms: report.mechanisms,
        oldDataModelsAndResultsUnchanged: true, allNotRun: true, physicalTrials: 0, modelTestOpened: false,
        trainingReady: false, gaps: report.gaps, formalTrainingEligible: false };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2);
        if (a.length !== 1 || !['--prepare-only', '--verify-only'].includes(a[0])) throw Error('P41-usage: --prepare-only | --verify-only');
        console.log(JSON.stringify(prepareComplex({ verifyOnly: a[0] === '--verify-only' }), null, 2));
    } catch (e) { console.error(e.stack); process.exitCode = 1; }
}
