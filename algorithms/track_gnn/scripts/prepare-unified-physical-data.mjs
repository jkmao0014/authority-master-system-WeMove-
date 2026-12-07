import { readFileSync, mkdirSync, existsSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { ablationSnapshot } from './run-physical-capture-ablation.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { loadP6Evidence } from './run-closed-physical-reuse.mjs';
import { generateSeedCandidates, coverageReport, P40_VERSION, P40_SEED, COVERAGE_REQUIREMENTS } from './lib/unified-data-preflight.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { UNIFIED_OBSERVER_VERSION, UNIFIED_LABEL_VERSION, createUnifiedContract } from '../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';

export const P39_EXPERIMENT = 'ml/experiments/physical-capture-ablation/p39-v1/4c7a3762948cbaec';
export const unifiedSnapshot = () => ({ prior: ablationSnapshot(), p39: treeHashes(resolve(root, P39_EXPERIMENT)) });
export const GEOMETRY_SOURCES = [
    'output/physical-balanced-batch/p27-v1/364d40d063423931/frozen-candidates.json',
    'output/physical-structural-coverage/p31-v1/8d5adf051a4e66a0/frozen-candidates.json',
    'output/physical-return-mechanism/p32-v1/0a42a4078e6ce43e/frozen-candidates.json',
    'output/physical-reuse-landing/p33-v1/8a919c62bd16f832/frozen-candidates.json'
];
export function loadUnifiedInputs() {
    const historical = GEOMETRY_SOURCES.flatMap(f => {
        const payload = read(resolve(root, f)), rows = Array.isArray(payload) ? payload : payload.candidates;
        if (!Array.isArray(rows)) throw Error('P40-frozen-geometry-source');
        return rows.map(r => r.candidate ?? r);
    });
    if (historical.length !== 150 || historical.some(c => !c.graph || !c.walk)) throw Error('P40-history-geometry-count');
    return { root, evidence: loadP6Evidence(), basinEvidence: read(resolve(root, 'output/physical-reuse-development/v1/e6a86c54ff8b3df1/MK-geometry-evidence.json')),
        historical, inputGeometryHashes: Object.fromEntries(GEOMETRY_SOURCES.map(f => [f, digest(readFileSync(resolve(root, f)))])) };
}

export function prepareUnified({ verifyOnly = false, ...extra } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(extra).length) throw Error('P40-invalid-options-no-physics-command');
    const before = unifiedSnapshot(), args = loadUnifiedInputs();
    const generation = generateSeedCandidates(args, args.historical), rows = generation.rows;
    const report = coverageReport(rows);
    if (!rows.length || new Set(rows.map(r => r.candidate.candidateId)).size !== rows.length
        || JSON.stringify([...new Set(rows.map(r => r.geometryAudit.functionalEntities))].sort((a, b) => a - b)) !== JSON.stringify(Array.from({ length: 11 }, (_, i) => i + 6))) {
        throw Error('P40-seed-integrity-or-length-coverage');
    }
    // Geometry-only legacy probes establish creator acceptance, NOT new samples,
    // new independent families, replay labels or evidence of actual capture.
    const probe = [args.historical.find(c => !c.intermediateTransfers?.length),
        args.historical.find(c => c.intermediateTransfers?.length && !c.intermediateTransfers[0].interfaceVersion),
        args.historical.find(c => c.intermediateTransfers?.[0]?.interfaceVersion?.includes('p33'))];
    if (probe.some(c => !c)) throw Error('P40-missing-legacy-geometry-probe');
    const probes = probe.map(c => {
        const contract = createUnifiedContract(c, args.basinEvidence);
        return { candidateId: c.candidateId, interfaceKind: contract.interfaceKind, semanticInput: contract.semanticInput,
            geometryOnlyLegacyProbe: true, newTrainingSample: false, labelsCopied: false, formalTrainingEligible: false };
    });
    const sourceHashes = sourceTreeHashes(fileURLToPath(import.meta.url));
    const models = [...new Set(rows.flatMap(r => r.candidate.graph.entities.map(e => e.modelName)))].sort();
    const context = { version: P40_VERSION, seed: P40_SEED, inputGeometryHashes: args.inputGeometryHashes,
        geometryEvidenceContextHash: args.evidence.evidenceContextHash, basinSHA256: digest(json(args.basinEvidence)), sourceHashes,
        assets: Object.fromEntries(models.map(m => [m, digest(readFileSync(resolve(root, 'assets/models/edited', m)))])),
        previousProtectedSnapshotSHA256: digest(json(before)), candidateSetSHA256: digest(json(generation)),
        observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION, frozenPhysics: GENERAL_PHYSICS,
        candidateIds: rows.map(r => r.candidate.candidateId), authorizedRapierRuns: 0, trainingAuthorized: false,
        modelTestOpened: false, formalTrainingEligible: false };
    const contextHash = digest(json(context)), output = resolve(root, 'output/unified-physical-data-preflight/p40-v1', contextHash.slice(0, 16));
    const preparedAt = existsSync(resolve(output, 'freeze-record.json')) ? read(resolve(output, 'freeze-record.json')).preparedAtUtc : new Date().toISOString();
    const oldTasks = new Set(args.historical.map(c => c.taskFamilyId));
    const taskMatches = rows.filter(r => oldTasks.has(r.candidate.taskFamilyId)).map(r => r.candidate.candidateId);
    const files = { 'context.json': json(context), 'frozen-candidates.json': json(generation), 'coverage-report.json': json(report),
        'static-input-probes.json': json(probes), 'input-contract.json': json({ version: 'new-unified-input-contract-p40-v1',
            requiredStaticFields: ['orderedVisits', 'physicalChannelId', 'modeId', 'input', 'output', 'baseLayer', 'transitions', 'flightRegion', 'targetMK', 'basinEvidence', 'physics'],
            usesOutcomeLabels: false, tensorCodecImplemented: false, normalizationFitted: false, formalTrainingEligible: false }),
        'candidate-index.jsonl': rows.map(r => json({ candidateId: r.candidate.candidateId, taskId: r.candidate.taskId,
            routeFamilyId: r.candidate.routeFamilyId, routeLineageId: r.candidate.routeLineageId,
            functionalEntities: r.geometryAudit.functionalEntities, runStatus: 'not-run', captureLabel: null, labelMask: false,
            reservedRole: r.reservedRole, formalTrainingEligible: false })).join(''),
        'lineage-preflight.json': json({ newSeedCohorts: generation.conservativeNewLineageCohorts, structuralShapeClasses: new Set(rows.map(r => r.structuralShapeKey)).size,
            independentStatisticalTasksClaimed: 0, allSeedsKeptTogether: true, taskHashRecipeMatchesP27: true, matchingOldTaskCandidateIds: taskMatches,
            role: 'unassigned-before-labels-no-training', rolesFrozen: false, cannotTrainOrLabelBeforeRoleAudit: true,
            sealedCounterflowMechanismUsedToGenerateSeeds: false, formalTrainingEligible: false }),
        'next-batch-protocol.json': json({ version: P40_VERSION, coverageRequirements: COVERAGE_REQUIREMENTS,
            captureCriterion: 'all declared ordered channel exits + every registered airborne/receiver transition + first qualified MK basin within60s',
            motionTimeDefinition: 'right-endpoint-dt when speed>frozen-threshold and inside current declared channel/registered-flight/terminal scope; stop at first terminal event',
            masks: { 'not-run': false, 'execution-error': false, completedCaptureClassification: true, successfulTimeRegression: 'captured-only', timeoutObservedTime: 'censored-not-success-time' },
            failureOutcomeQuotasForced: false, failureSamplesMayOnlyComeFromRealSimulation: true,
            scope: { placementLayers: 2, functionalEntitiesIncludingMK: [6, 16], maximumVisitsIncludingMK: 32, maxTime: 60 },
            newLabelVersionOnly: UNIFIED_LABEL_VERSION, oldLabelsMayNotBeRelabeled: true, reuseOldPhysicalOutcomeForbidden: true,
            physicsMustRemainExact: GENERAL_PHYSICS, provisionalRoles: 'unassigned; family/ancestry reservation required BEFORE labels',
            physicalRunsAuthorizedNow: 0, readyForTraining: false, formalTrainingEligible: false }),
        'freeze-record.json': json({ contextHash, preparedAtUtc: preparedAt, beforeNewLabels: true, labelsAvailable: 0, authorizedPhysicalTrials: 0, formalTrainingEligible: false }),
        'protected-before.json': json(before) };
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    for (const [name, content] of Object.entries(files)) immutable(resolve(output, name), content, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ contextHash, files: Object.fromEntries(Object.entries(files).map(([n, c]) => [n, digest(c)])) }), verifyOnly);
    if (JSON.stringify(unifiedSnapshot()) !== JSON.stringify(before) || JSON.stringify(sourceTreeHashes(fileURLToPath(import.meta.url))) !== JSON.stringify(sourceHashes)) throw Error('P40-old-data-or-source-changed');
    return { output: relative(root, output).replaceAll('\\', '/'), contextHash, candidateCount: rows.length, historicalGeometryEntriesChecked: args.historical.length,
        conservativeSeedCohorts: 1, coverage: report.byMechanism, missingMechanisms: report.missingMechanisms,
        newPhysicalTrials: 0, labelsAvailable: 0, allNotRun: true, coverageComplete: report.coverageComplete, readyForTraining: false,
        oldDataModelsAndResultsUnchanged: true, modelTestOpened: false, formalTrainingEligible: false };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2);
        if (a.length !== 1 || !['--prepare-only', '--verify-only'].includes(a[0])) throw Error('P40-usage: --prepare-only | --verify-only (no simulation/label flags)');
        console.log(JSON.stringify(prepareUnified({ verifyOnly: a[0] === '--verify-only' }), null, 2));
    } catch (e) { console.error(e.stack); process.exitCode = 1; }
}
