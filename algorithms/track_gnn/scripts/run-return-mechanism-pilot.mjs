import { readFileSync, writeFileSync, existsSync, mkdirSync, realpathSync, renameSync, openSync, fsyncSync, closeSync } from 'node:fs';
import { resolve, relative, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { root, P27_DIRECTORY } from './run-balanced-physical-batch.mjs';
import { loadPilot, PROTECTED_DIRECTORIES } from './run-structural-coverage-pilot.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { TASK_VERSION, TASK_SEED, generateReturnTaskPreflight, validateReturnTask } from './lib/curved-return-task-preflight.mjs';
import { reserveDevelopmentTaskRoles } from './lib/physical-task-role-reservation.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { runBalancedTrial, cachedRecordValidator } from './lib/balanced-batch-rapier.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

export const P31_DIRECTORY = 'output/physical-structural-coverage/p31-v1/8d5adf051a4e66a0';
export const P32_PROTECTED = [...PROTECTED_DIRECTORIES, P31_DIRECTORY];
const P31_HASH = '8d5adf051a4e66a0a05bf213e672fdd72e6576df40c883968e386016559e012a';
const P31_REPORT = '15c18f86cc668ed50e3d945faffbe227802ba229c5c92e6d3db376d062e05d45';
const SPLIT = 'ml/data/physical-multichannel-graph/p30-v1/82f82c2a0728f36f/dataset-split.json';
const json = v => JSON.stringify(v) + '\n', sha = b => createHash('sha256').update(b).digest('hex'), read = f => JSON.parse(readFileSync(f));
export const protectedTaskSnapshot = () => Object.fromEntries(P32_PROTECTED.map(dir => [dir, treeHashes(resolve(root, dir))]));
function immutable(file, content, verifyOnly = false) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P32-immutable-mismatch: ' + file); return; }
    if (verifyOnly) throw Error('P32-missing-frozen-file: ' + file);
    const fd = openSync(file, 'wx'); try { writeFileSync(fd, content); fsyncSync(fd); } finally { closeSync(fd); }
}
function sources() {
    const seen = new Map();
    function visit(file) {
        if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(mjs|js)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(fileURLToPath(import.meta.url));
    return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : 1));
}
export async function loadTaskInputs() {
    const base = await loadPilot(P31_DIRECTORY);
    if (base.physicalContextHash !== P31_HASH) throw Error('P32-old-P31-context-changed');
    const pointer = read(resolve(base.output, 'latest-report.json'));
    if (pointer.manifestSHA256 !== P31_REPORT || pointer.reportDirectory !== 'reports/' + P31_REPORT) throw Error('P32-old-P31-report-changed');
    const dir = resolve(base.output, pointer.reportDirectory), bytes = readFileSync(resolve(dir, 'output-manifest.json'));
    if (sha(bytes) !== P31_REPORT) throw Error('P32-old-P31-report-hash');
    const manifest = JSON.parse(bytes);
    for (const [f, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(dir, f))) !== h) throw Error('P32-old-P31-file-hash');
    for (const [f, h] of Object.entries(manifest.resultEnvelopes)) if (sha(readFileSync(resolve(base.output, f))) !== h) throw Error('P32-old-P31-result-hash');
    const oldRows = [...read(resolve(root, P27_DIRECTORY, 'frozen-candidates.json')).candidates, ...base.rows];
    return { ...base, oldRows, oldAssignments: read(resolve(root, SPLIT)).assignments };
}
export function auditReturnTaskPlan(generation, base) {
    const rows = generation.candidates, ids = rows.map(r => r.candidate.candidateId);
    if (generation.version !== TASK_VERSION || generation.rootSeed !== TASK_SEED || generation.existingMechanismMatchCount !== 0 || rows.length !== 12 || new Set(ids).size !== 12
        || new Set(rows.map(r => r.signature)).size !== 12 || rows.some((r, i) => r.runIndex !== i)
        || generation.trainingEligible !== false || generation.formalTrainingEligible !== false || generation.splitCreated !== false) throw Error('P32-invalid-frozen-plan');
    for (const row of rows) validateReturnTask(row, base);
    const reservation = reserveDevelopmentTaskRoles(base.oldRows, rows, base.oldAssignments);
    if (rows.filter(r => r.candidate.mechanism === 'straight-fed-curved-return').length !== 6 || rows.filter(r => r.candidate.intermediateTransfers).length !== 6
        || generation.directCurveReleaseAudit.length !== 4 || generation.directCurveReleaseAudit.some(r => r.audit.status !== 'pending-release-evidence' || r.physicalRuns !== 0 || r.captureLabel !== null || r.labelMask !== false)) throw Error('P32-mechanism-or-rejected-release-audit');
    return reservation;
}
export async function prepareReturnTaskPilot() {
    const base = await loadTaskInputs(), before = protectedTaskSnapshot();
    const generation = generateReturnTaskPreflight(base, [...base.historicalCandidates, ...base.oldRows.map(r => r.candidate)]), reservation = auditReturnTaskPlan(generation, base);
    const context = { version: TASK_VERSION, seed: TASK_SEED, generationSHA256: sha(json(generation)), reservationSHA256: sha(json(reservation)),
        oldArtifacts: before, sourceHashes: sources(), assetHashes: base.context.assetHashes, basinSHA256: sha(json(base.basinEvidence)),
        physics: GENERAL_PHYSICS, runtime: { node: process.version, platform: process.platform, arch: process.arch },
        authorizedIds: generation.candidates.map(r => r.candidate.candidateId), maxNewTrials: 12,
        prospectiveRoleRule: reservation.newRoleRule, noOldSplitMutation: true, noModelInferenceOrTraining: true, formalTrainingEligible: false };
    const physicalContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-return-mechanism/p32-v1', physicalContextHash.slice(0, 16));
    if (JSON.stringify(protectedTaskSnapshot()) !== JSON.stringify(before)) throw Error('P32-history-changed-during-planning');
    mkdirSync(output, { recursive: true });
    const freezeFile = resolve(output, 'freeze-record.json'), frozenAtUtc = existsSync(freezeFile) ? read(freezeFile).frozenAtUtc : new Date().toISOString();
    const files = { 'context-manifest.json': json(context), 'frozen-candidates.json': json(generation), 'future-role-reservation.json': json(reservation),
        'release-rejection-audit.json': json(generation.directCurveReleaseAudit),
        'freeze-record.json': json({ physicalContextHash, frozenAtUtc, frozenBeforeFirstClaim: true, rolesReservedBeforeNewLabels: true,
            authorizedIds: context.authorizedIds, authorizedNewTrials: 12, independentPaperTestClaimed: false, formalTrainingEligible: false }) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content);
    immutable(resolve(output, 'plan-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, c]) => [f, sha(c)])) }));
    const state = { ...base, rows: generation.candidates, generation, reservation, context, physicalContextHash, output };
    const ledger = makeLedger(state, false), projection = ledger.recover().projection;
    return { output, physicalContextHash, executedThisRun: 0, ...publish(state, ledger, projection, false) };
}
export async function loadReturnTaskPilot(directory) {
    const allowed = resolve(root, 'output/physical-return-mechanism/p32-v1'), output = resolve(root, directory);
    if (dirname(output) !== allowed || !/^[a-f0-9]{16}$/.test(output.slice(allowed.length + 1))) throw Error('P32-directory-outside-versioned-root');
    const context = read(resolve(output, 'context-manifest.json')), physicalContextHash = sha(JSON.stringify(context)), manifest = read(resolve(output, 'plan-manifest.json'));
    if (manifest.physicalContextHash !== physicalContextHash || output !== resolve(allowed, physicalContextHash.slice(0, 16))) throw Error('P32-context-hash');
    for (const [f, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(output, f))) !== h) throw Error('P32-frozen-file-hash');
    if (JSON.stringify(context.sourceHashes) !== JSON.stringify(sources()) || JSON.stringify(context.physics) !== JSON.stringify(GENERAL_PHYSICS)
        || JSON.stringify(context.runtime) !== JSON.stringify({ node: process.version, platform: process.platform, arch: process.arch })
        || JSON.stringify(context.oldArtifacts) !== JSON.stringify(protectedTaskSnapshot())) throw Error('P32-source-physics-runtime-or-history-changed');
    for (const [f, h] of Object.entries(context.assetHashes)) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P32-asset-changed');
    const base = await loadTaskInputs(), generation = read(resolve(output, 'frozen-candidates.json')), reservation = auditReturnTaskPlan(generation, base), freeze = read(resolve(output, 'freeze-record.json'));
    if (sha(json(generation)) !== context.generationSHA256 || sha(json(reservation)) !== context.reservationSHA256
        || JSON.stringify(reservation) !== JSON.stringify(read(resolve(output, 'future-role-reservation.json')))
        || sha(json(base.basinEvidence)) !== context.basinSHA256 || context.maxNewTrials !== 12
        || JSON.stringify(context.authorizedIds) !== JSON.stringify(generation.candidates.map(r => r.candidate.candidateId))
        || freeze.physicalContextHash !== physicalContextHash || freeze.frozenBeforeFirstClaim !== true || freeze.rolesReservedBeforeNewLabels !== true
        || !Number.isFinite(Date.parse(freeze.frozenAtUtc))) throw Error('P32-plan-or-role-reservation-changed');
    return { ...base, rows: generation.candidates, generation, reservation, context, physicalContextHash, output };
}
function makeLedger(state, verifyOnly) {
    return new DurablePhysicalLedger({ directory: resolve(state.output, 'ledger'), contextHash: state.physicalContextHash, candidateIds: state.context.authorizedIds,
        validateRecord: cachedRecordValidator(state.rows, state), verifyOnly, purpose: 'frozen12-straight-fed-return-and-cross-layer-P32' });
}
const distribution = values => values.reduce((m, v) => (m[v] = (m[v] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length }
    : { count: 0, min: null, max: null, mean: null };
export function summarizeReturnTaskPilot(state, records, projection) {
    const ids = records.map(r => r.candidateId);
    if (new Set(ids).size !== ids.length || records.some(r => !state.context.authorizedIds.includes(r.candidateId))) throw Error('P32-report-identity');
    const valid = records.filter(r => r.runStatus === 'completed'), captured = valid.filter(r => r.evaluation.captured);
    const byMechanism = [...new Set(state.rows.map(r => r.candidate.mechanism))].sort().map(mechanism => {
        const rows = state.rows.filter(r => r.candidate.mechanism === mechanism), selection = valid.filter(r => rows.some(row => row.candidate.candidateId === r.candidateId));
        const successes = selection.filter(r => r.evaluation.captured).length;
        return { mechanism, planned: rows.length, completed: selection.length, captured: successes, captureRate: selection.length ? successes / selection.length : null,
            actualReuseCounts: distribution(selection.map(r => r.evaluation.actualReusedEntities.length)),
            witnessedCrossLayerLandings: selection.filter(r => r.evaluation.betweenEntityBaseLayerTransitionCompleted).length };
    });
    return { version: TASK_VERSION, physicalContextHash: state.physicalContextHash, planned: 12, completed: valid.length, captured: captured.length,
        captureRate: valid.length ? captured.length / valid.length : null, notRun: projection.counts['not-run'] ?? 0,
        executionErrors: projection.counts['execution-error'] ?? 0, interruptedUnresolved: projection.counts['interrupted-unresolved'] ?? 0,
        terminations: distribution(valid.map(r => r.termination)), physicalComplete: valid.length === 12, byMechanism,
        successfulEffectiveMotionTime: stats(captured.map(r => r.evaluation.effectiveMotionTime)), observedEffectiveMotionTime: stats(valid.map(r => r.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(valid.map(r => r.evaluation.trajectoryLength)), trajectorySamples: valid.reduce((n, r) => n + r.trajectory.length, 0),
        failures: valid.filter(r => !r.evaluation.captured).map(r => ({ candidateId: r.candidateId, termination: r.termination,
            firstUncompletedVisit: r.evaluation.firstUncompletedVisit, failureSequenceIndex: r.evaluation.failureSequenceIndex,
            effectiveMotionTimeCensored: r.evaluation.effectiveMotionTimeCensored, lastSample: r.evaluation.lastSample })),
        newDisconnectedDevelopmentComponents: state.reservation.newOnlyDisconnectedComponents,
        prospectiveCountsForFutureDatasetOnly: state.reservation.reservedCounts, currentP30GraphCountsUnchanged: { train: 85, validation: 18, test: 17 },
        gates: { uniqueIdsAndLayouts: true, strictGeometryAndRelease: true, frozenBeforeNewLabels: true, unchangedPhysics: true, recordsFullyReplayValidated: true,
            rejectedCurveReleasesNotRun: true, existingDataAndSplitUnchanged: true, labelsNotUsedForReservation: true,
            newDisconnectedReturnComponent: true, sufficientIndependentTestReuseCoverage: false, all12PhysicalComplete: valid.length === 12 },
        readyForTrustworthyGnnBenchmark: false, newGraphDatasetCreated: false, gnnInvoked: false, trainingEpochs: 0, optimizerSteps: 0,
        trainingEligible: false, formalTrainingEligible: false,
        limitations: ['One new disconnected development component is not six independent families or a proof of statistical independence.',
            'Six new return candidates are pre-reserved for future development validation; inherited P25 cross-layer variants keep their old group role.',
            'The P30 graph dataset, normalization and 85/18/17 split are untouched. Future role counts are not a converted or trained dataset.',
            'No new reuse family was added to test; its coverage gate remains false. Uniform-friction Rapier is not reality calibrated.'] };
}
function publish(state, ledger, projection, verifyOnly) {
    const records = projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).map(r => ledger.result(r.candidateId)), report = summarizeReturnTaskPilot(state, records, projection);
    const index = state.rows.map(row => ({ candidateId: row.candidate.candidateId, mechanism: row.candidate.mechanism, runIndex: row.runIndex,
        geometryAudit: row.geometryAudit, prospectiveDevelopmentRole: state.reservation.assignments[row.candidate.candidateId],
        ...projection.rows.find(r => r.candidateId === row.candidate.candidateId), evaluation: records.find(r => r.candidateId === row.candidate.candidateId)?.evaluation ?? null,
        executionError: records.find(r => r.candidateId === row.candidate.candidateId)?.executionError ?? null, formalTrainingEligible: false }));
    const files = { 'quality-report.json': json(report), 'candidate-index.jsonl': index.map(json).join('') }, manifest = { physicalContextHash: state.physicalContextHash,
        files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, sha(content)])),
        resultEnvelopes: Object.fromEntries(records.map(r => ['ledger/results/' + r.candidateId + '.json', sha(readFileSync(ledger.file('results/' + r.candidateId + '.json')))])) };
    const h = sha(json(manifest)), reportDirectory = resolve(state.output, 'reports', h);
    if (!verifyOnly) mkdirSync(reportDirectory, { recursive: true });
    for (const [f, content] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(reportDirectory, f), content, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'reports/' + h, manifestSHA256: h }), file = resolve(state.output, 'latest-report.json');
    if (verifyOnly) { if (readFileSync(file, 'utf8') !== pointer) throw Error('P32-report-pointer-mismatch'); }
    else if (!existsSync(file) || readFileSync(file, 'utf8') !== pointer) { const next = file + '.' + randomUUID() + '.next'; immutable(next, pointer); renameSync(next, file); }
    return { reportDirectory, report };
}
export async function runReturnTaskPilot({ directory, verifyOnly = false, maxNew = 12, log = console.log, ...unsupported } = {}) {
    if (!directory || typeof verifyOnly !== 'boolean' || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 12 || typeof log !== 'function' || Object.keys(unsupported).length) throw Error('P32-invalid-options');
    const state = await loadReturnTaskPilot(directory), ledger = makeLedger(state, verifyOnly), recovered = ledger.recover();
    if (recovered.projection.counts['interrupted-unresolved']) throw Error('P32-unresolved-claim-no-auto-rerun');
    const reusedThisRun = recovered.projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).length; let executedThisRun = 0;
    if (!verifyOnly) for (const row of state.rows) {
        const id = row.candidate.candidateId;
        if (existsSync(ledger.file('results/' + id + '.json'))) { if (ledger.result(id).runStatus === 'execution-error') throw Error('P32-existing-error-needs-diagnosis'); continue; }
        if (executedThisRun >= maxNew) break;
        if (JSON.stringify(sources()) !== JSON.stringify(state.context.sourceHashes)) throw Error('P32-source-changed-during-run');
        for (const [f, h] of Object.entries(state.context.assetHashes)) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P32-asset-changed-during-run');
        validateReturnTask(row, state); const attempt = ledger.claim(id); if (attempt.status !== 'claimed') throw Error('P32-claim-failed');
        log('Rapier ' + (row.runIndex + 1) + '/12 ' + id + ' ' + row.candidate.mechanism);
        let record;
        try { record = await runBalancedTrial(row.candidate, state); }
        catch (error) { record = { candidateId: id, physicalContextHash: state.physicalContextHash, trialIndex: 0, runStatus: 'execution-error',
            executionError: error.stack ?? String(error), trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        let projection;
        try { projection = ledger.commit(id, record, attempt.claim); }
        catch (error) { immutable(resolve(state.output, id + '-unvalidated-' + randomUUID() + '.json'), json({ record, error: error.stack ?? String(error) })); throw error; }
        executedThisRun++; publish(state, ledger, projection, false); log('saved ' + (projection.counts.completed ?? 0) + '/12; ' + (record.termination ?? record.runStatus));
        if (record.runStatus === 'execution-error') throw Error('P32-error-preserved-stop-for-diagnosis');
    }
    if (JSON.stringify(protectedTaskSnapshot()) !== JSON.stringify(state.context.oldArtifacts)) throw Error('P32-history-changed');
    return { output: state.output, physicalContextHash: state.physicalContextHash, executedThisRun, reusedThisRun, ...publish(state, ledger, ledger.projection(), verifyOnly) };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try {
        const args = process.argv.slice(2);
        if (args.length === 1 && args[0] === '--prepare-only') console.log(JSON.stringify(await prepareReturnTaskPilot(), null, 2));
        else if (['--run', '--verify-only'].includes(args[0]) && [3, 5].includes(args.length) && args[1] === '--directory'
            && (args.length === 3 || (args[0] === '--run' && args[3] === '--max-new' && /^\d+$/.test(args[4])))) {
            console.log(JSON.stringify(await runReturnTaskPilot({ directory: args[2], verifyOnly: args[0] === '--verify-only', maxNew: args.length === 5 ? Number(args[4]) : 12 }), null, 2));
        } else throw Error('usage: node scripts/run-return-mechanism-pilot.mjs --prepare-only | --run|--verify-only --directory output/physical-return-mechanism/p32-v1/HASH [--max-new 1..12]');
    } catch (error) { console.error(error); process.exitCode = 1; }
}
