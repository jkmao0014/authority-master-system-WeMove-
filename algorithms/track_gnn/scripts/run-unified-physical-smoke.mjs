import * as RAPIER from '../src/rapier.es.js';
import { readFileSync, existsSync, mkdirSync, realpathSync, renameSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { root } from './run-balanced-physical-batch.mjs';
import { complexSnapshot } from './prepare-complex-unified-data.mjs';
import { loadUnifiedInputs } from './prepare-unified-physical-data.mjs';
import { auditComplexRows } from './lib/complex-unified-preflight.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { selectUnifiedSmoke, SMOKE_VERSION } from './lib/unified-smoke-selection.mjs';
import { initializeChannelRapier } from './lib/physical-channel-rapier.mjs';
import { runUnifiedDevelopmentTrial, validateUnifiedDevelopmentRecord, unifiedExecutionError, UNIFIED_RUNTIME_VERSION } from './lib/unified-development-rapier.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { UNIFIED_OBSERVER_VERSION, UNIFIED_LABEL_VERSION } from '../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';

export const P41_SOURCE = 'output/complex-unified-data-preflight/p41-v1/a834f7746afeb707';
export const P41_HASH = 'a834f7746afeb7073bd442387447a20ba36df08d0b46f7cf2ba452db4bbd2585';
const entry = fileURLToPath(import.meta.url), sources = () => sourceTreeHashes(entry);
export const smokeProtectedSnapshot = () => ({ old: complexSnapshot(), p41: treeHashes(resolve(root, P41_SOURCE)) });
const need = (v, why) => { if (!v) throw Error('P42-' + why); };
export function loadSmokeSource() {
    const directory = resolve(root, P41_SOURCE), context = read(resolve(directory, 'context.json')), manifest = read(resolve(directory, 'output-manifest.json'));
    need(digest(json(context)) === P41_HASH && manifest.contextHash === P41_HASH, 'source-context-hash');
    for (const [name, h] of Object.entries(manifest.files)) need(digest(readFileSync(resolve(directory, name))) === h, 'source-file-hash:' + name);
    const generation = read(resolve(directory, 'frozen-candidates.json')), reservation = read(resolve(directory, 'role-reservation.json'));
    need(digest(json(generation)) === context.candidateSetSHA256 && digest(json(reservation)) === context.reservationSHA256
        && json(reservation) === json(generation.reservation), 'source-candidates-or-reservation');
    need(digest(json(complexSnapshot())) === context.protectedSnapshotSHA256, 'old-protected-snapshot');
    for (const [file, h] of Object.entries(context.sourceHashes)) need(digest(readFileSync(resolve(root, file))) === h, 'source-code-changed');
    for (const [model, h] of Object.entries(context.assets)) need(digest(readFileSync(resolve(root, 'assets/models/edited', model))) === h, 'source-asset-changed');
    const base = loadUnifiedInputs();
    need(digest(json(base.basinEvidence)) === context.basinSHA256 && base.evidence.evidenceContextHash === context.geometryEvidenceContextHash, 'source-evidence-changed');
    auditComplexRows(generation, base);
    return { ...base, generation, sourceContext: context, sourceContextHash: P41_HASH, reservation };
}
export function runtimeOptionsFor(state, row) {
    return { root, basinEvidence: state.basinEvidence, physicalContextHash: state.physicalContextHash,
        sourceContextHash: P41_HASH, reservedRole: row.reservedRole };
}
function makeLedger(state, verifyOnly = false) {
    const byId = new Map(state.rows.map(r => [r.candidate.candidateId, r])), cache = new Map();
    return new DurablePhysicalLedger({ directory: resolve(state.output, 'ledger'), contextHash: state.physicalContextHash,
        candidateIds: state.context.authorizedIds, verifyOnly, purpose: 'fixed12-P41-unified-observer-real-smoke-P42',
        validateRecord: (record, id) => {
            const row = byId.get(id); need(row && record.candidateId === id && record.physicalContextHash === state.physicalContextHash, 'record-not-authorized');
            const h = digest(json(record));
            if (cache.get(id) !== h) { validateUnifiedDevelopmentRecord(record, row.candidate, runtimeOptionsFor(state, row)); cache.set(id, h); }
        } });
}
const hist = values => values.reduce((m, v) => (m[v] = (m[v] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length }
    : { count: 0, min: null, max: null, mean: null };
export function smokeReport(state, records, projection) {
    const valid = records.filter(r => r.runStatus === 'completed'), captured = valid.filter(r => r.evaluation.captured);
    const sourceIndex = state.generation.rows.map(row => {
        const result = records.find(r => r.candidateId === row.candidate.candidateId), pending = projection.rows.find(r => r.candidateId === row.candidate.candidateId);
        return { candidateId: row.candidate.candidateId, taskId: row.candidate.taskId, taskFamilyId: row.candidate.taskFamilyId,
            routeFamilyId: row.candidate.routeFamilyId, routeLineageId: row.candidate.routeLineageId, reservedRole: row.reservedRole,
            mechanism: row.candidate.mechanism, geometryAudit: row.geometryAudit, selectedForSmoke: Boolean(pending),
            runStatus: pending?.runStatus ?? 'not-run', captureLabel: result?.evaluation?.captureLabel ?? null,
            labelMask: result?.evaluation?.labelMask ?? false, evaluation: result?.evaluation ?? null, formalTrainingEligible: false };
    });
    const byMechanism = {};
    for (const m of ['straight-fed-curved-return', 'reuse-before-lower-ground-receiver', 'registered-drop-to-ground-receiver']) {
        const subset = valid.filter(r => state.rows.find(row => row.candidate.candidateId === r.candidateId).candidate.mechanism === m);
        byMechanism[m] = { completed: subset.length, captured: subset.filter(r => r.evaluation.captured).length, terminations: hist(subset.map(r => r.termination)) };
    }
    return { report: { version: SMOKE_VERSION, physicalContextHash: state.physicalContextHash, sourceContextHash: P41_HASH,
        sourceTotal: 60, plannedSmoke: 12, completed: valid.length, captured: captured.length, captureRate: valid.length ? captured.length / valid.length : null,
        smokeNotRun: projection.counts['not-run'] ?? 0, allSourceNotRun: sourceIndex.filter(r => r.runStatus === 'not-run').length,
        executionErrors: projection.counts['execution-error'] ?? 0, interruptedUnresolved: projection.counts['interrupted-unresolved'] ?? 0,
        smokeComplete: valid.length === 12, all60PhysicalComplete: false, byMechanism, terminations: hist(valid.map(r => r.termination)),
        observedEffectiveMotionTime: stats(valid.map(r => r.evaluation.effectiveMotionTime)), successfulEffectiveMotionTime: stats(captured.map(r => r.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(valid.map(r => r.evaluation.trajectoryLength)), trajectorySamples: valid.reduce((n, r) => n + r.trajectory.length, 0),
        failures: valid.filter(r => !r.evaluation.captured).map(r => ({ candidateId: r.candidateId, termination: r.termination,
            firstUncompletedVisit: r.evaluation.firstUncompletedVisit, failureSequenceIndex: r.evaluation.failureSequenceIndex,
            intermediateTransfer: r.evaluation.intermediateTransfer, lastSample: r.evaluation.lastSample })),
        gates: { selectedExactly12BeforeLabels: true, sourceRoleReservationUnchanged: true, source60Preserved: true,
            recordOnlineOfflineReplayEqual: true, exactFrozenPhysics: true, realGlbTrimeshes: true, executionErrorsMasked: true,
            all12Complete: valid.length === 12, noExecutionErrors: !(projection.counts['execution-error'] ?? 0),
            validationReuseLandingCoverage: false, whole60LabelsComplete: false },
        sourceRoleCounts: state.reservation.counts, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        oldLabelsReused: false, sealed12OutcomesUsed: false, modelTestOpened: false, newGraphDatasetCreated: false,
        trainingEpochs: 0, optimizerSteps: 0, readyForTraining: false, readyForBulkPhysics: false, formalTrainingEligible: false }, sourceIndex };
}
function publish(state, ledger, projection, verifyOnly) {
    const records = projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).map(r => ledger.result(r.candidateId));
    const result = smokeReport(state, records, projection), files = { 'quality-report.json': json(result.report), 'candidate-index.jsonl': result.sourceIndex.map(json).join('') };
    const manifest = { physicalContextHash: state.physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([n, c]) => [n, digest(c)])),
        resultEnvelopes: Object.fromEntries(records.map(r => ['ledger/results/' + r.candidateId + '.json', digest(readFileSync(ledger.file('results/' + r.candidateId + '.json')))])) };
    const h = digest(json(manifest)), dir = resolve(state.output, 'reports', h);
    if (!verifyOnly) mkdirSync(dir, { recursive: true });
    for (const [name, content] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(dir, name), content, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'reports/' + h, manifestSHA256: h }), file = resolve(state.output, 'latest-report.json');
    if (verifyOnly) need(readFileSync(file, 'utf8') === pointer, 'report-pointer-changed');
    else if (!existsSync(file) || readFileSync(file, 'utf8') !== pointer) {
        const next = file + '.' + randomUUID() + '.next'; immutable(next, pointer);
        // Rename is only an atomic pointer update; immutable results are never replaced.
        renameSync(next, file);
    }
    return { reportDirectory: dir, ...result };
}
export async function prepareUnifiedSmoke() {
    const base = loadSmokeSource(), oldArtifacts = smokeProtectedSnapshot(), selection = selectUnifiedSmoke(base.generation);
    await initializeChannelRapier();
    const context = { version: SMOKE_VERSION, sourceDirectory: P41_SOURCE, sourceContextHash: P41_HASH,
        selectionSHA256: digest(json(selection)), sourceHashes: sources(), oldArtifacts,
        assetHashes: base.sourceContext.assets, basinSHA256: digest(json(base.basinEvidence)), physics: GENERAL_PHYSICS,
        runtimeVersion: UNIFIED_RUNTIME_VERSION, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        runtime: { node: process.version, platform: process.platform, arch: process.arch, engine: RAPIER.version() },
        authorizedIds: selection.rows.map(r => r.candidate.candidateId), maxNewTrials: 12, allSourceCandidates: 60,
        modelTestOpened: false, formalTrainingEligible: false };
    const physicalContextHash = digest(json(context)), output = resolve(root, 'output/unified-physical-smoke/p42-v1', physicalContextHash.slice(0, 16));
    need(json(smokeProtectedSnapshot()) === json(oldArtifacts), 'history-changed-during-prepare'); mkdirSync(output, { recursive: true });
    const freezeFile = resolve(output, 'freeze-record.json'), frozenAtUtc = existsSync(freezeFile) ? read(freezeFile).frozenAtUtc : new Date().toISOString();
    const files = { 'context-manifest.json': json(context), 'frozen-plan.json': json(selection),
        'freeze-record.json': json({ physicalContextHash, frozenAtUtc, beforeAnyClaim: true, authorizedIds: context.authorizedIds,
            maxNewTrials: 12, sourceRolesUnchanged: true, formalTrainingEligible: false }) };
    for (const [name, content] of Object.entries(files)) immutable(resolve(output, name), content);
    immutable(resolve(output, 'plan-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([n, c]) => [n, digest(c)])) }));
    const state = { ...base, rows: selection.rows, selection, context, physicalContextHash, output }, ledger = makeLedger(state);
    return { output, physicalContextHash, executedThisRun: 0, ...await publish(state, ledger, ledger.recover().projection, false) };
}
export async function loadUnifiedSmoke(directory) {
    const allowed = realpathSync(resolve(root, 'output/unified-physical-smoke/p42-v1')), output = realpathSync(resolve(root, directory));
    need(dirname(output) === allowed && /^[a-f0-9]{16}$/.test(output.slice(allowed.length + 1)), 'directory-outside-scope');
    const context = read(resolve(output, 'context-manifest.json')), physicalContextHash = digest(json(context)), manifest = read(resolve(output, 'plan-manifest.json'));
    need(manifest.physicalContextHash === physicalContextHash && output === resolve(allowed, physicalContextHash.slice(0, 16)), 'context-hash');
    for (const [name, h] of Object.entries(manifest.files)) need(digest(readFileSync(resolve(output, name))) === h, 'frozen-file-hash');
    need(json(sources()) === json(context.sourceHashes) && json(smokeProtectedSnapshot()) === json(context.oldArtifacts), 'source-or-history-changed');
    const base = loadSmokeSource(), selection = selectUnifiedSmoke(base.generation); await initializeChannelRapier();
    need(context.sourceDirectory === P41_SOURCE && context.sourceContextHash === P41_HASH && context.selectionSHA256 === digest(json(selection))
        && json(selection) === json(read(resolve(output, 'frozen-plan.json'))) && json(context.physics) === json(GENERAL_PHYSICS)
        && context.runtimeVersion === UNIFIED_RUNTIME_VERSION && context.observerVersion === UNIFIED_OBSERVER_VERSION && context.labelVersion === UNIFIED_LABEL_VERSION
        && context.basinSHA256 === digest(json(base.basinEvidence)) && json(context.assetHashes) === json(base.sourceContext.assets)
        && context.maxNewTrials === 12 && context.allSourceCandidates === 60 && context.modelTestOpened === false
        && json(context.authorizedIds) === json(selection.rows.map(r => r.candidate.candidateId))
        && json(context.runtime) === json({ node: process.version, platform: process.platform, arch: process.arch, engine: RAPIER.version() }), 'plan-input-or-runtime-mismatch');
    const freeze = read(resolve(output, 'freeze-record.json'));
    need(freeze.physicalContextHash === physicalContextHash && freeze.beforeAnyClaim === true && freeze.maxNewTrials === 12
        && json(freeze.authorizedIds) === json(context.authorizedIds) && Number.isFinite(Date.parse(freeze.frozenAtUtc)), 'freeze-record');
    return { ...base, selection, rows: selection.rows, context, physicalContextHash, output };
}
export async function runUnifiedSmoke({ directory, verifyOnly = false, maxNew = 12, log = console.log, ...extra } = {}) {
    need(directory && typeof verifyOnly === 'boolean' && Number.isInteger(maxNew) && maxNew >= 1 && maxNew <= 12
        && typeof log === 'function' && !Object.keys(extra).length, 'invalid-options');
    const state = await loadUnifiedSmoke(directory), ledger = makeLedger(state, verifyOnly), recovered = ledger.recover();
    need(!recovered.projection.counts['interrupted-unresolved'], 'unresolved-claim-needs-manual-audit-no-auto-rerun');
    const reusedThisRun = recovered.projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).length; let executedThisRun = 0;
    if (!verifyOnly) for (const row of state.rows) {
        const id = row.candidate.candidateId;
        if (existsSync(ledger.file('results/' + id + '.json'))) { need(ledger.result(id).runStatus !== 'execution-error', 'prior-error-needs-diagnosis'); continue; }
        if (executedThisRun >= maxNew) break;
        need(json(sources()) === json(state.context.sourceHashes), 'source-changed-during-run');
        for (const [model, h] of Object.entries(state.context.assetHashes)) need(digest(readFileSync(resolve(root, 'assets/models/edited', model))) === h, 'asset-changed-during-run');
        const attempt = ledger.claim(id); need(attempt.status === 'claimed', 'claim-refused');
        log('Rapier ' + (row.runIndex + 1) + '/12 ' + id + ' ' + row.candidate.mechanism + ' ' + row.reservedRole);
        let record;
        try { record = await runUnifiedDevelopmentTrial(row.candidate, runtimeOptionsFor(state, row)); }
        catch (e) { record = unifiedExecutionError(row.candidate, runtimeOptionsFor(state, row), e); }
        let projection;
        try { projection = ledger.commit(id, record, attempt.claim); }
        catch (e) { immutable(resolve(state.output, id + '-unvalidated-' + randomUUID() + '.json'), json({ record, error: e.stack ?? String(e) })); throw e; }
        executedThisRun++; await publish(state, ledger, projection, false);
        log('saved ' + (projection.counts.completed ?? 0) + '/12; ' + (record.termination ?? record.runStatus));
        need(record.runStatus !== 'execution-error', 'execution-error-preserved-stop-for-diagnosis');
    }
    need(json(smokeProtectedSnapshot()) === json(state.context.oldArtifacts), 'history-changed');
    return { output: state.output, physicalContextHash: state.physicalContextHash, executedThisRun, reusedThisRun,
        ...await publish(state, ledger, ledger.projection(), verifyOnly) };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2);
        let result;
        if (a.length === 1 && a[0] === '--prepare-only') result = await prepareUnifiedSmoke();
        else if (['--run', '--verify-only'].includes(a[0]) && [3, 5].includes(a.length) && a[1] === '--directory'
            && (a.length === 3 || a[0] === '--run' && a[3] === '--max-new' && /^\d+$/.test(a[4])))
            result = await runUnifiedSmoke({ directory: a[2], verifyOnly: a[0] === '--verify-only', maxNew: a.length === 5 ? Number(a[4]) : 12 });
        else throw Error('P42-usage: --prepare-only | --run|--verify-only --directory DIR [--max-new 1..12]');
        const { sourceIndex, ...compact } = result; console.log(JSON.stringify(compact, null, 2));
    } catch (e) { console.error(e.stack); process.exitCode = 1; }
}
