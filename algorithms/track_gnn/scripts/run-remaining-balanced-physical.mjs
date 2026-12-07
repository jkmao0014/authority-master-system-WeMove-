import { readFileSync, writeFileSync, existsSync, mkdirSync, renameSync, readdirSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { loadExecutionInputs, root } from './run-balanced-physical-batch.mjs';
import { validateBatchCandidate } from './lib/multilayer-batch-candidates.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { runBalancedTrial, cachedRecordValidator } from './lib/balanced-batch-rapier.mjs';

export const P28_HASH = '7381438b4002d213f79b0e972a867d0c367fd7e51167cfa43a3481d444a28f53';
export const VERSION = 'balanced-real-rapier-remaining90-p29-v1';
export const PURPOSE = 'real-Rapier-frozen-P27-remaining90-only';
export const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = v => JSON.stringify(v) + '\n', read = f => JSON.parse(readFileSync(f));
function immutable(file, content, verifyOnly) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P29-immutable-mismatch: ' + file); }
    else if (verifyOnly) throw Error('P29-missing-frozen-file: ' + file); else writeFileSync(file, content, { flag: 'wx' });
}
export function treeHashes(directory) {
    const result = {};
    function visit(dir) { for (const entry of readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name < b.name ? -1 : 1)) {
        const file = resolve(dir, entry.name);
        if (entry.isDirectory()) visit(file);
        else if (entry.isFile()) result[relative(directory, file).replaceAll('\\', '/')] = sha(readFileSync(file));
        else throw Error('P29-unexpected-special-file');
    } }
    visit(directory); return result;
}
function sourceHashes() {
    const seen = new Map();
    function visit(file) { if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(mjs|js)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1])); }
    visit(fileURLToPath(import.meta.url));
    return Object.fromEntries([...seen].map(([f, hash]) => [relative(root, f).replaceAll('\\', '/'), hash]).sort(([a], [b]) => a < b ? -1 : 1));
}
function verifyOldReport(directory, contextHash) {
    const pointer = read(resolve(directory, 'latest-report.json'));
    if (pointer.physicalContextHash !== contextHash || !/^reports\/[a-f0-9]{64}$/.test(pointer.reportDirectory)) throw Error('P29-invalid-old-report-pointer');
    const reportDir = resolve(directory, pointer.reportDirectory), manifestFile = resolve(reportDir, 'output-manifest.json');
    if (sha(readFileSync(manifestFile)) !== pointer.manifestSHA256) throw Error('P29-old-report-manifest-mismatch');
    const manifest = read(manifestFile);
    if (manifest.physicalContextHash !== contextHash) throw Error('P29-old-report-context-mismatch');
    for (const [f, hash] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(reportDir, f))) !== hash) throw Error('P29-old-report-file-mismatch');
    for (const [f, hash] of Object.entries(manifest.resultEnvelopes)) if (sha(readFileSync(resolve(directory, f))) !== hash) throw Error('P29-old-result-reference-mismatch');
    const report = read(resolve(reportDir, 'quality-report.json'));
    if (report.completed !== 30 || report.notRun !== 90 || report.executionErrors !== 0) throw Error('P29-old-first30-not-complete');
}
export async function loadRemainingInputs() {
    const base = await loadExecutionInputs();
    if (base.physicalContextHash !== P28_HASH) throw Error('P29-frozen-P28-runtime-changed');
    const oldContext = read(resolve(base.output, 'context-manifest.json'));
    if (sha(JSON.stringify(oldContext)) !== P28_HASH || JSON.stringify(oldContext) !== JSON.stringify(base.context)) throw Error('P29-old-context-mismatch');
    verifyOldReport(base.output, P28_HASH);
    const oldLedger = new DurablePhysicalLedger({ directory: resolve(base.output, 'ledger'), contextHash: P28_HASH, candidateIds: base.context.candidateIds,
        validateRecord: cachedRecordValidator(base.batch, base), verifyOnly: true, purpose: 'real-Rapier-first-fixed30-of-P27-only' });
    const oldProjection = oldLedger.recover().projection;
    if (JSON.stringify(oldProjection.counts) !== JSON.stringify({ completed: 30, 'not-run': 90 })) throw Error('P29-old-ledger-contaminated');
    const oldRecords = base.batch.map(r => oldLedger.result(r.candidate.candidateId)), remaining = base.rows.slice(30);
    for (let b = 1; b <= 3; b++) {
        const batch = remaining.filter(r => r.batchIndex === b);
        if (batch.length !== 30 || batch.filter(r => r.geometryAudit.intermediateTransfer).length !== 3
            || ['no-reuse', 'single-reuse', 'multiple-reuse'].some(s => batch.filter(r => r.stratum === s).length !== 10)) throw Error('P29-batch-balance-changed');
    }
    const oldArtifactHashes = treeHashes(base.output);
    // Shared simulation identity excludes authorization, not physical inputs. Each raw record
    // still retains its ORIGINAL full runtime context; nothing is relabelled or copied.
    const commonSimulationContext = { frozenCandidatesSHA256: base.context.frozenCandidatesSHA256, physics: base.context.physics,
        assetHashes: base.context.assetHashes, basinSHA256: base.context.basinSHA256,
        unchangedP28SimulationSources: base.context.sourceHashes, runtime: base.context.runtime };
    const context = { version: VERSION, planningContextHash: base.context.planningContextHash, rootSeed: 20261019,
        frozenCandidatesSHA256: base.context.frozenCandidatesSHA256, frozenPlanSHA256: base.context.frozenPlanSHA256,
        commonSimulationContext, commonSimulationContextHash: sha(json(commonSimulationContext)),
        preservedFirst30ContextHash: P28_HASH, preservedFirst30ArtifactHashes: oldArtifactHashes, sourceHashes: sourceHashes(),
        candidateIds: base.context.candidateIds, authorizedNewCandidateIds: remaining.map(r => r.candidate.candidateId),
        maxNewTrialsTotal: 90, maxNewTrialsPerInvocation: 30, batchOrder: [1, 2, 3],
        oldRecordsReferencedNotRewritten: true, splitCreated: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-balanced-batch-complete/p29-v1', physicalContextHash.slice(0, 16));
    const assertUnchanged = () => {
        base.assertUnchanged();
        if (JSON.stringify(treeHashes(base.output)) !== JSON.stringify(oldArtifactHashes)) throw Error('P29-preserved-first30-files-changed');
        for (const [f, hash] of Object.entries(context.sourceHashes)) if (sha(readFileSync(resolve(root, f))) !== hash) throw Error('P29-source-changed: ' + f);
    };
    return { ...base, oldOutput: base.output, oldRecords, oldProjection, remaining, context, physicalContextHash, output, assertUnchanged };
}
export function selectNextBatch(remaining, projection) {
    if (projection.rows.some(r => r.runStatus === 'interrupted-unresolved')) throw Error('P29-unresolved-attempt-no-automatic-rerun');
    if (projection.rows.some(r => r.runStatus === 'execution-error')) throw Error('P29-execution-error-stop-for-diagnosis');
    const statuses = new Map(projection.rows.map(r => [r.candidateId, r.runStatus]));
    const first = remaining.find(r => statuses.get(r.candidate.candidateId) !== 'completed');
    if (!first) return [];
    if (projection.rows.length !== remaining.length || remaining.some(r => !statuses.has(r.candidate.candidateId))) throw Error('P29-projection-identity-mismatch');
    if (remaining.some(r => r.batchIndex > first.batchIndex && statuses.get(r.candidate.candidateId) === 'completed')) throw Error('P29-later-batch-executed-out-of-order');
    return remaining.filter(r => r.batchIndex === first.batchIndex && statuses.get(r.candidate.candidateId) === 'not-run');
}
const distribution = values => values.reduce((m, value) => (m[value] = (m[value] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length } : { count: 0, min: null, max: null, mean: null };
export function summarizeComplete(rows, entries, commonSimulationContextHash) {
    if (entries.length !== rows.length || new Set(entries.map(e => e.candidateId)).size !== rows.length
        || entries.some((e, i) => e.candidateId !== rows[i].candidate.candidateId)) throw Error('P29-aggregate-identity-mismatch');
    const completed = entries.filter(e => e.record?.runStatus === 'completed'), successes = completed.filter(e => e.record.evaluation.captured);
    const byId = new Map(entries.map(e => [e.candidateId, e]));
    const grouped = key => [...new Set(rows.map(key))].sort((a, b) => typeof a === 'number' ? a - b : a < b ? -1 : 1).map(value => {
        const selected = rows.filter(r => key(r) === value).map(r => byId.get(r.candidate.candidateId));
        const valid = selected.filter(e => e.record?.runStatus === 'completed'), captured = valid.filter(e => e.record.evaluation.captured).length;
        return { value, planned: selected.length, completed: valid.length, captured, captureRate: valid.length ? captured / valid.length : null,
            terminations: distribution(valid.map(e => e.record.termination)) };
    });
    const statuses = distribution(entries.map(e => e.runStatus));
    return { version: VERSION, commonSimulationContextHash, totalFrozenCandidates: rows.length, completed: completed.length,
        preservedFirst30: entries.slice(0, 30).filter(e => e.record?.runStatus === 'completed').length,
        newCompleted: entries.slice(30).filter(e => e.record?.runStatus === 'completed').length,
        notRun: statuses['not-run'] ?? 0, executionErrors: statuses['execution-error'] ?? 0, interruptedUnresolved: statuses['interrupted-unresolved'] ?? 0,
        physicalComplete: completed.length === 120, captured: successes.length, captureRate: completed.length ? successes.length / completed.length : null,
        terminations: distribution(completed.map(e => e.record.termination)),
        effectiveMotionTime: stats(completed.map(e => e.record.evaluation.effectiveMotionTime)),
        successfulEffectiveMotionTime: stats(successes.map(e => e.record.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(completed.map(e => e.record.evaluation.trajectoryLength)),
        successfulTrajectoryLength: stats(successes.map(e => e.record.evaluation.trajectoryLength)),
        labelCounts: { captureWithinHorizon: completed.length, successfulEffectiveMotionTime: successes.length,
            observedEffectiveMotionTime: completed.length, censoredTimeouts: completed.filter(e => e.record.evaluation.effectiveMotionTimeCensored).length },
        byBatch: grouped(r => r.batchIndex), byStratum: grouped(r => r.stratum), byFunctionalEntities: grouped(r => r.geometryAudit.functionalEntities),
        byRouteFamily: grouped(r => r.candidate.routeFamilyId),
        actualReuseCounts: distribution(completed.map(e => e.record.evaluation.actualReusedEntities.length)),
        intermediateTransfers: { planned: rows.filter(r => r.geometryAudit.intermediateTransfer).length,
            completed: completed.filter(e => e.record.evaluation.intermediateTransfer).length,
            witnessedCrossBaseLayer: completed.filter(e => e.record.evaluation.betweenEntityBaseLayerTransitionCompleted).length,
            captured: successes.filter(e => e.record.evaluation.intermediateTransfer).length },
        trajectoryPoints: completed.reduce((n, e) => n + e.record.trajectory.length, 0),
        failures: completed.filter(e => !e.record.evaluation.captured).map(e => ({ candidateId: e.candidateId, physicalContextHash: e.physicalContextHash,
            termination: e.record.termination, firstUncompletedVisit: e.record.evaluation.firstUncompletedVisit,
            failureSequenceIndex: e.record.evaluation.failureSequenceIndex, lastSample: e.record.evaluation.lastSample })),
        conservativeRouteFamilies: new Set(rows.map(r => r.candidate.routeFamilyId)).size,
        gates: { all120Complete: completed.length === 120, uniqueCandidateIdsAndExactCorrespondence: true, sourceContextsRetained: true,
            commonPhysicsAssetsAndObserversUnchanged: true, oldResultsUnchanged: true, noNaNOrInfinity: true, fullTrajectoryReplayValidated: true,
            allGeometryReleaseGatesRevalidated: true, noDataSplitCreated: true, sealedGnnTestsNotOpened: true },
        splitCreated: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false,
        limitations: ['Development candidates include closely related variants; capture rate is not GNN accuracy or an independent-test estimate.',
            'Per-record runtime contexts differ for authorization scope; common simulation inputs are checked separately, not by rewriting old hashes.',
            'Uniform friction/gravity remain uncalibrated assumptions; timeout observations are censored, not successful completion times.'] };
}
export function buildEntries(state, ledger, projection) {
    const statuses = new Map(projection.rows.map(r => [r.candidateId, r]));
    return state.rows.map((row, i) => {
        const id = row.candidate.candidateId, old = i < 30;
        const status = old ? { runStatus: 'completed' } : statuses.get(id);
        if (!status) throw Error('P29-missing-status');
        const record = old ? state.oldRecords[i] : ['completed', 'execution-error'].includes(status.runStatus) ? ledger.result(id) : null;
        const envelope = record ? resolve(old ? state.oldOutput : state.output, 'ledger/results', id + '.json') : null;
        return { candidateId: id, runStatus: status.runStatus, physicalContextHash: old ? P28_HASH : state.physicalContextHash,
            record, sourceEnvelope: envelope ? relative(root, envelope).replaceAll('\\', '/') : null,
            sourceEnvelopeSHA256: envelope ? sha(readFileSync(envelope)) : null };
    });
}
function publishReport(state, ledger, projection, verifyOnly) {
    const entries = buildEntries(state, ledger, projection), report = summarizeComplete(state.rows, entries, state.context.commonSimulationContextHash);
    const index = entries.map((e, i) => { const row = state.rows[i]; return { candidateId: e.candidateId, physicalContextHash: e.physicalContextHash,
        commonSimulationContextHash: state.context.commonSimulationContextHash, sourceEnvelope: e.sourceEnvelope, sourceEnvelopeSHA256: e.sourceEnvelopeSHA256,
        runIndex: row.runIndex, batchIndex: row.batchIndex, stratum: row.stratum, taskId: row.candidate.taskId, taskFamilyId: row.candidate.taskFamilyId,
        routeFamilyId: row.candidate.routeFamilyId, routeLineageId: row.candidate.routeLineageId, geometryAudit: row.geometryAudit, runStatus: e.runStatus,
        captureLabel: e.record?.evaluation?.captureLabel ?? null, labelMask: e.record?.evaluation?.labelMask ?? false,
        evaluation: e.record?.evaluation ?? null, executionError: e.record?.executionError ?? null, trainingEligible: false, formalTrainingEligible: false }; });
    const files = { 'quality-report.json': json(report), 'candidate-index.jsonl': index.map(json).join(''), 'failure-report.json': json(report.failures) };
    const manifest = { physicalContextHash: state.physicalContextHash, commonSimulationContextHash: state.context.commonSimulationContextHash,
        files: Object.fromEntries(Object.entries(files).map(([f, text]) => [f, sha(text)])),
        sourceEnvelopes: Object.fromEntries(entries.filter(e => e.record).map(e => [e.sourceEnvelope, e.sourceEnvelopeSHA256])) };
    const hash = sha(json(manifest)), directory = resolve(state.output, 'reports', hash);
    if (!verifyOnly) mkdirSync(directory, { recursive: true });
    for (const [f, text] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(directory, f), text, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'reports/' + hash, manifestSHA256: hash });
    const target = resolve(state.output, 'latest-report.json');
    if (verifyOnly) { if (readFileSync(target, 'utf8') !== pointer) throw Error('P29-report-rebuild-required'); }
    else if (!existsSync(target) || readFileSync(target, 'utf8') !== pointer) {
        const temp = target + '.' + randomUUID() + '.next'; writeFileSync(temp, pointer, { flag: 'wx' }); renameSync(temp, target);
    }
    return { report, reportDirectory: directory };
}
export async function runRemainingBatch({ mode = 'prepare-only', maxNew = 30, log = console.log, ...unsupported } = {}) {
    if (!['prepare-only', 'run-next-batch', 'verify-only'].includes(mode) || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 30
        || typeof log !== 'function' || Object.keys(unsupported).length) throw Error('P29-invalid-options');
    const state = await loadRemainingInputs(), verifyOnly = mode === 'verify-only', { output, context, physicalContextHash } = state;
    if (mode === 'run-next-batch' && !existsSync(resolve(output, 'freeze-record.json'))) throw Error('P29-prepare-before-run');
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    immutable(resolve(output, 'context-manifest.json'), json(context), verifyOnly);
    immutable(resolve(output, 'freeze-record.json'), json({ physicalContextHash, commonSimulationContextHash: context.commonSimulationContextHash,
        authorizedNewCandidateIds: context.authorizedNewCandidateIds, preservedFirst30ContextHash: P28_HASH, frozenBeforeNewLabels: true,
        maxNewTrialsTotal: 90, maxNewTrialsPerInvocation: 30, trainingEligible: false, formalTrainingEligible: false }), verifyOnly);
    const validate = cachedRecordValidator(state.remaining, state);
    const ledger = new DurablePhysicalLedger({ directory: resolve(output, 'ledger'), contextHash: physicalContextHash,
        candidateIds: context.authorizedNewCandidateIds, validateRecord: validate, purpose: PURPOSE, verifyOnly });
    const recovered = ledger.recover(), selected = selectNextBatch(state.remaining, recovered.projection);
    let executedThisRun = 0;
    if (mode === 'run-next-batch') for (const row of selected.slice(0, maxNew)) {
        const id = row.candidate.candidateId; state.assertUnchanged(); validateBatchCandidate(row, state);
        const attempt = ledger.claim(id); if (attempt.status !== 'claimed') throw Error('P29-exclusive-claim-required');
        log('Rapier ' + (row.runIndex + 1) + '/120 batch=' + (row.batchIndex + 1) + ' ' + id + ' ' + row.stratum + ' entities=' + row.geometryAudit.functionalEntities);
        let record;
        try { record = await runBalancedTrial(row.candidate, state); }
        catch (error) { record = { candidateId: id, physicalContextHash, trialIndex: 0, runStatus: 'execution-error', executionError: error.stack ?? String(error),
            trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        try { validate(record, id); } catch (error) {
            writeFileSync(resolve(output, id + '-unvalidated-' + randomUUID() + '.json'), json({ record, validationError: error.stack ?? String(error) }), { flag: 'wx' }); throw error;
        }
        const projection = ledger.commit(id, record, attempt.claim); executedThisRun++;
        const saved = publishReport(state, ledger, projection, false).report;
        log('saved ' + saved.completed + '/120 captured=' + saved.captured + ' not-run=' + saved.notRun + ' result=' + (record.termination ?? record.runStatus));
        if (record.runStatus === 'execution-error') throw Error('P29-execution-error-preserved-stop-for-diagnosis');
    }
    state.assertUnchanged(); const result = publishReport(state, ledger, ledger.projection(), verifyOnly);
    return { output, physicalContextHash, executedThisRun, reusedFirst30: 30,
        reusedNewRecords: recovered.projection.counts.completed ?? 0, recoveredStagedRecords: recovered.recovered, ...result };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const args = process.argv.slice(2), mode = args[0]?.slice(2);
        if (!['--prepare-only', '--run-next-batch', '--verify-only'].includes(args[0]) || ![1, 3].includes(args.length)
            || (args.length === 3 && (args[1] !== '--max-new' || mode !== 'run-next-batch' || !/^\d+$/.test(args[2])))) throw Error('usage: node scripts/run-remaining-balanced-physical.mjs --prepare-only|--run-next-batch [--max-new 1..30]|--verify-only');
        const result = await runRemainingBatch({ mode, maxNew: args.length === 3 ? Number(args[2]) : 30 });
        console.log(JSON.stringify({ ...result, report: { ...result.report, failures: result.report.failures.map(f => ({ ...f, lastSample: { time: f.lastSample.time, speed: f.lastSample.speed, contacts: f.lastSample.contacts } })) } }, null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
