import { readFileSync, writeFileSync, existsSync, mkdirSync, renameSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { loadBalancedBatchInputs, verifyBalancedBatchManifest } from './prepare-multilayer-balanced-batch.mjs';
import { validateBatchCandidate } from './lib/multilayer-batch-candidates.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { runBalancedTrial, cachedRecordValidator } from './lib/balanced-batch-rapier.mjs';
import { initializeChannelRapier } from './lib/physical-channel-rapier.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

export const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const P27_DIRECTORY = 'output/physical-balanced-batch/p27-v1/364d40d063423931';
export const P27_MANIFEST_SHA256 = '42d8aa4b398ba938ea3f6c986b50c157932b73eaccc6bd9b9ff1a608648cb14b';
const sha = b => createHash('sha256').update(b).digest('hex'), json = v => JSON.stringify(v) + '\n';
const read = f => JSON.parse(readFileSync(f));
function immutable(file, content, verifyOnly) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P28-immutable-mismatch: ' + file); }
    else if (verifyOnly) throw Error('P28-missing-frozen-file: ' + file); else writeFileSync(file, content, { flag: 'wx' });
}
function sourceHashes() {
    const seen = new Map(); function visit(file) {
        if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(js|mjs)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(fileURLToPath(import.meta.url));
    return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
}
export function validateFrozenScope(rows, runPlan) {
    const ids = rows.map(r => r.candidate.candidateId);
    if (rows.length !== 120 || new Set(ids).size !== 120 || rows.some((r, i) => r.runIndex !== i || r.batchIndex !== Math.floor(i / 30))
        || JSON.stringify(runPlan.batches.flatMap(b => b.candidateIds)) !== JSON.stringify(ids)) throw Error('P28-frozen-order-mismatch');
    const batch = rows.slice(0, 30);
    if (batch.filter(r => r.geometryAudit.intermediateTransfer).length !== 3
        || ['no-reuse', 'single-reuse', 'multiple-reuse'].some(s => batch.filter(r => r.stratum === s).length !== 10)) throw Error('P28-first-batch-not-balanced');
    return batch;
}
export async function loadExecutionInputs() {
    const directory = resolve(root, P27_DIRECTORY);
    if (sha(readFileSync(resolve(directory, 'output-manifest.json'))) !== P27_MANIFEST_SHA256) throw Error('P28-P27-frozen-manifest-changed');
    const manifest = verifyBalancedBatchManifest(directory), prior = read(resolve(directory, 'context-manifest.json'));
    const args = await loadBalancedBatchInputs();
    // Initialize the engine API for version checking during read-only replay. No world or trial is created.
    await initializeChannelRapier();
    if (JSON.stringify(args.inputs) !== JSON.stringify(prior.inputManifestHashes) || JSON.stringify(GENERAL_PHYSICS) !== JSON.stringify(prior.physicsForFutureRuns)) throw Error('P28-old-input-or-physics-changed');
    for (const [file, hash] of Object.entries(prior.sourceHashes)) if (sha(readFileSync(resolve(root, file))) !== hash) throw Error('P28-P27-source-changed: ' + file);
    const rows = read(resolve(directory, 'frozen-candidates.json')).candidates, plan = read(resolve(directory, 'run-plan.json'));
    const batch = validateFrozenScope(rows, plan);
    for (const row of rows) validateBatchCandidate(row, args);
    const assets = Object.fromEntries([...new Set(rows.flatMap(r => r.candidate.graph.entities.map(e => 'assets/models/edited/' + e.modelName)))].sort()
        .map(f => [f, sha(readFileSync(resolve(root, f)))]));
    const context = { version: 'balanced-real-rapier-first30-p28-v1', planningContextHash: manifest.planningContextHash,
        planningManifestSHA256: P27_MANIFEST_SHA256, frozenCandidatesSHA256: manifest.files['frozen-candidates.json'],
        frozenPlanSHA256: manifest.files['run-plan.json'], priorInputManifestHashes: args.inputs, sourceHashes: sourceHashes(), assetHashes: assets,
        basinSHA256: sha(json(args.basinEvidence)), physics: GENERAL_PHYSICS, runtime: { node: process.version, platform: process.platform, arch: process.arch },
        candidateIds: rows.map(r => r.candidate.candidateId), authorizedIds: batch.map(r => r.candidate.candidateId), maxAuthorizedNewTrials: 30,
        order: 'unchanged-P27-runIndex-first30', historicalLabelsCopied: 0, gnnInvoked: false, splitCreated: false,
        trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = sha(JSON.stringify(context));
    const output = resolve(root, 'output/physical-balanced-batch-run/p28-v1', physicalContextHash.slice(0, 16));
    const assertUnchanged = () => {
        verifyBalancedBatchManifest(directory);
        if (sha(readFileSync(resolve(directory, 'output-manifest.json'))) !== P27_MANIFEST_SHA256) throw Error('P28-planning-manifest-changed-during-run');
        for (const [f, h] of Object.entries({ ...context.sourceHashes, ...context.assetHashes })) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P28-runtime-input-changed: ' + f);
    };
    assertUnchanged(); return { ...args, rows, batch, context, output, physicalContextHash, assertUnchanged };
}
const distribution = rows => rows.reduce((m, k) => (m[k] = (m[k] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length } : { count: 0, min: null, max: null, mean: null };
export function summarizeBatch(rows, projection, records, physicalContextHash) {
    const byId = new Map(records.map(r => [r.candidateId, r])), valid = records.filter(r => r.runStatus === 'completed');
    const selected = rows.slice(0, 30), count = key => projection.counts[key] ?? 0, captured = valid.filter(r => r.evaluation.captured);
    const group = key => [...new Set(selected.map(key))].sort().map(value => {
        const entries = selected.filter(r => key(r) === value), outcomes = entries.map(r => byId.get(r.candidate.candidateId)).filter(r => r?.runStatus === 'completed');
        const success = outcomes.filter(r => r.evaluation.captured).length;
        return { value, planned: entries.length, completed: outcomes.length, captured: success, captureRate: outcomes.length ? success / outcomes.length : null };
    });
    return { version: 'balanced-real-rapier-first30-p28-v1', physicalContextHash, totalFrozenCandidates: 120, authorizedBatchSize: 30,
        recorded: records.length, completed: valid.length, captured: captured.length, captureRate: valid.length ? captured.length / valid.length : null,
        notRun: count('not-run'), executionErrors: count('execution-error'), interruptedUnresolved: count('interrupted-unresolved'),
        firstBatchComplete: selected.every(r => byId.get(r.candidate.candidateId)?.runStatus === 'completed'), physicalComplete: valid.length === 120,
        effectiveMotionTime: stats(valid.map(r => r.evaluation.effectiveMotionTime)), successfulEffectiveMotionTime: stats(captured.map(r => r.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(valid.map(r => r.evaluation.trajectoryLength)), terminations: distribution(valid.map(r => r.termination)),
        byStratum: group(r => r.stratum), byFunctionalEntities: group(r => r.geometryAudit.functionalEntities),
        byRouteFamily: group(r => r.candidate.routeFamilyId),
        intermediateTransfers: { plannedFirstBatch: selected.filter(r => r.geometryAudit.intermediateTransfer).length,
            completed: valid.filter(r => r.evaluation.intermediateTransfer).length,
            witnessedCrossBaseLayer: valid.filter(r => r.evaluation.betweenEntityBaseLayerTransitionCompleted).length },
        actualReuseCounts: distribution(valid.map(r => r.evaluation.actualReusedEntities.length)),
        failures: valid.filter(r => !r.evaluation.captured).map(r => ({ candidateId: r.candidateId, termination: r.termination,
            firstUncompletedVisit: r.evaluation.firstUncompletedVisit, failureSequenceIndex: r.evaluation.failureSequenceIndex, lastSample: r.evaluation.lastSample })),
        gates: { frozenPlanPreserved: true, realRapierOnly: true, recordsReplayValidated: true, noNaNOrInfinity: true,
            priorLabelsNotCopied: true, completedNotRerun: true, noSplitOrTestOpened: true, all120Complete: valid.length === 120 },
        gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false,
        limitations: ['Only first30 authorized: remaining90 are not-run, not physical negatives.',
            'Known structural families and their variants are not independent validation or test tasks.',
            'Uniform friction and gravity are development assumptions, not reality-calibrated measurements.'] };
}
function publishReport(state, ledger, projection, verifyOnly) {
    const records = projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).map(r => ledger.result(r.candidateId));
    const report = summarizeBatch(state.rows, projection, records, state.physicalContextHash);
    const index = projection.rows.map(r => {
        const row = state.rows.find(x => x.candidate.candidateId === r.candidateId), record = records.find(x => x.candidateId === r.candidateId);
        return { ...r, physicalContextHash: state.physicalContextHash, runIndex: row.runIndex, batchIndex: row.batchIndex, stratum: row.stratum,
            taskId: row.candidate.taskId, taskFamilyId: row.candidate.taskFamilyId, routeFamilyId: row.candidate.routeFamilyId, routeLineageId: row.candidate.routeLineageId,
            geometryAudit: row.geometryAudit, evaluation: record?.evaluation ?? null, executionError: record?.executionError ?? null,
            trainingEligible: false, formalTrainingEligible: false };
    });
    const files = { 'quality-report.json': json(report), 'candidate-index.jsonl': index.map(json).join('') };
    const manifest = { physicalContextHash: state.physicalContextHash, ledgerProjectionSHA256: sha(json(projection)),
        resultEnvelopes: Object.fromEntries(records.map(r => ['ledger/results/' + r.candidateId + '.json', sha(readFileSync(ledger.file('results/' + r.candidateId + '.json')))])),
        files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, sha(content)])) };
    const hash = sha(json(manifest)), directory = resolve(state.output, 'reports', hash);
    if (!verifyOnly) mkdirSync(directory, { recursive: true });
    for (const [f, content] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(directory, f), content, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'reports/' + hash, manifestSHA256: hash });
    const target = resolve(state.output, 'latest-report.json');
    if (verifyOnly) { if (readFileSync(target, 'utf8') !== pointer) throw Error('P28-report-rebuild-required'); }
    else if (!existsSync(target) || readFileSync(target, 'utf8') !== pointer) {
        const temp = target + '.' + randomUUID() + '.next'; writeFileSync(temp, pointer, { flag: 'wx' }); renameSync(temp, target);
    }
    return { report, reportDirectory: directory };
}
export async function runBalancedBatch({ mode = 'prepare-only', maxNew = 30, log = console.log, ...unsupported } = {}) {
    if (!['prepare-only', 'run-first-batch', 'verify-only'].includes(mode) || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 30
        || typeof log !== 'function' || Object.keys(unsupported).length) throw Error('P28-invalid-options');
    const state = await loadExecutionInputs(), verifyOnly = mode === 'verify-only', { output, context, physicalContextHash, batch } = state;
    const freeze = { physicalContextHash, authorizedCandidateIds: context.authorizedIds, frozenBeforeNewLabels: true, maxNewTrials: 30,
        remaining90Authorized: false, trainingEligible: false, formalTrainingEligible: false };
    if (mode === 'run-first-batch' && !existsSync(resolve(output, 'freeze-record.json'))) throw Error('P28-run-prepare-only-first');
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    immutable(resolve(output, 'context-manifest.json'), json(context), verifyOnly);
    immutable(resolve(output, 'freeze-record.json'), json(freeze), verifyOnly);
    const validate = cachedRecordValidator(batch, state);
    const ledger = new DurablePhysicalLedger({ directory: resolve(output, 'ledger'), contextHash: physicalContextHash,
        candidateIds: context.candidateIds, validateRecord: validate, verifyOnly, purpose: 'real-Rapier-first-fixed30-of-P27-only' });
    const recovered = ledger.recover(), reusedThisRun = recovered.projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).length;
    if (recovered.projection.rows.some(r => r.runStatus === 'interrupted-unresolved')) throw Error('P28-unresolved-attempt-manual-audit-required-no-automatic-rerun');
    let executedThisRun = 0;
    if (mode === 'run-first-batch') for (const row of batch) {
        const id = row.candidate.candidateId;
        if (existsSync(ledger.file('results/' + id + '.json'))) { ledger.result(id); continue; }
        if (executedThisRun >= maxNew) break;
        state.assertUnchanged(); validateBatchCandidate(row, state);
        const attempt = ledger.claim(id); if (attempt.status !== 'claimed') throw Error('P28-claim-not-exclusive');
        log('Rapier ' + (row.runIndex + 1) + '/30 ' + id + ' ' + row.stratum + ' entities=' + row.geometryAudit.functionalEntities);
        let record;
        try { record = await runBalancedTrial(row.candidate, state); }
        catch (error) { record = { candidateId: id, physicalContextHash, trialIndex: 0, runStatus: 'execution-error', executionError: error.stack ?? String(error),
            trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        try { validate(record, id); }
        catch (error) {
            // Retain raw evidence and the unresolved durable claim; never relabel a validation bug.
            const file = resolve(output, id + '-unvalidated-' + randomUUID() + '.json');
            writeFileSync(file, json({ record, validationError: error.stack ?? String(error) }), { flag: 'wx' }); throw error;
        }
        const projection = ledger.commit(id, record, attempt.claim); executedThisRun++;
        publishReport(state, ledger, projection, false);
        log('saved ' + (projection.counts.completed ?? 0) + '/120; ' + (record.termination ?? record.runStatus));
        if (record.runStatus === 'execution-error') throw Error('P28-execution-error-preserved-stop-for-diagnosis: ' + id);
    }
    state.assertUnchanged();
    const projection = ledger.projection(), result = publishReport(state, ledger, projection, verifyOnly);
    return { output, physicalContextHash, executedThisRun, reusedThisRun, recoveredStagedRecords: recovered.recovered, ...result };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try {
        const args = process.argv.slice(2), mode = args[0]?.slice(2);
        if (!['--prepare-only', '--run-first-batch', '--verify-only'].includes(args[0]) || ![1, 3].includes(args.length)
            || (args.length === 3 && (args[1] !== '--max-new' || mode !== 'run-first-batch' || !/^\d+$/.test(args[2])))) throw Error('usage: node scripts/run-balanced-physical-batch.mjs --prepare-only|--run-first-batch [--max-new 1..30]|--verify-only');
        console.log(JSON.stringify(await runBalancedBatch({ mode, maxNew: args.length === 3 ? Number(args[2]) : 30 }), null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
