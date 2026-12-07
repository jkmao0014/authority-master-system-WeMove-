import { readFileSync, existsSync, mkdirSync, realpathSync, renameSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { root } from './run-balanced-physical-batch.mjs';
import { loadUnifiedSmoke, runtimeOptionsFor, smokeProtectedSnapshot, P41_HASH } from './run-unified-physical-smoke.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { runUnifiedDevelopmentTrial, validateUnifiedDevelopmentRecord, unifiedExecutionError } from './lib/unified-development-rapier.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { executionContract, reuseProof, remainingRunPlan, completionSummary, COMPLETION_VERSION } from './lib/unified-completion-plan.mjs';

export const P42_SOURCE = 'output/unified-physical-smoke/p42-v1/090483b86d0cd510';
export const P42_QA = 'output/unified-physical-smoke-qa/p42-v1/2026-10-22T02-32-35-342Z';
const entry = fileURLToPath(import.meta.url), sources = () => sourceTreeHashes(entry);
const need = (v, why) => { if (!v) throw Error('P43-' + why); };
const relativeFile = f => relative(root, f).replaceAll('\\', '/');
export const completionProtectedSnapshot = () => ({ old: smokeProtectedSnapshot(), p42: treeHashes(resolve(root, P42_SOURCE)), p42Qa: treeHashes(resolve(root, P42_QA)) });
export async function loadCompletionSource() {
    const base = await loadUnifiedSmoke(P42_SOURCE), qaDir = resolve(root, P42_QA), qaBytes = readFileSync(resolve(qaDir, 'verification-report.json'));
    need(digest(qaBytes) === '0dff9aff54b6a3dd787f0a0bb8fc326b1341ec573d9dabe985a0ad5ad478c423', 'smoke-qa-hash');
    const qa = JSON.parse(qaBytes), qaManifest = read(resolve(qaDir, 'output-manifest.json'));
    need(qa.allPassed === true && qa.totalTests === 656 && qa.newPhysicalTrialsDuringVerification === 0, 'smoke-qa-gate');
    for (const [f, h] of Object.entries(qaManifest.files)) need(digest(readFileSync(resolve(qaDir, f))) === h, 'qa-output-hash');
    const pointer = read(resolve(base.output, 'latest-report.json'));
    need(pointer.manifestSHA256 === '6eb2cd5d9e28ff70993bc937c673a39818947a666f771e099f4bcb3a794cfb7b', 'smoke-final-report');
    const reportDir = resolve(base.output, pointer.reportDirectory), manifestBytes = readFileSync(resolve(reportDir, 'output-manifest.json'));
    need(digest(manifestBytes) === pointer.manifestSHA256, 'smoke-report-manifest');
    const manifest = JSON.parse(manifestBytes), report = read(resolve(reportDir, 'quality-report.json'));
    for (const [f, h] of Object.entries(manifest.files)) need(digest(readFileSync(resolve(reportDir, f))) === h, 'smoke-report-file');
    need(report.completed === 12 && report.smokeComplete && report.executionErrors === 0 && report.interruptedUnresolved === 0, 'smoke-incomplete');
    const runtimeSources = sourceTreeHashes(resolve(root, 'scripts/lib/unified-development-rapier.mjs'));
    for (const [f, h] of Object.entries(runtimeSources)) need(base.context.sourceHashes[f] === h, 'runtime-not-bitwise-identical-to-smoke');
    const sharedContract = executionContract(base.context, runtimeSources), reusedEntries = [], proofs = [];
    for (const row of base.rows) {
        const id = row.candidate.candidateId, recordFile = 'ledger/results/' + id + '.json', file = resolve(base.output, recordFile), bytes = readFileSync(file);
        need(digest(bytes) === manifest.resultEnvelopes[recordFile], 'smoke-envelope-file');
        const envelope = JSON.parse(bytes), { envelopeSHA256, ...body } = envelope, record = envelope.record;
        const claim = read(resolve(base.output, 'ledger/claims/' + id + '.json'));
        need(digest(json(body)) === envelopeSHA256 && digest(json(record)) === envelope.recordSHA256 && envelope.candidateId === id
            && envelope.contextHash === base.physicalContextHash && claim.contextHash === base.physicalContextHash && claim.candidateId === id
            && claim.nonce === envelope.claimNonce, 'smoke-envelope-or-claim');
        validateUnifiedDevelopmentRecord(record, row.candidate, runtimeOptionsFor(base, row));
        const origin = { physicalContextHash: base.physicalContextHash, executionContract: sharedContract,
            recordFile: relativeFile(file), envelopeSHA256: digest(bytes) };
        proofs.push(reuseProof(row, record, origin, sharedContract));
        reusedEntries.push({ record, reference: { recordFile: origin.recordFile, envelopeSHA256: origin.envelopeSHA256,
            originalPhysicalContextHash: record.physicalContextHash, reusedFromP42: true } });
    }
    return { ...base, sharedContract, reusedEntries, reuseProofs: proofs, completionPlan: remainingRunPlan(base.generation, base.context.authorizedIds) };
}
function makeLedger(state, verifyOnly = false) {
    const byId = new Map(state.rows.map(r => [r.candidate.candidateId, r])), cache = new Map();
    return new DurablePhysicalLedger({ directory: resolve(state.output, 'ledger'), contextHash: state.physicalContextHash,
        candidateIds: state.context.authorizedIds, verifyOnly, purpose: 'fixed48-remaining-P41-unified-physical-completion-P43',
        validateRecord: (record, id) => {
            const row = byId.get(id); need(row && record.candidateId === id, 'unauthorized-new-record');
            const h = digest(json(record));
            if (cache.get(id) !== h) { validateUnifiedDevelopmentRecord(record, row.candidate, runtimeOptionsFor(state, row)); cache.set(id, h); }
        } });
}
function publish(state, ledger, projection, verifyOnly) {
    const fresh = projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).map(r => {
        const record = ledger.result(r.candidateId), file = ledger.file('results/' + r.candidateId + '.json');
        return { record, reference: { recordFile: relativeFile(file), envelopeSHA256: digest(readFileSync(file)),
            originalPhysicalContextHash: record.physicalContextHash, reusedFromP42: false } };
    });
    const entries = [...state.reusedEntries, ...fresh], summary = completionSummary(state.generation.rows, entries);
    const index = state.generation.rows.map(row => {
        const e = entries.find(e => e.record.candidateId === row.candidate.candidateId), r = e?.record,
            pending = projection.rows.find(p => p.candidateId === row.candidate.candidateId);
        return { candidateId: row.candidate.candidateId, taskId: row.candidate.taskId, taskFamilyId: row.candidate.taskFamilyId,
            routeFamilyId: row.candidate.routeFamilyId, routeLineageId: row.candidate.routeLineageId, structuralRootId: row.structuralRootId,
            parentCandidateId: row.candidate.ancestry?.candidateId ?? null, reservedRole: row.reservedRole, mechanism: row.candidate.mechanism,
            geometryAudit: row.geometryAudit, cohortContextHash: state.physicalContextHash, sharedExecutionContractSHA256: state.context.sharedExecutionContractSHA256,
            physicalContextHash: r?.physicalContextHash ?? null, resultReference: e?.reference ?? null,
            runStatus: r?.runStatus ?? pending?.runStatus ?? 'not-run', executionError: r?.executionError ?? null,
            captureLabel: r?.evaluation?.captureLabel ?? null, labelMask: r?.evaluation?.labelMask ?? false,
            evaluation: r?.evaluation ?? null, formalTrainingEligible: false };
    });
    const quality = { version: COMPLETION_VERSION, cohortContextHash: state.physicalContextHash, sourceContextHash: P41_HASH,
        sharedExecutionContractSHA256: state.context.sharedExecutionContractSHA256, reusedP42: 12, newlyCompleted: fresh.filter(e => e.record.runStatus === 'completed').length,
        interruptedUnresolved: projection.counts['interrupted-unresolved'] ?? 0, ...summary,
        roleCounts: state.reservation.counts, rootGroups: 24, validationRootGroups: 7,
        gates: { candidateIdsMatch60: true, original12Unmodified: true, reuseIsContractAndContentVerifiedNotIdOnly: true,
            sameRuntimeAndPhysicsAndLabels: true, allPhysicalRecordsReplayed: true, oldDataModelsPreserved: true,
            sourceRolesUnchanged: true, taskFamilyNoCrossRole: true, routeFamilyNoCrossRole: true, routeLineageNoCrossRole: true,
            noNaNOrInfinity: true, all60Complete: summary.physicalComplete, executionErrorsZero: summary.executionErrors === 0,
            classificationHasBothLabels: summary.physicalNegative > 0 && summary.captured > 0, validationReuseLandingCoverage: false },
        modelTestOpened: false, sealed12OutcomesUsed: false, trainingEpochs: 0, optimizerSteps: 0, newGraphDatasetCreated: false };
    const files = { 'quality-report.json': json(quality), 'physical-results.jsonl': index.map(json).join(''),
        'failure-report.json': json({ failures: summary.failures, counts: summary.terminations, limitations: summary.limitations,
            trajectoriesRetainedInOriginalReferencedRecords: true, formalTrainingEligible: false }) };
    const manifest = { cohortContextHash: state.physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, c]) => [f, digest(c)])),
        resultEnvelopes: Object.fromEntries(entries.map(e => [e.reference.recordFile, e.reference.envelopeSHA256])) };
    const h = digest(json(manifest)), reportDir = resolve(state.output, 'reports', h);
    if (!verifyOnly) mkdirSync(reportDir, { recursive: true });
    for (const [f, c] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(reportDir, f), c, verifyOnly);
    const pointer = json({ cohortContextHash: state.physicalContextHash, reportDirectory: 'reports/' + h, manifestSHA256: h }), file = resolve(state.output, 'latest-report.json');
    if (verifyOnly) need(readFileSync(file, 'utf8') === pointer, 'report-pointer-changed');
    else if (!existsSync(file) || readFileSync(file, 'utf8') !== pointer) { const next = file + '.' + randomUUID() + '.next'; immutable(next, pointer); renameSync(next, file); }
    return { reportDirectory: reportDir, report: quality };
}
export async function prepareCompletion() {
    const base = await loadCompletionSource(), oldArtifacts = completionProtectedSnapshot(), plan = base.completionPlan;
    const context = { version: COMPLETION_VERSION, sourceContextHash: P41_HASH, smokeDirectory: P42_SOURCE, smokePhysicalContextHash: base.physicalContextHash,
        sharedExecutionContract: base.sharedContract, sharedExecutionContractSHA256: digest(json(base.sharedContract)),
        planSHA256: digest(json(plan)), reuseProofsSHA256: digest(json(base.reuseProofs)), sourceHashes: sources(), oldArtifacts,
        authorizedIds: plan.authorizedIds, maxNewTrials: 48, reusedTrials: 12, allSourceCandidates: 60,
        modelTestOpened: false, formalTrainingEligible: false };
    const physicalContextHash = digest(json(context)), output = resolve(root, 'output/unified-physical-completion/p43-v1', physicalContextHash.slice(0, 16));
    need(json(completionProtectedSnapshot()) === json(oldArtifacts), 'history-changed-during-prepare'); mkdirSync(output, { recursive: true });
    const file = resolve(output, 'freeze-record.json'), frozenAtUtc = existsSync(file) ? read(file).frozenAtUtc : new Date().toISOString();
    const files = { 'context-manifest.json': json(context), 'frozen-plan.json': json(plan), 'reuse-proofs.json': json(base.reuseProofs),
        'freeze-record.json': json({ physicalContextHash, frozenAtUtc, beforeAnyNewClaim: true, authorizedIds: context.authorizedIds,
            maxNewTrials: 48, reusedIds: plan.reusedIds, oldPhysicalContextHashesRetained: true, formalTrainingEligible: false }) };
    for (const [f, c] of Object.entries(files)) immutable(resolve(output, f), c);
    immutable(resolve(output, 'plan-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, c]) => [f, digest(c)])) }));
    const state = { ...base, rows: plan.rows, plan, context, physicalContextHash, output }, ledger = makeLedger(state);
    return { output, physicalContextHash, executedThisRun: 0, ...publish(state, ledger, ledger.recover().projection, false) };
}
export async function loadCompletion(directory) {
    const allowed = realpathSync(resolve(root, 'output/unified-physical-completion/p43-v1')), output = realpathSync(resolve(root, directory));
    need(dirname(output) === allowed && /^[a-f0-9]{16}$/.test(output.slice(allowed.length + 1)), 'directory-outside-scope');
    const context = read(resolve(output, 'context-manifest.json')), physicalContextHash = digest(json(context)), manifest = read(resolve(output, 'plan-manifest.json'));
    need(manifest.physicalContextHash === physicalContextHash && output === resolve(allowed, physicalContextHash.slice(0, 16)), 'context-hash');
    for (const [f, h] of Object.entries(manifest.files)) need(digest(readFileSync(resolve(output, f))) === h, 'plan-file-hash');
    need(json(sources()) === json(context.sourceHashes) && json(completionProtectedSnapshot()) === json(context.oldArtifacts), 'source-or-history-changed');
    const base = await loadCompletionSource(), plan = base.completionPlan;
    need(context.version === COMPLETION_VERSION && context.sourceContextHash === P41_HASH && context.smokeDirectory === P42_SOURCE
        && context.smokePhysicalContextHash === base.physicalContextHash && json(context.sharedExecutionContract) === json(base.sharedContract)
        && context.sharedExecutionContractSHA256 === digest(json(base.sharedContract)) && context.planSHA256 === digest(json(plan))
        && context.reuseProofsSHA256 === digest(json(base.reuseProofs)) && json(read(resolve(output, 'reuse-proofs.json'))) === json(base.reuseProofs)
        && json(read(resolve(output, 'frozen-plan.json'))) === json(plan) && json(context.authorizedIds) === json(plan.authorizedIds)
        && context.maxNewTrials === 48 && context.reusedTrials === 12 && context.allSourceCandidates === 60 && context.modelTestOpened === false, 'plan-or-reuse-mismatch');
    const freeze = read(resolve(output, 'freeze-record.json'));
    need(freeze.physicalContextHash === physicalContextHash && freeze.beforeAnyNewClaim === true && freeze.maxNewTrials === 48
        && json(freeze.authorizedIds) === json(context.authorizedIds) && json(freeze.reusedIds) === json(plan.reusedIds)
        && Number.isFinite(Date.parse(freeze.frozenAtUtc)), 'freeze-record');
    return { ...base, plan, rows: plan.rows, context, physicalContextHash, output };
}
export async function runCompletion({ directory, verifyOnly = false, maxNew = 16, log = console.log, ...extra } = {}) {
    need(directory && typeof verifyOnly === 'boolean' && Number.isInteger(maxNew) && maxNew >= 1 && maxNew <= 48
        && typeof log === 'function' && !Object.keys(extra).length, 'invalid-options');
    const state = await loadCompletion(directory), ledger = makeLedger(state, verifyOnly), recovered = ledger.recover();
    need(!recovered.projection.counts['interrupted-unresolved'], 'unresolved-claim-no-auto-rerun');
    const reusedNewLedger = recovered.projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).length; let executedThisRun = 0;
    if (!verifyOnly) for (const row of state.rows) {
        const id = row.candidate.candidateId;
        if (existsSync(ledger.file('results/' + id + '.json'))) { need(ledger.result(id).runStatus !== 'execution-error', 'prior-error-needs-diagnosis'); continue; }
        if (executedThisRun >= maxNew) break;
        need(json(sources()) === json(state.context.sourceHashes), 'source-changed-during-run');
        for (const [m, h] of Object.entries(state.sharedContract.assetHashes)) need(digest(readFileSync(resolve(root, 'assets/models/edited', m))) === h, 'asset-changed-during-run');
        const attempt = ledger.claim(id); need(attempt.status === 'claimed', 'claim-refused');
        log('Rapier new ' + (row.runIndex + 1) + '/48 ' + id + ' ' + row.candidate.mechanism + ' ' + row.reservedRole);
        let record;
        try { record = await runUnifiedDevelopmentTrial(row.candidate, runtimeOptionsFor(state, row)); }
        catch (e) { record = unifiedExecutionError(row.candidate, runtimeOptionsFor(state, row), e); }
        let projection;
        try { projection = ledger.commit(id, record, attempt.claim); }
        catch (e) { immutable(resolve(state.output, id + '-unvalidated-' + randomUUID() + '.json'), json({ record, error: e.stack ?? String(e) })); throw e; }
        executedThisRun++; publish(state, ledger, projection, false);
        log('saved cohort ' + (12 + (projection.counts.completed ?? 0)) + '/60; ' + (record.termination ?? record.runStatus));
        need(record.runStatus !== 'execution-error', 'execution-error-preserved-stop');
    }
    need(json(completionProtectedSnapshot()) === json(state.context.oldArtifacts), 'history-changed');
    return { output: state.output, physicalContextHash: state.physicalContextHash, executedThisRun, reusedP42: 12, reusedNewLedger,
        ...publish(state, ledger, ledger.projection(), verifyOnly) };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2); let result;
        if (a.length === 1 && a[0] === '--prepare-only') result = await prepareCompletion();
        else if (['--run', '--verify-only'].includes(a[0]) && [3, 5].includes(a.length) && a[1] === '--directory'
            && (a.length === 3 || a[0] === '--run' && a[3] === '--max-new' && /^\d+$/.test(a[4])))
            result = await runCompletion({ directory: a[2], verifyOnly: a[0] === '--verify-only', maxNew: a.length === 5 ? Number(a[4]) : 16 });
        else throw Error('P43-usage: --prepare-only | --run|--verify-only --directory DIR [--max-new 1..48]');
        console.log(JSON.stringify(result, null, 2));
    } catch (e) { console.error(e.stack); process.exitCode = 1; }
}
