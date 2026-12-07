import { readFileSync, existsSync, mkdirSync, realpathSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { root } from './run-balanced-physical-batch.mjs';
import { loadReturnTaskPilot, P32_PROTECTED } from './run-return-mechanism-pilot.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { generateReuseLandingCandidates, validateReuseLandingCandidate, inheritReuseLandingRoles, COMBINATION_VERSION } from './lib/reuse-landing-candidates.mjs';
import { REUSE_LANDING_VERSION, REUSE_LANDING_LABEL_VERSION, LOWER_LANDING_INTERFACE } from '../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { runReuseLandingTrial, validateReuseLandingRecord } from './lib/reuse-landing-rapier.mjs';
import { cachedRecordValidator } from './lib/balanced-batch-rapier.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { digest, json, read, immutable, sourceTreeHashes, publishPilotReport } from './lib/physical-pilot-files.mjs';

export const P32_DIRECTORY = 'output/physical-return-mechanism/p32-v1/0a42a4078e6ce43e';
export const P33_PROTECTED = [...P32_PROTECTED, P32_DIRECTORY];
const entry = fileURLToPath(import.meta.url), sources = () => sourceTreeHashes(entry);
export const combinationSnapshot = () => Object.fromEntries(P33_PROTECTED.map(dir => [dir, treeHashes(resolve(root, dir))]));
export async function loadCombinationInputs() {
    const p32 = await loadReturnTaskPilot(P32_DIRECTORY);
    if (p32.physicalContextHash !== '0a42a4078e6ce43e5268eeefda8571fe8f4b9c02810baebf868365eacda06633') throw Error('P33-parent-context');
    const pointer = read(resolve(p32.output, 'latest-report.json')), expected = '78186579adcb54e1a4a40204b8d71e8e80a37548f4583ebf6259e245f255b7d3';
    if (pointer.manifestSHA256 !== expected || pointer.reportDirectory !== 'reports/' + expected) throw Error('P33-parent-final-report');
    const dir = resolve(p32.output, pointer.reportDirectory), bytes = readFileSync(resolve(dir, 'output-manifest.json'));
    if (digest(bytes) !== expected) throw Error('P33-parent-report-hash');
    const manifest = JSON.parse(bytes);
    for (const [f, h] of Object.entries(manifest.files)) if (digest(readFileSync(resolve(dir, f))) !== h) throw Error('P33-parent-report-file');
    for (const [f, h] of Object.entries(manifest.resultEnvelopes)) if (digest(readFileSync(resolve(p32.output, f))) !== h) throw Error('P33-parent-result-file');
    return { ...p32, parentRows: p32.rows.filter(r => r.candidate.mechanism === 'straight-fed-curved-return'), parentDatasetRows: p32.rows, parentReservation: p32.reservation };
}
export function auditCombinationPlan(generation, base) {
    if (generation.version !== COMBINATION_VERSION || generation.candidates.length !== 6 || generation.selectionUsesLabels !== false
        || generation.newIndependentFamilies !== 0 || generation.formalTrainingEligible !== false) throw Error('P33-plan-scope');
    for (const row of generation.candidates) validateReuseLandingCandidate(row, base);
    return inheritReuseLandingRoles(base, generation.candidates);
}
export async function prepareCombinationPilot() {
    const base = await loadCombinationInputs(), before = combinationSnapshot(), generation = generateReuseLandingCandidates({ ...base, rows: base.parentRows });
    const reservation = auditCombinationPlan(generation, base), context = { version: COMBINATION_VERSION, generationSHA256: digest(json(generation)),
        reservationSHA256: digest(json(reservation)), oldArtifacts: before, sourceHashes: sources(), assetHashes: base.context.assetHashes,
        basinSHA256: digest(json(base.basinEvidence)), physics: GENERAL_PHYSICS, observerVersion: REUSE_LANDING_VERSION,
        labelVersion: REUSE_LANDING_LABEL_VERSION, interfaceVersion: LOWER_LANDING_INTERFACE,
        runtime: { node: process.version, platform: process.platform, arch: process.arch }, authorizedIds: generation.candidates.map(r => r.candidate.candidateId),
        maxNewTrials: 6, trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = digest(JSON.stringify(context)), output = resolve(root, 'output/physical-reuse-landing/p33-v1', physicalContextHash.slice(0, 16));
    if (JSON.stringify(combinationSnapshot()) !== JSON.stringify(before)) throw Error('P33-history-changed-during-plan');
    mkdirSync(output, { recursive: true });
    const freezeFile = resolve(output, 'freeze-record.json'), frozenAtUtc = existsSync(freezeFile) ? read(freezeFile).frozenAtUtc : new Date().toISOString();
    const files = { 'context-manifest.json': json(context), 'frozen-candidates.json': json(generation), 'inherited-role-reservation.json': json(reservation),
        'freeze-record.json': json({ physicalContextHash, frozenAtUtc, frozenBeforeFirstClaim: true, authorizedIds: context.authorizedIds,
            maxNewTrials: 6, newIndependentTestFamily: false, formalTrainingEligible: false }) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content);
    immutable(resolve(output, 'plan-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])) }));
    const state = { ...base, rows: generation.candidates, generation, reservation, context, output, physicalContextHash }, ledger = makeLedger(state, false);
    return { output, physicalContextHash, executedThisRun: 0, ...publishPilotReport(state, ledger, ledger.recover().projection, summarizeCombination, false) };
}
export async function loadCombinationPilot(directory) {
    const allowed = resolve(root, 'output/physical-reuse-landing/p33-v1'), output = resolve(root, directory);
    if (dirname(output) !== allowed || !/^[a-f0-9]{16}$/.test(output.slice(allowed.length + 1))) throw Error('P33-directory-outside-scope');
    const context = read(resolve(output, 'context-manifest.json')), physicalContextHash = digest(JSON.stringify(context)), manifest = read(resolve(output, 'plan-manifest.json'));
    if (manifest.physicalContextHash !== physicalContextHash || output !== resolve(allowed, physicalContextHash.slice(0, 16))) throw Error('P33-context-hash');
    for (const [f, h] of Object.entries(manifest.files)) if (digest(readFileSync(resolve(output, f))) !== h) throw Error('P33-frozen-file-hash');
    if (JSON.stringify(sources()) !== JSON.stringify(context.sourceHashes) || JSON.stringify(combinationSnapshot()) !== JSON.stringify(context.oldArtifacts)
        || JSON.stringify(context.physics) !== JSON.stringify(GENERAL_PHYSICS)
        || JSON.stringify(context.runtime) !== JSON.stringify({ node: process.version, platform: process.platform, arch: process.arch })) throw Error('P33-source-history-physics-or-runtime-changed');
    for (const [f, h] of Object.entries(context.assetHashes)) if (digest(readFileSync(resolve(root, f))) !== h) throw Error('P33-asset-changed');
    const base = await loadCombinationInputs(), generation = read(resolve(output, 'frozen-candidates.json')), reservation = auditCombinationPlan(generation, base);
    const freeze = read(resolve(output, 'freeze-record.json'));
    if (digest(json(generation)) !== context.generationSHA256 || digest(json(reservation)) !== context.reservationSHA256
        || JSON.stringify(reservation) !== JSON.stringify(read(resolve(output, 'inherited-role-reservation.json')))
        || digest(json(base.basinEvidence)) !== context.basinSHA256 || context.maxNewTrials !== 6
        || JSON.stringify(context.authorizedIds) !== JSON.stringify(generation.candidates.map(r => r.candidate.candidateId))
        || context.observerVersion !== REUSE_LANDING_VERSION || context.labelVersion !== REUSE_LANDING_LABEL_VERSION || context.interfaceVersion !== LOWER_LANDING_INTERFACE
        || freeze.physicalContextHash !== physicalContextHash || freeze.frozenBeforeFirstClaim !== true || !Number.isFinite(Date.parse(freeze.frozenAtUtc))) throw Error('P33-plan-mismatch');
    return { ...base, rows: generation.candidates, generation, reservation, context, output, physicalContextHash };
}
function makeLedger(state, verifyOnly) {
    return new DurablePhysicalLedger({ directory: resolve(state.output, 'ledger'), contextHash: state.physicalContextHash,
        candidateIds: state.context.authorizedIds, validateRecord: cachedRecordValidator(state.rows, state, validateReuseLandingRecord), verifyOnly,
        purpose: 'fixed6-P32-descendants-reuse-then-ground-route-P33' });
}
const dist = values => values.reduce((m, v) => (m[v] = (m[v] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length }
    : { count: 0, min: null, max: null, mean: null };
export function summarizeCombination(state, records, projection) {
    if (new Set(records.map(r => r.candidateId)).size !== records.length || records.some(r => !state.context.authorizedIds.includes(r.candidateId))) throw Error('P33-report-identity');
    const valid = records.filter(r => r.runStatus === 'completed'), captured = valid.filter(r => r.evaluation.captured);
    return { version: COMBINATION_VERSION, physicalContextHash: state.physicalContextHash, planned: 6, completed: valid.length, captured: captured.length,
        captureRate: valid.length ? captured.length / valid.length : null, physicalComplete: valid.length === 6,
        notRun: projection.counts['not-run'] ?? 0, executionErrors: projection.counts['execution-error'] ?? 0, interruptedUnresolved: projection.counts['interrupted-unresolved'] ?? 0,
        terminations: dist(valid.map(r => r.termination)), reuseThenLandingCompleted: valid.filter(r => r.evaluation.reuseThenLandingCompleted).length,
        observedEffectiveMotionTime: stats(valid.map(r => r.evaluation.effectiveMotionTime)), successfulEffectiveMotionTime: stats(captured.map(r => r.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(valid.map(r => r.evaluation.trajectoryLength)), trajectorySamples: valid.reduce((n, r) => n + r.trajectory.length, 0),
        failures: valid.filter(r => !r.evaluation.captured).map(r => ({ candidateId: r.candidateId, termination: r.termination, firstUncompletedVisit: r.evaluation.firstUncompletedVisit,
            failureSequenceIndex: r.evaluation.failureSequenceIndex, transfer: r.evaluation.intermediateTransfer, reusedBeforeTransfer: r.evaluation.reusedEntitiesBeforeTransfer,
            combinedCompleted: r.evaluation.reuseThenLandingCompleted, lastSample: r.evaluation.lastSample })),
        gates: { frozenGeometryAndRoles: true, unchangedPhysics: true, realRapierRecordsReplayed: true, oldOutputsUnchanged: true,
            sameHoleNotRepeated: true, noFakeContactForFlight: true, captureRequiresReuseLandingAndMK: true, all6Complete: valid.length === 6,
            independentTestReuseCoverage: false },
        prospectiveRolesForFutureDatasetOnly: state.reservation.prospectiveCounts, currentP30GraphCountsUnchanged: { train: 85, validation: 18, test: 17 },
        newIndependentFamilies: 0, readyForTrustworthyGnnBenchmark: false, newGraphDatasetCreated: false, gnnInvoked: false, trainingEpochs: 0, optimizerSteps: 0,
        trainingEligible: false, formalTrainingEligible: false,
        limitations: ['P32 exact-prefix descendants all inherit development validation. They are not new independent model tests.',
            'New lower-hole landing contract has separate observer and label versions; old P25/P32 labels are unchanged.',
            'Candidate capture proportion is not model accuracy or real-world reliability. No physical parameters are calibrated here.'] };
}
export async function runCombinationPilot({ directory, verifyOnly = false, maxNew = 6, log = console.log, ...unsupported } = {}) {
    if (!directory || typeof verifyOnly !== 'boolean' || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 6 || Object.keys(unsupported).length) throw Error('P33-invalid-options');
    const state = await loadCombinationPilot(directory), ledger = makeLedger(state, verifyOnly), recovered = ledger.recover();
    if (recovered.projection.counts['interrupted-unresolved']) throw Error('P33-unresolved-claim-no-auto-rerun');
    const reusedThisRun = recovered.projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).length; let executedThisRun = 0;
    if (!verifyOnly) for (const row of state.rows) {
        const id = row.candidate.candidateId;
        if (existsSync(ledger.file('results/' + id + '.json'))) { if (ledger.result(id).runStatus === 'execution-error') throw Error('P33-prior-error-needs-diagnosis'); continue; }
        if (executedThisRun >= maxNew) break;
        if (JSON.stringify(sources()) !== JSON.stringify(state.context.sourceHashes)) throw Error('P33-source-changed-during-run');
        for (const [f, h] of Object.entries(state.context.assetHashes)) if (digest(readFileSync(resolve(root, f))) !== h) throw Error('P33-asset-changed-during-run');
        validateReuseLandingCandidate(row, state); const attempt = ledger.claim(id); if (attempt.status !== 'claimed') throw Error('P33-claim-failed');
        log('Rapier ' + (row.runIndex + 1) + '/6 ' + id); let record;
        try { record = await runReuseLandingTrial(row.candidate, state); }
        catch (error) { record = { candidateId: id, physicalContextHash: state.physicalContextHash, trialIndex: 0, runStatus: 'execution-error', executionError: error.stack ?? String(error),
            trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        let projection;
        try { projection = ledger.commit(id, record, attempt.claim); }
        catch (error) { immutable(resolve(state.output, id + '-unvalidated-' + randomUUID() + '.json'), json({ record, error: error.stack ?? String(error) })); throw error; }
        executedThisRun++; publishPilotReport(state, ledger, projection, summarizeCombination, false); log('saved ' + (projection.counts.completed ?? 0) + '/6; ' + (record.termination ?? record.runStatus));
        if (record.runStatus === 'execution-error') throw Error('P33-error-preserved-stop-for-diagnosis');
    }
    if (JSON.stringify(combinationSnapshot()) !== JSON.stringify(state.context.oldArtifacts)) throw Error('P33-history-changed');
    return { output: state.output, physicalContextHash: state.physicalContextHash, executedThisRun, reusedThisRun,
        ...publishPilotReport(state, ledger, ledger.projection(), summarizeCombination, verifyOnly) };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try {
        const args = process.argv.slice(2);
        if (args.length === 1 && args[0] === '--prepare-only') console.log(JSON.stringify(await prepareCombinationPilot(), null, 2));
        else if (['--run', '--verify-only'].includes(args[0]) && [3, 5].includes(args.length) && args[1] === '--directory'
            && (args.length === 3 || (args[0] === '--run' && args[3] === '--max-new' && /^\d+$/.test(args[4])))) {
            console.log(JSON.stringify(await runCombinationPilot({ directory: args[2], verifyOnly: args[0] === '--verify-only', maxNew: args.length === 5 ? Number(args[4]) : 6 }), null, 2));
        } else throw Error('usage: node scripts/run-reuse-landing-pilot.mjs --prepare-only | --run|--verify-only --directory output/physical-reuse-landing/p33-v1/HASH [--max-new 1..6]');
    } catch (error) { console.error(error); process.exitCode = 1; }
}
