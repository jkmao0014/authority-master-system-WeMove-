import { readFileSync, writeFileSync, existsSync, mkdirSync, realpathSync, renameSync, openSync, fsyncSync, closeSync } from 'node:fs';
import { resolve, relative, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { loadExecutionInputs, root, P27_DIRECTORY } from './run-balanced-physical-batch.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { buildFutureLeakageGroups } from './prepare-multilayer-balanced-batch.mjs';
import { PILOT_VERSION, PILOT_SEED, generateStructuralPilot, validateStructuralCandidate } from './lib/structural-coverage-pilot.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { runBalancedTrial, cachedRecordValidator } from './lib/balanced-batch-rapier.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

export const PROTECTED_DIRECTORIES = [P27_DIRECTORY, 'output/physical-balanced-batch-run/p28-v1/7381438b4002d213',
    'output/physical-balanced-batch-complete/p29-v1/e30b65ebb895445f',
    'output/physical-multichannel-graph-source/p30-v1/e981a448cc49d611', 'ml/data/physical-multichannel-graph/p30-v1/82f82c2a0728f36f'];
const sha = b => createHash('sha256').update(b).digest('hex'), json = v => JSON.stringify(v) + '\n', read = f => JSON.parse(readFileSync(f));
const snapshot = () => Object.fromEntries(PROTECTED_DIRECTORIES.map(dir => [dir, treeHashes(resolve(root, dir))]));
function immutable(file, content, verifyOnly = false) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P31-immutable-mismatch: ' + file); return; }
    if (verifyOnly) throw Error('P31-missing-frozen-file: ' + file);
    const fd = openSync(file, 'wx'); try { writeFileSync(fd, content); fsyncSync(fd); } finally { closeSync(fd); }
}
function sourceHashes() {
    const seen = new Map();
    function visit(file) {
        if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(mjs|js)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(fileURLToPath(import.meta.url));
    return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : 1));
}
const dist = values => values.reduce((m, x) => (m[x] = (m[x] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length }
    : { count: 0, min: null, max: null, mean: null };

export function auditPilotPlan(generation, oldRows, args) {
    const rows = generation.candidates, ids = rows.map(r => r.candidate.candidateId);
    if (generation.version !== PILOT_VERSION || generation.rootSeed !== PILOT_SEED || rows.length !== 12 || new Set(ids).size !== 12
        || new Set(rows.map(r => r.signature)).size !== 12 || rows.some((r, i) => r.runIndex !== i)) throw Error('P31-frozen-scope');
    for (const row of rows) validateStructuralCandidate(row, args);
    const groups = buildFutureLeakageGroups([...oldRows, ...rows]);
    const newIds = new Set(ids), newOnly = groups.filter(g => g.candidateIds.every(id => newIds.has(id)));
    if (newOnly.length !== 0 || generation.independentNewLineagesClaimed !== 0 || generation.splitCreated !== false
        || generation.trainingEligible !== false || generation.formalTrainingEligible !== false) throw Error('P31-false-independence-or-split-claim');
    return { shapeCounts: dist(rows.map(r => r.structuralShapeKey)), strata: dist(rows.map(r => r.stratum)),
        functionalEntities: dist(rows.map(r => r.geometryAudit.functionalEntities)), conservativeConnectedGroupsIncludingOld120: groups,
        newOnlyIndependentGroups: 0, oldHoldoutsMustNotBeRefitOrResplit: true, splitCreated: false };
}

export async function prepareStructuralPilot({ log = console.log } = {}) {
    const base = await loadExecutionInputs(), before = snapshot();
    log('P31 static enumeration only; no physical labels are used for selection.');
    const generation = generateStructuralPilot(base, [...base.historicalCandidates, ...base.rows.map(r => r.candidate)]);
    const audit = auditPilotPlan(generation, base.rows, base);
    const context = { version: PILOT_VERSION, seed: PILOT_SEED, generationSHA256: sha(json(generation)), oldArtifacts: before,
        sourceHashes: sourceHashes(), assetHashes: base.context.assetHashes, basinSHA256: sha(json(base.basinEvidence)),
        priorEvidenceManifests: base.inputs, physics: GENERAL_PHYSICS, runtime: { node: process.version, platform: process.platform, arch: process.arch },
        authorizedIds: generation.candidates.map(r => r.candidate.candidateId), maxNewTrials: 12,
        purpose: 'novel-shape-coverage-pilot-not-independent-test-or-model-training', trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-structural-coverage/p31-v1', physicalContextHash.slice(0, 16));
    if (JSON.stringify(snapshot()) !== JSON.stringify(before)) throw Error('P31-old-data-changed-during-generation');
    mkdirSync(output, { recursive: true });
    const files = { 'context-manifest.json': json(context), 'frozen-candidates.json': json(generation), 'lineage-and-coverage-audit.json': json(audit),
        'freeze-record.json': json({ physicalContextHash, authorizedIds: context.authorizedIds, frozenAt: 'before-first-ledger-claim',
            frozenBeforeNewLabels: true, split: 'unassigned-development-pilot-only', independentNewLineagesClaimed: 0, formalTrainingEligible: false }) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content);
    immutable(resolve(output, 'plan-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, v]) => [f, sha(v)])) }));
    const state = { ...base, context, physicalContextHash, output, generation, audit, rows: generation.candidates };
    const ledger = makeLedger(state, false), projection = ledger.recover().projection;
    return { output, physicalContextHash, executedThisRun: 0, ...publishReport(state, ledger, projection, false) };
}

export async function loadPilot(directory) {
    const output = resolve(root, directory), allowed = resolve(root, 'output/physical-structural-coverage/p31-v1');
    if (dirname(output) !== allowed || !/^[a-f0-9]{16}$/.test(output.slice(allowed.length + 1))) throw Error('P31-output-outside-versioned-root');
    const context = read(resolve(output, 'context-manifest.json')), physicalContextHash = sha(JSON.stringify(context));
    const manifest = read(resolve(output, 'plan-manifest.json'));
    if (manifest.physicalContextHash !== physicalContextHash || output !== resolve(allowed, physicalContextHash.slice(0, 16))) throw Error('P31-plan-context-hash');
    for (const [f, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(output, f))) !== h) throw Error('P31-plan-file-hash: ' + f);
    if (JSON.stringify(sourceHashes()) !== JSON.stringify(context.sourceHashes)) throw Error('P31-source-changed');
    for (const [f, h] of Object.entries(context.assetHashes)) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P31-asset-changed');
    if (JSON.stringify(GENERAL_PHYSICS) !== JSON.stringify(context.physics) || JSON.stringify(snapshot()) !== JSON.stringify(context.oldArtifacts)
        || JSON.stringify(context.runtime) !== JSON.stringify({ node: process.version, platform: process.platform, arch: process.arch })) throw Error('P31-old-data-physics-or-runtime-changed');
    const base = await loadExecutionInputs(), generation = read(resolve(output, 'frozen-candidates.json'));
    if (sha(json(generation)) !== context.generationSHA256 || JSON.stringify(base.inputs) !== JSON.stringify(context.priorEvidenceManifests)
        || sha(json(base.basinEvidence)) !== context.basinSHA256 || context.maxNewTrials !== 12
        || JSON.stringify(generation.candidates.map(r => r.candidate.candidateId)) !== JSON.stringify(context.authorizedIds)
        || context.trainingEligible !== false || context.formalTrainingEligible !== false) throw Error('P31-frozen-input-mismatch');
    const audit = auditPilotPlan(generation, base.rows, base);
    if (JSON.stringify(audit) !== JSON.stringify(read(resolve(output, 'lineage-and-coverage-audit.json')))) throw Error('P31-lineage-audit-mismatch');
    return { ...base, rows: generation.candidates, generation, audit, output, context, physicalContextHash };
}
function makeLedger(state, verifyOnly) {
    return new DurablePhysicalLedger({ directory: resolve(state.output, 'ledger'), contextHash: state.physicalContextHash,
        candidateIds: state.context.authorizedIds, validateRecord: cachedRecordValidator(state.rows, state), verifyOnly,
        purpose: 'fixed12-eight-turn-coverage-pilot-no-independent-test-claim' });
}

export function summarizeStructuralPilot(rows, records, projection, physicalContextHash) {
    const byId = new Map(records.map(r => [r.candidateId, r])), valid = records.filter(r => r.runStatus === 'completed'), captured = valid.filter(r => r.evaluation.captured);
    if (byId.size !== records.length || records.some(r => !rows.some(row => row.candidate.candidateId === r.candidateId))) throw Error('P31-report-identity');
    const group = key => [...new Set(rows.map(key))].sort().map(value => {
        const entries = rows.filter(r => key(r) === value), completed = entries.map(r => byId.get(r.candidate.candidateId)).filter(r => r?.runStatus === 'completed');
        const captures = completed.filter(r => r.evaluation.captured).length;
        return { value, planned: entries.length, completed: completed.length, captured: captures, captureRate: completed.length ? captures / completed.length : null };
    });
    return { version: PILOT_VERSION, physicalContextHash, planned: rows.length, completed: valid.length, captured: captured.length,
        captureRate: valid.length ? captured.length / valid.length : null, notRun: projection.counts['not-run'] ?? 0,
        executionErrors: projection.counts['execution-error'] ?? 0, interruptedUnresolved: projection.counts['interrupted-unresolved'] ?? 0,
        physicalComplete: valid.length === rows.length, terminations: dist(valid.map(r => r.termination)),
        successfulEffectiveMotionTime: stats(captured.map(r => r.evaluation.effectiveMotionTime)), observedEffectiveMotionTime: stats(valid.map(r => r.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(valid.map(r => r.evaluation.trajectoryLength)), actualReuseCounts: dist(valid.map(r => r.evaluation.actualReusedEntities.length)),
        byShape: group(r => r.structuralShapeKey), byStratum: group(r => r.stratum), byFunctionalEntities: group(r => r.geometryAudit.functionalEntities),
        failures: valid.filter(r => !r.evaluation.captured).map(r => ({ candidateId: r.candidateId, termination: r.termination,
            firstUncompletedVisit: r.evaluation.firstUncompletedVisit, failureSequenceIndex: r.evaluation.failureSequenceIndex,
            completedVisits: r.evaluation.visits.filter(v => v.exitStep !== null).length, elapsedTime: r.evaluation.elapsedTime,
            censored: r.evaluation.effectiveMotionTimeCensored, lastSample: r.evaluation.lastSample })),
        gates: { geometryAndReleaseAdmitted: true, fullRecordReplayRequired: true, noParameterChange: true, oldDataAndGraphsUnchanged: true,
            uniqueCandidateIds: true, noCopiedLabels: true, noSplitOrHoldoutOpened: true, independentNewLineages: false,
            all12PhysicalComplete: valid.length === 12 },
        structuralShapes: new Set(rows.map(r => r.structuralShapeKey)).size, independentNewLineagesClaimed: 0,
        readyForTrustworthyGnnBenchmark: false, trainingEpochs: 0, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false,
        limitations: ['Four new canonical eight-turn shapes are not four independent tasks or lineages.',
            'P26 return-principle ancestry and shared P27 tasks are deliberately retained. No old split is rewritten.',
            'Failure labels and complete trajectories are retained. Timeout is censored, not successful travel time.',
            'This is uncalibrated real Rapier development evidence, not real-world capture probability or model accuracy.'] };
}
function publishReport(state, ledger, projection, verifyOnly) {
    const records = projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).map(r => ledger.result(r.candidateId));
    const report = summarizeStructuralPilot(state.rows, records, projection, state.physicalContextHash);
    const index = state.rows.map(row => ({ candidateId: row.candidate.candidateId, runIndex: row.runIndex, stratum: row.stratum,
        structuralShapeKey: row.structuralShapeKey, geometryAudit: row.geometryAudit,
        ...projection.rows.find(r => r.candidateId === row.candidate.candidateId),
        evaluation: records.find(r => r.candidateId === row.candidate.candidateId)?.evaluation ?? null,
        executionError: records.find(r => r.candidateId === row.candidate.candidateId)?.executionError ?? null,
        split: 'unassigned-development-pilot-only', trainingEligible: false, formalTrainingEligible: false }));
    const files = { 'quality-report.json': json(report), 'candidate-index.jsonl': index.map(json).join('') };
    const manifest = { physicalContextHash: state.physicalContextHash,
        files: Object.fromEntries(Object.entries(files).map(([f, c]) => [f, sha(c)])),
        resultEnvelopes: Object.fromEntries(records.map(r => ['ledger/results/' + r.candidateId + '.json', sha(readFileSync(ledger.file('results/' + r.candidateId + '.json')))])) };
    const hash = sha(json(manifest)), reportDirectory = resolve(state.output, 'reports', hash);
    if (!verifyOnly) mkdirSync(reportDirectory, { recursive: true });
    for (const [f, c] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(reportDirectory, f), c, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'reports/' + hash, manifestSHA256: hash }), target = resolve(state.output, 'latest-report.json');
    if (verifyOnly) { if (readFileSync(target, 'utf8') !== pointer) throw Error('P31-report-pointer-mismatch'); }
    else if (!existsSync(target) || readFileSync(target, 'utf8') !== pointer) {
        const next = target + '.' + randomUUID() + '.next'; immutable(next, pointer); renameSync(next, target);
    }
    return { reportDirectory, report };
}

export async function runStructuralPilot({ directory, verifyOnly = false, maxNew = 12, log = console.log, ...unsupported } = {}) {
    if (!directory || typeof verifyOnly !== 'boolean' || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 12 || Object.keys(unsupported).length) throw Error('P31-invalid-run-options');
    const state = await loadPilot(directory), ledger = makeLedger(state, verifyOnly), recovered = ledger.recover();
    if (recovered.projection.counts['interrupted-unresolved']) throw Error('P31-unresolved-attempt-stop-for-manual-audit-no-auto-rerun');
    const reusedThisRun = recovered.projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).length;
    let executedThisRun = 0;
    if (!verifyOnly) for (const row of state.rows) {
        const id = row.candidate.candidateId;
        if (existsSync(ledger.file('results/' + id + '.json'))) { const prior = ledger.result(id); if (prior.runStatus === 'execution-error') throw Error('P31-existing-execution-error-needs-diagnosis'); continue; }
        if (executedThisRun >= maxNew) break;
        if (JSON.stringify(sourceHashes()) !== JSON.stringify(state.context.sourceHashes)) throw Error('P31-runtime-source-changed');
        for (const [f, h] of Object.entries(state.context.assetHashes)) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P31-runtime-asset-changed');
        validateStructuralCandidate(row, state);
        const attempt = ledger.claim(id); if (attempt.status !== 'claimed') throw Error('P31-claim-failed');
        log('Rapier ' + (row.runIndex + 1) + '/12 ' + id + ' ' + row.stratum + ' entities=' + row.geometryAudit.functionalEntities);
        let record;
        try { record = await runBalancedTrial(row.candidate, state); }
        catch (error) { record = { candidateId: id, physicalContextHash: state.physicalContextHash, trialIndex: 0, runStatus: 'execution-error',
            executionError: error.stack ?? String(error), trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        // Commit's validator fully replays new evidence. If replay fails preserve it and leave the claim unresolved.
        let projection;
        try { projection = ledger.commit(id, record, attempt.claim); }
        catch (error) { immutable(resolve(state.output, id + '-unvalidated-' + randomUUID() + '.json'), json({ record, validationError: error.stack ?? String(error) })); throw error; }
        executedThisRun++; publishReport(state, ledger, projection, false);
        log('saved ' + (projection.counts.completed ?? 0) + '/12; ' + (record.termination ?? record.runStatus));
        if (record.runStatus === 'execution-error') throw Error('P31-execution-error-preserved-stop-for-diagnosis');
    }
    if (JSON.stringify(snapshot()) !== JSON.stringify(state.context.oldArtifacts)) throw Error('P31-protected-history-changed');
    return { output: state.output, physicalContextHash: state.physicalContextHash, executedThisRun, reusedThisRun,
        ...publishReport(state, ledger, ledger.projection(), verifyOnly) };
}

if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try {
        const args = process.argv.slice(2);
        if (args.length === 1 && args[0] === '--prepare-only') console.log(JSON.stringify(await prepareStructuralPilot(), null, 2));
        else if (['--run', '--verify-only'].includes(args[0]) && [3, 5].includes(args.length) && args[1] === '--directory'
            && (args.length === 3 || (args[0] === '--run' && args[3] === '--max-new' && /^\d+$/.test(args[4])))) {
            console.log(JSON.stringify(await runStructuralPilot({ directory: args[2], verifyOnly: args[0] === '--verify-only', maxNew: args.length === 5 ? Number(args[4]) : 12 }), null, 2));
        } else throw Error('usage: node scripts/run-structural-coverage-pilot.mjs --prepare-only | --run|--verify-only --directory output/physical-structural-coverage/p31-v1/HASH [--max-new 1..12]');
    } catch (error) { console.error(error); process.exitCode = 1; }
}
