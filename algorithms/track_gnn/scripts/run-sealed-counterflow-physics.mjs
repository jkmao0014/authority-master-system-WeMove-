import { existsSync, mkdirSync, readFileSync, renameSync, realpathSync } from 'node:fs';
import { resolve, relative, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { root } from './run-balanced-physical-batch.mjs';
import { loadCounterflowInputs, reserveCounterflowRoles, P35_PROTECTED } from './prepare-counterflow-holdout.mjs';
import { validateCounterflowCandidate } from './lib/counterflow-holdout-preflight.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { runGeneralOrderedTrial, validateGeneralOrderedRecord } from './lib/general-ordered-rapier.mjs';
import { cachedRecordValidator } from './lib/balanced-batch-rapier.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { SEALED_PHYSICS_VERSION, SEALED_ROLE, authorizeSealedPurpose, fixedPairedOrder, choosePendingIds, publicSealedProgress } from './lib/sealed-counterflow-policy.mjs';

export const P35_DIRECTORY = 'output/physical-counterflow-holdout/p35-v1/54f4bd2bb3ae9f5a';
export const P35_HASH = '54f4bd2bb3ae9f5a97f09173240fa841f1dc0e417cf0cd8c5937335c7d403834';
export const P36_PROTECTED = [...P35_PROTECTED, P35_DIRECTORY];
export const sealedSnapshot = () => Object.fromEntries(P36_PROTECTED.map(d => [d, treeHashes(resolve(root, d))]));
const entry = fileURLToPath(import.meta.url), sources = () => sourceTreeHashes(entry);
export async function loadSealedSource() {
    const output = resolve(root, P35_DIRECTORY), manifest = read(resolve(output, 'output-manifest.json')), context = read(resolve(output, 'context-manifest.json'));
    if (manifest.contextHash !== P35_HASH || digest(json(context)) !== P35_HASH) throw Error('P36-P35-context-mismatch');
    for (const [f, h] of Object.entries(manifest.files)) if (digest(readFileSync(resolve(output, f))) !== h) throw Error('P36-P35-file-mismatch');
    for (const [f, h] of Object.entries(context.sourceHashes)) if (digest(readFileSync(resolve(root, f))) !== h) throw Error('P36-P35-source-changed');
    for (const [d, files] of Object.entries(context.protectedArtifacts)) if (JSON.stringify(treeHashes(resolve(root, d))) !== JSON.stringify(files)) throw Error('P36-P35-history-changed');
    const base = await loadCounterflowInputs(), generation = read(resolve(output, 'frozen-candidates.json')), reservation = reserveCounterflowRoles(generation, base), freeze = read(resolve(output, 'pre-registration.json'));
    if (digest(json(generation)) !== context.generationSHA256 || digest(json(reservation)) !== context.reservationSHA256
        || JSON.stringify(reservation) !== JSON.stringify(read(resolve(output, 'sealed-role-reservation.json')))
        || JSON.stringify(context.physicsForFutureOnly) !== JSON.stringify(GENERAL_PHYSICS)
        || freeze.contextHash !== P35_HASH || freeze.labelsAvailable !== 0 || freeze.authorizedPhysicalTrials !== 0
        || freeze.newRole !== SEALED_ROLE || !freeze.futureOpeningRequiresSeparateVersionedProtocol
        || !Number.isFinite(Date.parse(freeze.frozenAtUtc))) throw Error('P36-P35-plan-role-or-freeze-changed');
    for (const row of generation.candidates) validateCounterflowCandidate(row, base);
    return { ...base, rows: generation.candidates, generation, reservation, p35Context: context, p35Manifest: manifest, p35Freeze: freeze };
}
export async function prepareSealedCounterflow() {
    const before = sealedSnapshot(), base = await loadSealedSource(), order = fixedPairedOrder(base.rows);
    const context = { version: SEALED_PHYSICS_VERSION, p35ContextHash: P35_HASH, p35OutputManifestSHA256: digest(readFileSync(resolve(root, P35_DIRECTORY, 'output-manifest.json'))),
        candidateFileSHA256: base.p35Manifest.files['frozen-candidates.json'], roleFileSHA256: base.p35Manifest.files['sealed-role-reservation.json'],
        order, maxPhysicalTrialsTotal: 12, maxNewTrialsPerInvocation: 4, physics: GENERAL_PHYSICS,
        sourceHashes: sources(), assetHashes: base.p35Context.assetHashes, protectedArtifacts: before,
        basinSHA256: digest(json(base.basinEvidence)), runtime: { node: process.version, platform: process.platform, arch: process.arch },
        labelRole: SEALED_ROLE, retainEveryPhysicalFailure: true, modelTestOpeningAuthorized: false, gnnInvoked: false,
        trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = digest(json(context)), output = resolve(root, 'output/physical-counterflow-sealed-run/p36-v1', physicalContextHash.slice(0, 16));
    if (JSON.stringify(sealedSnapshot()) !== JSON.stringify(before)) throw Error('P36-history-changed-before-freeze');
    mkdirSync(output, { recursive: true });
    const authFile = resolve(output, 'authorization.json'), authorizedAtUtc = existsSync(authFile) ? read(authFile).authorizedAtUtc : new Date().toISOString();
    const protocol = { version: SEALED_PHYSICS_VERSION, sourcePreRegistrationUnchanged: true, authorizedPhysicalTrials: 12, batchSizeLimit: 4,
        runtime: 'unchanged-runGeneralOrderedTrial-real-GLB-trimesh-Rapier', observation: 'unchanged-ordered-first-MK-basin-within60s',
        labelRole: SEALED_ROLE, internalLabelIntegrityQaAllowed: true, exposeCaptureTimeOrFailureMetrics: false,
        labelAccessForTrainingValidationRankingOrModelSelection: false, modelTestOpened: false,
        protectionLevel: 'procedural-only-not-encrypted-not-OS-access-controlled', sameFamilyAndMirrorPairsMustStayTogether: true,
        oldTest17NotPromoted: true, newStructuralFamilies: 1, iidIndependentExperimentsNotClaimed: true,
        existingGraphDatasetCountsUnchanged: { train: 97, validation: 36, test: 17 }, formalTrainingEligible: false };
    const files = { 'context-manifest.json': json(context), 'authorization.json': json({ physicalContextHash, authorizedAtUtc,
        p35ContextHash: P35_HASH, sourceFreezeUtc: base.p35Freeze.frozenAtUtc, authorizedCandidateIds: order, trialIndex: 0,
        maxPhysicalTrialsTotal: 12, maxNewTrialsPerInvocation: 4, frozenBeforeFirstClaim: true, modelTestOpeningAuthorized: false, formalTrainingEligible: false }),
        'protocol.json': json(protocol), 'frozen-candidates.json': readFileSync(resolve(root, P35_DIRECTORY, 'frozen-candidates.json'), 'utf8'),
        'sealed-role-reservation.json': readFileSync(resolve(root, P35_DIRECTORY, 'sealed-role-reservation.json'), 'utf8') };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content);
    immutable(resolve(output, 'plan-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])) }));
    const state = { ...base, context, physicalContextHash, output }, ledger = makeSealedLedger(state, false), recovered = ledger.recover();
    return { output: relative(root, output).replaceAll('\\', '/'), physicalContextHash, executedThisRun: 0,
        ...publishSealedStatus(state, ledger, recovered.projection, false) };
}
export async function loadSealedRun(directory, purpose = 'integrity-qa') {
    authorizeSealedPurpose(purpose);
    const output = resolve(root, directory), allowed = resolve(root, 'output/physical-counterflow-sealed-run/p36-v1');
    if (dirname(output) !== allowed || !/^[a-f0-9]{16}$/.test(output.slice(allowed.length + 1))) throw Error('P36-directory-outside-scope');
    const context = read(resolve(output, 'context-manifest.json')), physicalContextHash = digest(json(context)), manifest = read(resolve(output, 'plan-manifest.json'));
    if (manifest.physicalContextHash !== physicalContextHash || output !== resolve(allowed, physicalContextHash.slice(0, 16))) throw Error('P36-context-hash');
    for (const [f, h] of Object.entries(manifest.files)) if (digest(readFileSync(resolve(output, f))) !== h) throw Error('P36-frozen-file-hash');
    if (context.version !== SEALED_PHYSICS_VERSION || context.p35ContextHash !== P35_HASH || context.labelRole !== SEALED_ROLE
        || context.maxPhysicalTrialsTotal !== 12 || context.maxNewTrialsPerInvocation !== 4 || context.modelTestOpeningAuthorized !== false
        || JSON.stringify(context.physics) !== JSON.stringify(GENERAL_PHYSICS) || JSON.stringify(context.sourceHashes) !== JSON.stringify(sources())
        || JSON.stringify(context.protectedArtifacts) !== JSON.stringify(sealedSnapshot())
        || JSON.stringify(context.runtime) !== JSON.stringify({ node: process.version, platform: process.platform, arch: process.arch })) throw Error('P36-context-source-history-or-physics-mismatch');
    for (const [f, h] of Object.entries(context.assetHashes)) if (digest(readFileSync(resolve(root, f))) !== h) throw Error('P36-GLB-asset-changed');
    const base = await loadSealedSource(), authorization = read(resolve(output, 'authorization.json'));
    if (JSON.stringify(context.order) !== JSON.stringify(fixedPairedOrder(base.rows))
        || digest(json(base.basinEvidence)) !== context.basinSHA256
        || digest(readFileSync(resolve(output, 'frozen-candidates.json'))) !== base.p35Manifest.files['frozen-candidates.json']
        || digest(readFileSync(resolve(output, 'sealed-role-reservation.json'))) !== base.p35Manifest.files['sealed-role-reservation.json']
        || authorization.physicalContextHash !== physicalContextHash || authorization.frozenBeforeFirstClaim !== true
        || JSON.stringify(authorization.authorizedCandidateIds) !== JSON.stringify(context.order)
        || authorization.maxPhysicalTrialsTotal !== 12 || authorization.maxNewTrialsPerInvocation !== 4 || authorization.trialIndex !== 0
        || authorization.modelTestOpeningAuthorized !== false || !Number.isFinite(Date.parse(authorization.authorizedAtUtc))) throw Error('P36-authorization-or-fixed-input-mismatch');
    return { ...base, context, physicalContextHash, output };
}
export function makeSealedLedger(state, verifyOnly = true) {
    return new DurablePhysicalLedger({ directory: resolve(state.output, 'sealed/ledger'), contextHash: state.physicalContextHash,
        candidateIds: state.context.order, validateRecord: cachedRecordValidator(state.rows, state, validateGeneralOrderedRecord), verifyOnly,
        purpose: 'fixed12-counterflow-physical-labeling-no-model-test-opening-P36' });
}
export function publishSealedStatus(state, ledger, projection, verifyOnly) {
    const progress = publicSealedProgress(state.context.order, projection, state.physicalContextHash);
    const resultFiles = {};
    for (const row of projection.rows) if (['completed', 'execution-error'].includes(row.runStatus)) {
        const f = 'sealed/ledger/results/' + row.candidateId + '.json'; resultFiles[f] = digest(readFileSync(resolve(state.output, f)));
    }
    const quality = { version: SEALED_PHYSICS_VERSION, physicalContextHash: state.physicalContextHash,
        qaScope: 'original-GLB-and-physics-full-trajectory-replay-integrity-only-not-model-evaluation',
        verifiedCompletedRecords: progress.completed, complete12: progress.physicalComplete,
        gates: { fixedCandidateAndRoleHashes: true, unchangedPhysicsAndGLB: true, originalObserverReplay: true,
            finiteCompletedRecords: true, uniqueCandidateAndTrialIndex0: true, completedRecordsNeverRerun: true,
            allPhysicalOutcomesRetainedWithoutSelection: true, programErrorsIsolatedAndMasked: true,
            all12Completed: progress.physicalComplete, noNotRun: progress.notRun === 0,
            noExecutionErrors: progress.executionErrors === 0, noUnresolvedClaims: progress.interruptedUnresolved === 0,
            oldDataAndSplitsUnchanged: true },
        newGraphDatasetCreated: false, modelTestOpened: false, readyForModelTestOpening: false,
        readyForTrustworthyGnnBenchmark: false, formalTrainingEligible: false };
    const files = { 'progress.json': json(progress), 'integrity-qa.json': json(quality), 'sealed-payload-catalog.json': json({ physicalContextHash: state.physicalContextHash,
        labelsForModelSelectionOpened: false, resultEnvelopeFiles: resultFiles, formalTrainingEligible: false }) };
    const manifest = { physicalContextHash: state.physicalContextHash, files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])) };
    const h = digest(json(manifest)), directory = resolve(state.output, 'public-status', h);
    if (!verifyOnly) mkdirSync(directory, { recursive: true });
    for (const [f, content] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(directory, f), content, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'public-status/' + h, manifestSHA256: h }), target = resolve(state.output, 'latest-status.json');
    if (verifyOnly) { if (readFileSync(target, 'utf8') !== pointer) throw Error('P36-status-pointer-mismatch'); }
    else if (!existsSync(target) || readFileSync(target, 'utf8') !== pointer) { const temporary = target + '.' + randomUUID() + '.next'; immutable(temporary, pointer); renameSync(temporary, target); }
    return { progress, statusDirectory: relative(root, directory).replaceAll('\\', '/') };
}
export async function runSealedCounterflowBatch({ directory, verifyOnly = false, maxNew = 4, log = () => {}, ...unsupported } = {}) {
    if (!directory || typeof verifyOnly !== 'boolean' || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 4 || typeof log !== 'function' || Object.keys(unsupported).length) throw Error('P36-invalid-options-no-parameter-or-label-opening-overrides');
    const state = await loadSealedRun(directory, verifyOnly ? 'integrity-qa' : 'physical-labeling'), ledger = makeSealedLedger(state, verifyOnly), recovered = ledger.recover();
    const selected = choosePendingIds(state.context.order, recovered.projection, maxNew), reusedThisRun = recovered.projection.rows.filter(r => r.runStatus === 'completed').length;
    let executedThisRun = 0;
    if (!verifyOnly) for (const id of selected) {
        if (JSON.stringify(sources()) !== JSON.stringify(state.context.sourceHashes)) throw Error('P36-source-changed-during-run');
        for (const [f, h] of Object.entries(state.context.assetHashes)) if (digest(readFileSync(resolve(root, f))) !== h) throw Error('P36-asset-changed-during-run');
        const row = state.rows.find(r => r.candidate.candidateId === id); validateCounterflowCandidate(row, state);
        const attempt = ledger.claim(id); if (attempt.status !== 'claimed') throw Error('P36-exclusive-claim-required');
        log('真实Rapier标注 ' + (reusedThisRun + executedThisRun + 1) + '/12；结果保持封存');
        let record;
        try { record = await runGeneralOrderedTrial(row.candidate, state); }
        catch (error) { record = { candidateId: id, physicalContextHash: state.physicalContextHash, trialIndex: 0, runStatus: 'execution-error',
            executionError: error.stack ?? String(error), trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        let projection;
        try { projection = ledger.commit(id, record, attempt.claim); }
        catch (error) { mkdirSync(resolve(state.output, 'sealed/unvalidated'), { recursive: true });
            immutable(resolve(state.output, 'sealed/unvalidated', randomUUID() + '.json'), json({ record, error: error.stack ?? String(error) }));
            throw Error('P36-unvalidated-raw-record-preserved-claim-unresolved-stop'); }
        executedThisRun++; const status = publishSealedStatus(state, ledger, projection, false);
        log('已保存 ' + status.progress.completed + '/12；程序异常 ' + status.progress.executionErrors + '；不发布物理结果指标');
        if (record.runStatus === 'execution-error') throw Error('P36-execution-error-preserved-stop-for-diagnosis');
    }
    if (JSON.stringify(sealedSnapshot()) !== JSON.stringify(state.context.protectedArtifacts)) throw Error('P36-old-data-changed');
    return { output: relative(root, state.output).replaceAll('\\', '/'), physicalContextHash: state.physicalContextHash, executedThisRun, reusedThisRun,
        ...publishSealedStatus(state, ledger, ledger.projection(), verifyOnly) };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const a = process.argv.slice(2);
        if (a.length === 1 && a[0] === '--prepare-only') console.log(JSON.stringify(await prepareSealedCounterflow(), null, 2));
        else if (['--run', '--verify-only'].includes(a[0]) && [3, 5].includes(a.length) && a[1] === '--directory'
            && (a.length === 3 || a[0] === '--run' && a[3] === '--max-new' && /^\d+$/.test(a[4]))) {
            console.log(JSON.stringify(await runSealedCounterflowBatch({ directory: a[2], verifyOnly: a[0] === '--verify-only', maxNew: a.length === 5 ? Number(a[4]) : 4, log: console.error }), null, 2));
        } else throw Error('P36-usage: --prepare-only | --run|--verify-only --directory output/physical-counterflow-sealed-run/p36-v1/HASH [--max-new 1..4]');
    } catch (error) { console.error(error.message); process.exitCode = 1; }
}
