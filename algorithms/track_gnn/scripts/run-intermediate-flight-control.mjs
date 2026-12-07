import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync, realpathSync, readdirSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { loadP6Evidence } from './run-closed-physical-reuse.mjs';
import { freezeMultilayerExperimentProtocol } from './freeze-multilayer-experiment-protocol.mjs';
import { verifyCoverageManifest, loadCoverageParent, assertFiniteTree } from './prepare-multilayer-coverage-preflight.mjs';
import { loadP3InterfaceBasis, createIntermediateFixture, auditSharedFaceObstruction } from './lib/intermediate-flight-preflight.mjs';
import { runIntermediateFlightTrial, validateIntermediateRecord } from './lib/intermediate-flight-rapier.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { INTERMEDIATE_OBSERVER_VERSION } from '../assets/vendor/motion-design/IntermediateFlightObserver.js';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..'), sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = v => JSON.stringify(v) + '\n', read = f => JSON.parse(readFileSync(f));
const p24Directory = 'output/physical-multilayer-coverage/p24-v1/8389d38d76d3a72e';
const basinFile = 'output/physical-reuse-development/v1/e6a86c54ff8b3df1/MK-geometry-evidence.json';
function protectedInputs() {
    const protocol = freezeMultilayerExperimentProtocol({ verifyOnly: true }), parent = loadCoverageParent(), basis = loadP3InterfaceBasis(root);
    verifyCoverageManifest(resolve(root, p24Directory)); const p24 = read(resolve(root, p24Directory, 'context-manifest.json'));
    for (const [f, h] of Object.entries(p24.sourceHashes)) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P25-P24-source-changed');
    return { parent, basis, hashes: { protocolSHA256: protocol.protocolSHA256, p23ManifestSHA256: parent.parentManifestSHA256,
        p24ManifestSHA256: sha(readFileSync(resolve(root, p24Directory, 'output-manifest.json'))), p3ManifestSHA256: basis.manifestSHA256 } };
}
function sourceHashes() {
    const seen = new Map(); function visit(file) {
        if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(mjs|js)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(fileURLToPath(import.meta.url)); return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
}
function immutable(file, text, verifyOnly) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== text) throw Error('P25-immutable-mismatch: ' + file); }
    else if (verifyOnly) throw Error('P25-missing-frozen-file: ' + file); else writeFileSync(file, text, { flag: 'wx' });
}
function derived(file, text, verifyOnly) {
    if (existsSync(file) && readFileSync(file, 'utf8') === text) return;
    if (verifyOnly) throw Error('P25-derived-file-mismatch: ' + file);
    writeFileSync(file + '.next', text); renameSync(file + '.next', file);
}
export function verifyIntermediateManifest(directory) {
    const manifest = read(resolve(directory, 'output-manifest.json')), context = read(resolve(directory, 'context-manifest.json'));
    if (sha(JSON.stringify(context)) !== manifest.physicalContextHash) throw Error('P25-context-hash-mismatch');
    for (const [file, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(directory, file))) !== h) throw Error('P25-output-hash-mismatch: ' + file);
    return manifest;
}
export async function runIntermediateControl({ mode = 'prepare-only', log = console.log, ...unsupported } = {}) {
    if (!['prepare-only', 'run-smoke', 'verify-only'].includes(mode) || typeof log !== 'function' || Object.keys(unsupported).length) throw Error('P25-invalid-options');
    const verifyOnly = mode === 'verify-only', inputs = protectedInputs(), evidence = loadP6Evidence(), basinEvidence = read(resolve(root, basinFile));
    const fixture = createIntermediateFixture({ root, evidence, basinEvidence, basis: inputs.basis }), c = fixture.candidate;
    const audit = auditSharedFaceObstruction(inputs.parent.prior); assertFiniteTree(fixture); assertFiniteTree(audit);
    const context = { version: 'intermediate-flight-interface-control-p25-v1', observerVersion: INTERMEDIATE_OBSERVER_VERSION, physics: GENERAL_PHYSICS,
        inputHashes: inputs.hashes, evidenceContextHash: evidence.evidenceContextHash, basinSHA256: sha(readFileSync(resolve(root, basinFile))),
        fixtureSHA256: sha(json(fixture)), obstructionAuditSHA256: sha(json(audit)), sourceHashes: sourceHashes(), assetHashes: inputs.parent.assetHashes,
        runtime: { node: process.version, platform: process.platform, arch: process.arch }, maxNewSmokeTrials: 1,
        selection: 'fixed-P3-six-entity-known-interface-before-new-60s-basin-labels-not-an-independent-test',
        candidateId: c.candidateId, first120BatchAuthorized: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-intermediate-flight/v1', physicalContextHash.slice(0, 16));
    const manifestFile = resolve(output, 'output-manifest.json'), freezeFile = resolve(output, 'freeze-record.json');
    if (mode === 'run-smoke' && !existsSync(freezeFile)) throw Error('P25-run-prepare-only-before-smoke');
    if (existsSync(manifestFile)) verifyIntermediateManifest(output);
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    const fixed = { 'context-manifest.json': context, 'fixed-interface.json': fixture, 'single-reuse-interface-audit.json': audit,
        'freeze-record.json': { physicalContextHash, candidateId: c.candidateId, maxNewSmokeTrials: 1, frozenBeforeNewPhysicalLabels: true,
            first120BatchAuthorized: false, formalTrainingEligible: false } };
    for (const [f, v] of Object.entries(fixed)) immutable(resolve(output, f), json(v), verifyOnly);
    const trialFile = c.candidateId + '-trial-0.json', sealFile = c.candidateId + '-trial-seal.json';
    if (readdirSync(output).some(f => /-trial-\d+\.json$/.test(f) && f !== trialFile)) throw Error('P25-unselected-trial');
    let record = null, executedThisRun = 0, reusedThisRun = 0;
    if (existsSync(resolve(output, trialFile))) { record = read(resolve(output, trialFile)); reusedThisRun = 1; }
    else if (mode === 'run-smoke') {
        log('Rapier P25 fixed cross-base-layer interface: ' + c.candidateId);
        try { record = await runIntermediateFlightTrial(c, { root, evidence, basinEvidence, physicalContextHash }); }
        catch (error) { record = { candidateId: c.candidateId, physicalContextHash, trialIndex: 0, runStatus: 'execution-error', executionError: error.stack ?? String(error),
            trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
        executedThisRun = 1;
    }
    const files = Object.keys(fixed);
    if (record) {
        validateIntermediateRecord(record, c, { root, evidence, basinEvidence, physicalContextHash }); assertFiniteTree(record);
        immutable(resolve(output, trialFile), json(record), verifyOnly);
        immutable(resolve(output, sealFile), json({ candidateId: c.candidateId, physicalContextHash, trialIndex: 0, recordSHA256: sha(readFileSync(resolve(output, trialFile))) }), verifyOnly);
        files.push(trialFile, sealFile);
    }
    const completed = record?.runStatus === 'completed', evaluation = record?.evaluation ?? null;
    const report = { version: context.version, physicalContextHash, interfaceFixtureCount: 1, completed: Number(completed),
        notRun: Number(!record), executionErrors: Number(record?.runStatus === 'execution-error'), evaluation, executionError: record?.executionError ?? null,
        crossBaseLayerTransferWitnessed: evaluation?.betweenEntityBaseLayerTransitionCompleted === true,
        singleReuseAudit: { inspectedDirectionalPairs: audit.inspectedDirectionalPairs, blockedByUpperVisitedNeighbour: audit.blockedByUpperVisitedNeighbour,
            remainingPairsFacingRequiredDropCell: audit.remainingPairsFacingRequiredDropCell, allPairsBlockedInP24DropExtensionRecipe: audit.allPairsBlockedInP24DropExtensionRecipe,
            singleReuseGatePassed: false, globalImpossibilityClaimed: false, protocolChanged: false },
        newPhysicalTrialsInThisContext: Number(!!record), priorPhysicalLabelsCopied: 0, historicalKnownControlNotIndependentTest: true,
        gnnInvoked: false, first120BatchAuthorized: false, readyFor120PhysicalBatch: false, physicalBatchCrashRecoveryValidated: false,
        trainingEligible: false, formalTrainingEligible: false, oldResultsUnchanged: true,
        limitations: ['One known six-entity interface control is not a long-route or multi-family success rate.',
            'Only one registered adjacent eastward 11-to-4 intermediate flight, contact terminal; other layouts remain unsupported.',
            'Single-reused-entity coverage remains pending. The contact-only grammar obstruction is not a global impossibility proof.',
            'No new GNN, no new train/test split, no browser changes, no reality calibration.'] };
    const index = { candidateId: c.candidateId, physicalContextHash, taskId: c.taskId, taskFamilyId: c.taskFamilyId, routeFamilyId: c.routeFamilyId,
        routeLineageId: c.routeLineageId, runStatus: record?.runStatus ?? 'not-run', captureLabel: evaluation?.captureLabel ?? null,
        labelMask: evaluation?.labelMask ?? false, trainingEligible: false, formalTrainingEligible: false };
    const outputs = { 'quality-report.json': json(report), 'candidate-index.jsonl': json(index),
        'checkpoint.json': json({ physicalContextHash, recordedIds: record ? [c.candidateId] : [], remainingSmoke: Number(!record), first120BatchAuthorized: false }) };
    for (const [f, text] of Object.entries(outputs)) { derived(resolve(output, f), text, verifyOnly); files.push(f); }
    derived(manifestFile, json({ physicalContextHash, files: Object.fromEntries(files.map(f => [f, sha(readFileSync(resolve(output, f)))])) }), verifyOnly);
    if (JSON.stringify(protectedInputs().hashes) !== JSON.stringify(inputs.hashes) || JSON.stringify(sourceHashes()) !== JSON.stringify(context.sourceHashes)) throw Error('P25-input-changed-during-run');
    verifyIntermediateManifest(output); return { output, physicalContextHash, executedThisRun, reusedThisRun, report };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const args = process.argv.slice(2); if (args.length !== 1 || !['--prepare-only', '--run-smoke', '--verify-only'].includes(args[0])) throw Error('usage: node scripts/run-intermediate-flight-control.mjs --prepare-only|--run-smoke|--verify-only');
        const result = await runIntermediateControl({ mode: args[0].slice(2) }); console.log(JSON.stringify({ ...result, report: { ...result.report, evaluation: result.report.evaluation ? {
            captured: result.report.evaluation.captured, termination: result.report.evaluation.termination, elapsedTime: result.report.evaluation.elapsedTime,
            effectiveMotionTime: result.report.evaluation.effectiveMotionTime, trajectoryLength: result.report.evaluation.trajectoryLength,
            orderedVisitedFunctionalBaseLayers: result.report.evaluation.orderedVisitedFunctionalBaseLayers, intermediateTransfer: result.report.evaluation.intermediateTransfer } : null } }, null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
