import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync, readdirSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { loadP6Evidence } from './run-closed-physical-reuse.mjs';
import { runIntermediateControl } from './run-intermediate-flight-control.mjs';
import { measureReverseUpperEvidence, createSingleReuseFixtures, validateSingleReuseCandidate } from './lib/reverse-upper-single-reuse.mjs';
import { runGeneralOrderedTrial, validateGeneralOrderedRecord } from './lib/general-ordered-rapier.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..'), sha = b => createHash('sha256').update(b).digest('hex');
const read = f => JSON.parse(readFileSync(f)), json = v => JSON.stringify(v) + '\n';
const basinFile = 'output/physical-reuse-development/v1/e6a86c54ff8b3df1/MK-geometry-evidence.json';
async function protectHistory() {
    const p25 = await runIntermediateControl({ mode: 'verify-only' });
    return { p25ContextHash: p25.physicalContextHash, p25ManifestSHA256: sha(readFileSync(resolve(p25.output, 'output-manifest.json'))) };
}
function sources() {
    const found = new Map(); function visit(file) {
        if (found.has(file)) return; const bytes = readFileSync(file); found.set(file, sha(bytes));
        if (/\.(js|mjs)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(fileURLToPath(import.meta.url)); return Object.fromEntries([...found].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
}
function immutable(file, content, verifyOnly) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P26-immutable-mismatch: ' + file); }
    else if (verifyOnly) throw Error('P26-missing-frozen-file: ' + file); else writeFileSync(file, content, { flag: 'wx' });
}
function derived(file, content, verifyOnly) {
    if (existsSync(file) && readFileSync(file, 'utf8') === content) return;
    if (verifyOnly) throw Error('P26-derived-mismatch'); writeFileSync(file + '.next', content); renameSync(file + '.next', file);
}
export function verifySingleReuseManifest(output) {
    const manifest = read(resolve(output, 'output-manifest.json')), context = read(resolve(output, 'context-manifest.json'));
    if (sha(JSON.stringify(context)) !== manifest.physicalContextHash) throw Error('P26-context-hash-mismatch');
    for (const [f, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(output, f))) !== h) throw Error('P26-output-hash-mismatch: ' + f);
    return manifest;
}
export async function runReverseSingleReuse({ mode = 'prepare-only', log = console.log, ...unsupported } = {}) {
    if (!['prepare-only', 'run-smoke', 'verify-only'].includes(mode) || typeof log !== 'function' || Object.keys(unsupported).length) throw Error('P26-invalid-options');
    const verifyOnly = mode === 'verify-only', parent = await protectHistory(), evidence = loadP6Evidence(), basinEvidence = read(resolve(root, basinFile));
    const proofs = Object.fromEntries(['9.glb', '10.glb'].map(m => [m, measureReverseUpperEvidence(root, m)])), args = { root, evidence, basinEvidence, proofs };
    const fixtures = createSingleReuseFixtures(args), candidates = fixtures.map(r => r.candidate);
    const assetHashes = Object.fromEntries(['1.glb', '2.glb', '7.glb', '9.glb', '10.glb', '11.glb', 'MK.glb'].map(m => [m, sha(readFileSync(resolve(root, 'assets/models/edited', m)))]));
    const context = { version: 'reverse-upper-single-entity-reuse-control-p26-v1', parent, physics: GENERAL_PHYSICS,
        selection: 'fixed-nine-then-ten-same-four-turn-layout-before-new-physical-labels', maxNewPhysicalTrials: 2,
        candidateIds: candidates.map(c => c.candidateId), fixturesSHA256: sha(json(fixtures)),
        proofHashes: Object.fromEntries(Object.entries(proofs).map(([m, p]) => [m, p.proofSHA256])),
        evidenceContextHash: evidence.evidenceContextHash, basinSHA256: sha(readFileSync(resolve(root, basinFile))), assetHashes, sourceHashes: sources(),
        runtime: { node: process.version, platform: process.platform, arch: process.arch },
        first120BatchAuthorized: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
    const physicalContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-single-reuse-reverse/v1', physicalContextHash.slice(0, 16));
    if (mode === 'run-smoke' && !existsSync(resolve(output, 'freeze-record.json'))) throw Error('P26-prepare-before-smoke');
    if (existsSync(resolve(output, 'output-manifest.json'))) verifySingleReuseManifest(output);
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    const fixed = { 'context-manifest.json': context, 'reverse-upper-proofs.json': proofs, 'fixed-fixtures.json': fixtures,
        'freeze-record.json': { physicalContextHash, candidateIds: context.candidateIds, maxNewPhysicalTrials: 2,
            frozenBeforeNewPhysicalLabels: true, first120BatchAuthorized: false, formalTrainingEligible: false } };
    for (const [f, v] of Object.entries(fixed)) immutable(resolve(output, f), json(v), verifyOnly);
    const allowed = new Set(candidates.map(c => c.candidateId + '-trial-0.json'));
    if (readdirSync(output).some(f => /-trial-\d+\.json$/.test(f) && !allowed.has(f))) throw Error('P26-unselected-trial');
    const records = [], files = Object.keys(fixed); let executedThisRun = 0, reusedThisRun = 0;
    for (const c of candidates) {
        const f = c.candidateId + '-trial-0.json'; let record;
        if (existsSync(resolve(output, f))) { record = read(resolve(output, f)); reusedThisRun++; }
        else if (mode !== 'run-smoke') continue;
        else {
            log('Rapier P26 fixed single-entity reuse: ' + c.candidateId); validateSingleReuseCandidate(c, args);
            try { record = await runGeneralOrderedTrial(c, { root, basinEvidence, physicalContextHash }); }
            catch (error) { record = { candidateId: c.candidateId, physicalContextHash, trialIndex: 0, runStatus: 'execution-error', executionError: error.stack ?? String(error),
                trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false }; }
            executedThisRun++;
        }
        validateSingleReuseCandidate(c, args); validateGeneralOrderedRecord(record, c, { root, basinEvidence, physicalContextHash });
        immutable(resolve(output, f), json(record), verifyOnly);
        const seal = c.candidateId + '-trial-seal.json'; immutable(resolve(output, seal), json({ candidateId: c.candidateId, physicalContextHash, recordSHA256: sha(readFileSync(resolve(output, f))) }), verifyOnly);
        files.push(f, seal); records.push(record);
        const progress = 'progress-' + records.length + '.json';
        immutable(resolve(output, progress), json({ physicalContextHash, recordedIds: records.map(r => r.candidateId), remainingSmoke: 2 - records.length }), verifyOnly); files.push(progress);
    }
    const completed = records.filter(r => r.runStatus === 'completed');
    const index = candidates.map(c => { const r = records.find(r => r.candidateId === c.candidateId); return {
        candidateId: c.candidateId, physicalContextHash, taskId: c.taskId, taskFamilyId: c.taskFamilyId, routeFamilyId: c.routeFamilyId, routeLineageId: c.routeLineageId,
        runStatus: r?.runStatus ?? 'not-run', captureLabel: r?.evaluation?.captureLabel ?? null, labelMask: r?.evaluation?.labelMask ?? false,
        evaluation: r?.evaluation ?? null, executionError: r?.executionError ?? null, trainingEligible: false, formalTrainingEligible: false }; });
    const report = { version: context.version, physicalContextHash, geometryCandidates: 2, independentStructuralFamilies: 1,
        plannedFunctionalEntitiesIncludingMK: 11, plannedChannelVisitsIncludingMK: 12, plannedReusedEntities: ['start'],
        completed: completed.length, notRun: 2 - records.length, executionErrors: records.length - completed.length,
        captured: completed.filter(r => r.evaluation.captured).length,
        actualSingleReuseObserved: completed.some(r => JSON.stringify(r.evaluation.actualReusedEntities) === JSON.stringify(['start'])),
        actualSingleReuseAndCaptureObserved: completed.some(r => r.evaluation.captured && JSON.stringify(r.evaluation.actualReusedEntities) === JSON.stringify(['start'])),
        results: index, sourceProofStatus: 'two-pinned-original-GLB-upper-reverse-static-proofs',
        oldHistoricalResultsUnchanged: true, first120BatchAuthorized: false, readyFor120PhysicalBatch: false,
        sealedTestLabelsOpened: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false,
        limitations: ['Two model variants of one development topology, not independent accuracy or long-route generalization evidence.',
            'Clearance witnesses never guide physical motion or alter initialization.',
            'Same upper hole forward/reverse may not repeat; only independent upper/lower start channels are reused.',
            '120-candidate balanced plan, complete size/height coverage and crash recovery remain separate pending gates.'] };
    const outputs = { 'quality-report.json': json(report), 'candidate-index.jsonl': index.map(json).join(''),
        'checkpoint.json': json({ physicalContextHash, recordedIds: records.map(r => r.candidateId), remainingSmoke: 2 - records.length }) };
    for (const [f, content] of Object.entries(outputs)) { derived(resolve(output, f), content, verifyOnly); files.push(f); }
    derived(resolve(output, 'output-manifest.json'), json({ physicalContextHash, files: Object.fromEntries(files.map(f => [f, sha(readFileSync(resolve(output, f)))])) }), verifyOnly);
    if (JSON.stringify(await protectHistory()) !== JSON.stringify(parent) || JSON.stringify(sources()) !== JSON.stringify(context.sourceHashes)) throw Error('P26-input-changed-during-run');
    verifySingleReuseManifest(output); return { output, physicalContextHash, executedThisRun, reusedThisRun, report };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const args = process.argv.slice(2); if (args.length !== 1 || !['--prepare-only', '--run-smoke', '--verify-only'].includes(args[0])) throw Error('usage: node scripts/run-reverse-upper-single-reuse.mjs --prepare-only|--run-smoke|--verify-only');
        const r = await runReverseSingleReuse({ mode: args[0].slice(2) }); console.log(JSON.stringify({ ...r, report: { ...r.report, results: r.report.results.map(x => ({
            candidateId: x.candidateId, runStatus: x.runStatus, captureLabel: x.captureLabel, labelMask: x.labelMask, executionError: x.executionError,
            evaluation: x.evaluation && { captured: x.evaluation.captured, termination: x.evaluation.termination, effectiveMotionTime: x.evaluation.effectiveMotionTime,
                elapsedTime: x.evaluation.elapsedTime, trajectoryLength: x.evaluation.trajectoryLength, actualReusedEntities: x.evaluation.actualReusedEntities,
                firstUncompletedVisit: x.evaluation.firstUncompletedVisit } })) } }, null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
