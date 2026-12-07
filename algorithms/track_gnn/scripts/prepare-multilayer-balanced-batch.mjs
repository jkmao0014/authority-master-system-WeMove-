import { readFileSync, writeFileSync, existsSync, mkdirSync, readdirSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { runReverseSingleReuse } from './run-reverse-upper-single-reuse.mjs';
import { loadP6Evidence } from './run-closed-physical-reuse.mjs';
import { BATCH_VERSION, ROOT_SEED, generateBalancedBatch, validateBatchCandidate, physicalLayoutSignature } from './lib/multilayer-batch-candidates.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..'), sha = b => createHash('sha256').update(b).digest('hex');
const json = v => JSON.stringify(v) + '\n', read = f => JSON.parse(readFileSync(resolve(root, f)));
export const P27_SOURCES = {
    prior: 'output/physical-multilayer-observer/v1/0b54666225030467', coverage: 'output/physical-multilayer-coverage/p24-v1/8389d38d76d3a72e',
    p25: 'output/physical-intermediate-flight/v1/157122df2280171b', p26: 'output/physical-single-reuse-reverse/v1/3d95bdb7f92ba0ae',
    p20: 'output/physical-return-combinations/v1/caba1edbbf216b91', p3: 'output/physical-receiver-search/v1/bfc591cf3b2a1ba6'
};
export async function loadBalancedBatchInputs() {
    await runReverseSingleReuse({ mode: 'verify-only' });
    const inputs = Object.fromEntries(Object.entries(P27_SOURCES).map(([k, dir]) => [k, sha(readFileSync(resolve(root, dir, 'output-manifest.json')))]));
    const prior = read(P27_SOURCES.prior + '/geometry-preflight.json'), coverage = read(P27_SOURCES.coverage + '/coverage-preflight.json');
    const p25 = read(P27_SOURCES.p25 + '/fixed-interface.json'), p26 = read(P27_SOURCES.p26 + '/fixed-fixtures.json');
    const p3 = read(P27_SOURCES.p3 + '/candidates.json').candidates;
    const historicalCandidates = [...read(P27_SOURCES.prior + '/smoke-fixtures.json'), p25.candidate, ...p26.map(r => r.candidate),
        ...read(P27_SOURCES.p20 + '/frozen-fixtures.json'), ...p3.map(c => ({ ...c, walk: [...c.upperWalk, ...c.lowerWalk.slice(0, -1)], endChannelId: c.lowerWalk.at(-1),
            terminalTransfer: { type: 'contact' }, intermediateTransfers: [c.proposedFlight] }))];
    return { inputs, prior, coverage, p25, p26, historicalCandidates, root, evidence: loadP6Evidence(),
        basinEvidence: read('output/physical-reuse-development/v1/e6a86c54ff8b3df1/MK-geometry-evidence.json'), proofs: read(P27_SOURCES.p26 + '/reverse-upper-proofs.json') };
}
export function buildFutureLeakageGroups(rows) {
    const parent = new Map(), find = k => { if (!parent.has(k)) parent.set(k, k); const p = parent.get(k); if (p !== k) parent.set(k, find(p)); return parent.get(k); };
    const keys = c => ['taskFamilyId', 'routeFamilyId', 'routeLineageId'].flatMap(k => [c[k], c.ancestry?.[k]].filter(Boolean).map(v => k + ':' + v));
    for (const r of rows) { const list = keys(r.candidate), first = find(list[0]); for (const k of list.slice(1)) parent.set(find(k), find(first)); }
    const buckets = new Map(); for (const r of rows) { const key = find(keys(r.candidate)[0]); if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push(r.candidate.candidateId); }
    return [...buckets.values()].map(ids => ({ groupId: 'p27-component-' + sha(json([...ids].sort())).slice(0, 16), candidateIds: [...ids].sort(),
        split: 'unassigned-development-only', fullRoutesPrefixesAndAugmentationsMustStayTogether: true })).sort((a, b) => a.groupId < b.groupId ? -1 : 1);
}
function sources() {
    const seen = new Map(); function visit(file) { if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(js|mjs)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1])); }
    visit(fileURLToPath(import.meta.url)); return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
}
function immutable(file, content, verifyOnly) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P27-immutable-mismatch: ' + file); }
    else if (verifyOnly) throw Error('P27-missing-frozen-file: ' + file); else writeFileSync(file, content, { flag: 'wx' });
}
export function verifyBalancedBatchManifest(directory) {
    const manifest = JSON.parse(readFileSync(resolve(directory, 'output-manifest.json'))), context = JSON.parse(readFileSync(resolve(directory, 'context-manifest.json')));
    if (sha(JSON.stringify(context)) !== manifest.planningContextHash) throw Error('P27-context-hash-mismatch');
    for (const [f, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(directory, f))) !== h) throw Error('P27-output-hash-mismatch: ' + f);
    return manifest;
}
export async function prepareBalancedBatch({ verifyOnly = false, ...unsupported } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(unsupported).length) throw Error('P27-invalid-options');
    const args = await loadBalancedBatchInputs(), generation = generateBalancedBatch(args), rows = generation.candidates;
    for (const r of rows) validateBatchCandidate(r, args);
    const lengths = [...new Set(rows.map(r => r.geometryAudit.functionalEntities))].sort((a, b) => a - b), groups = buildFutureLeakageGroups(rows);
    if (JSON.stringify(lengths) !== JSON.stringify(Array.from({ length: 11 }, (_, i) => i + 6))) throw Error('P27-incomplete-size-coverage');
    if (generation.independentRouteFamilies < 12 || rows.some(r => args.historicalCandidates.some(c => physicalLayoutSignature(c) === r.signature))) throw Error('P27-historical-duplicate-or-family-coverage');
    const batches = Array.from({ length: 4 }, (_, index) => {
        const entries = rows.filter(r => r.batchIndex === index), strata = entries.reduce((m, r) => (m[r.stratum] = (m[r.stratum] ?? 0) + 1, m), {});
        const intermediate = entries.filter(r => r.geometryAudit.intermediateTransfer).length;
        if (entries.length !== 30 || Object.values(strata).some(n => n !== 10) || intermediate !== 3) throw Error('P27-unbalanced-batch');
        return { batchIndex: index, candidateIds: entries.map(r => r.candidate.candidateId), strata, intermediateTransferCandidates: intermediate };
    });
    const context = { version: BATCH_VERSION, rootSeed: ROOT_SEED, inputManifestHashes: args.inputs, generationSHA256: sha(json(generation)),
        sourceHashes: sources(), physicsForFutureRuns: GENERAL_PHYSICS, rootPurpose: 'geometry-plan-and-transaction-implementation-not-physical-labels',
        runtime: { node: process.version, platform: process.platform, arch: process.arch }, batchExecutionAuthorized: false,
        gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
    const planningContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-balanced-batch/p27-v1', planningContextHash.slice(0, 16));
    if (existsSync(resolve(output, 'output-manifest.json'))) verifyBalancedBatchManifest(output);
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    const report = { version: BATCH_VERSION, planningContextHash, status: 'frozen-geometry-and-ledger-preparation-no-batch-physics',
        candidateCount: rows.length, strata: generation.strata, functionalEntityDistribution: rows.reduce((m, r) => (m[r.geometryAudit.functionalEntities] = (m[r.geometryAudit.functionalEntities] ?? 0) + 1, m), {}),
        conservativeRouteFamilies: generation.independentRouteFamilies, futureConnectedLineageGroups: groups.length, intermediateTransferCandidates: 12,
        batches, historicalPhysicalCandidateEntriesChecked: args.historicalCandidates.length, excludedHistoricalDuplicates: generation.rejected.filter(r => r.reason === 'historical-physical-layout-excluded').length,
        newPhysicalRuns: 0, completed: 0, notRun: 120, executionErrors: 0, interruptedUnresolved: 0,
        staticGates: { exact120: true, uniqueIds: true, uniqueRotationTranslationCanonicalLayouts: true, noHistoricalPhysicalDuplicates: true,
            geometryAndReleasePassed: true, all6To16SizesPresent: true, minimum12ConservativeFamilies: true, perBatch10PerStratumAnd3Transfers: true,
            lineageGroupsPreserved: true, oldHashesUnchanged: true, noNaNOrInfinity: true, noLabelsInvented: true },
        recoveryImplementation: 'append-only-results-and-claims-atomic-projections-see-crash-test-report',
        batchExecutionAdapterImplemented: false, batchExecutionAuthorized: false, readyForBulkRapier: false,
        splitCreated: false, sealedTestLabelsOpened: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false,
        limits: ['Reuse strata are equally represented; route lengths and independent families are not uniformly sampled.',
            '40 single-reuse and 40 multiple-reuse variants mainly belong to one lineage each. They are not 80 independent families.',
            'All 120 are static candidates, not new Rapier outcomes. Existing successful smoke labels are not copied.',
            'Process-exit recovery is tested separately; storage device failure and physical power-cut durability are not claimed.',
            'A batch execution adapter and controlled first batch remain the next stage; this command cannot launch Rapier.'] };
    const index = rows.map(r => json({ candidateId: r.candidate.candidateId, planningContextHash, runIndex: r.runIndex, batchIndex: r.batchIndex,
        stratum: r.stratum, taskFamilyId: r.candidate.taskFamilyId, routeFamilyId: r.candidate.routeFamilyId, routeLineageId: r.candidate.routeLineageId,
        geometryAudit: r.geometryAudit, runStatus: 'not-run', captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false })).join('');
    const files = { 'context-manifest.json': json(context), 'frozen-candidates.json': json(generation), 'run-plan.json': json({ rootSeed: ROOT_SEED, batches }),
        'future-lineage-groups.json': json(groups), 'candidate-index.jsonl': index, 'quality-report.json': json(report),
        'freeze-record.json': json({ planningContextHash, candidateIds: rows.map(r => r.candidate.candidateId), frozenBeforeNewLabels: true, physicalExecutionAuthorized: false, formalTrainingEligible: false }) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content, verifyOnly);
    const ledger = new DurablePhysicalLedger({ directory: resolve(output, 'planning-ledger'), contextHash: planningContextHash,
        candidateIds: rows.map(r => r.candidate.candidateId), purpose: 'planning-only-no-physical-execution', verifyOnly,
        validateRecord: () => { throw Error('P27-planning-ledger-refuses-physical-labels'); } });
    const view = ledger.recover().projection;
    if (JSON.stringify(view.counts) !== JSON.stringify({ 'not-run': 120 })) throw Error('P27-planning-ledger-contaminated');
    const ledgerFiles = ['plan.json', 'checkpoint.json', ...readdirSync(resolve(output, 'planning-ledger/views')).map(f => 'views/' + f)].map(f => 'planning-ledger/' + f);
    const manifest = { planningContextHash, files: Object.fromEntries([...Object.keys(files), ...ledgerFiles].map(f => [f, sha(readFileSync(resolve(output, f)))])) };
    immutable(resolve(output, 'output-manifest.json'), json(manifest), verifyOnly);
    if (JSON.stringify(sources()) !== JSON.stringify(context.sourceHashes) || JSON.stringify((await loadBalancedBatchInputs()).inputs) !== JSON.stringify(args.inputs)) throw Error('P27-input-changed-during-preparation');
    verifyBalancedBatchManifest(output); return { output, planningContextHash, report };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const args = process.argv.slice(2); if (args.length !== 1 || !['--prepare-only', '--verify-only'].includes(args[0])) throw Error('usage: node scripts/prepare-multilayer-balanced-batch.mjs --prepare-only|--verify-only');
        const r = await prepareBalancedBatch({ verifyOnly: args[0] === '--verify-only' }); console.log(JSON.stringify({ ...r, report: { ...r.report, batches: r.report.batches.map(b => ({ ...b, candidateIds: b.candidateIds.length })) } }, null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
