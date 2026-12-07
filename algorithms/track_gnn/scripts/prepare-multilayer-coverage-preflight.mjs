import { readFileSync, writeFileSync, mkdirSync, existsSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { loadP6Evidence } from './run-closed-physical-reuse.mjs';
import { freezeMultilayerExperimentProtocol } from './freeze-multilayer-experiment-protocol.mjs';
import { generateCoveragePreflight, validateCoverageRow, COVERAGE_VERSION } from './lib/multilayer-coverage-preflight.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const P23_PARENT = 'output/physical-multilayer-observer/v1/0b54666225030467';
const basinFile = 'output/physical-reuse-development/v1/e6a86c54ff8b3df1/MK-geometry-evidence.json';
const sha = b => createHash('sha256').update(b).digest('hex'), json = v => JSON.stringify(v) + '\n', read = f => JSON.parse(readFileSync(f));
export function assertFiniteTree(value) {
    if (typeof value === 'number' && !Number.isFinite(value)) throw Error('P24-nonfinite-number');
    if (value && typeof value === 'object') for (const v of Object.values(value)) assertFiniteTree(v);
}
export function verifyCoverageManifest(output) {
    const manifest = read(resolve(output, 'output-manifest.json')), context = read(resolve(output, 'context-manifest.json'));
    if (sha(JSON.stringify(context)) !== manifest.geometryContextHash) throw Error('P24-context-hash-mismatch');
    for (const [file, expected] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(output, file))) !== expected) throw Error('P24-output-hash-mismatch: ' + file);
    if (!['context-manifest.json', 'coverage-preflight.json', 'candidate-index.jsonl', 'quality-report.json', 'freeze-record.json'].every(f => Object.hasOwn(manifest.files, f))) throw Error('P24-manifest-required-file-missing');
    return manifest;
}
export function loadCoverageParent() {
    const directory = resolve(root, P23_PARENT), manifest = read(resolve(directory, 'output-manifest.json')), context = read(resolve(directory, 'context-manifest.json'));
    if (sha(JSON.stringify(context)) !== manifest.physicalContextHash || !manifest.physicalContextHash.startsWith('0b54666225030467')) throw Error('P24-parent-context-mismatch');
    for (const [file, expected] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(directory, file))) !== expected) throw Error('P24-parent-output-changed: ' + file);
    for (const [file, expected] of Object.entries(context.sourceHashes)) if (sha(readFileSync(resolve(root, file))) !== expected) throw Error('P24-parent-source-changed: ' + file);
    for (const [model, expected] of Object.entries(context.assetHashes)) if (sha(readFileSync(resolve(root, 'assets/models/edited', model))) !== expected) throw Error('P24-parent-asset-changed: ' + model);
    return { prior: read(resolve(directory, 'geometry-preflight.json')), parentPhysicalContextHash: manifest.physicalContextHash,
        parentManifestSHA256: sha(readFileSync(resolve(directory, 'output-manifest.json'))), parentGeometrySHA256: manifest.files['geometry-preflight.json'],
        parentSources: context.sourceHashes, assetHashes: context.assetHashes };
}
function sources() {
    const seen = new Map();
    function visit(file) {
        if (seen.has(file)) return; const bytes = readFileSync(file); seen.set(file, sha(bytes));
        if (/\.(mjs|js)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(fileURLToPath(import.meta.url));
    return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
}
function immutable(file, content, verifyOnly) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('P24-immutable-mismatch: ' + file); }
    else if (verifyOnly) throw Error('P24-missing-frozen-file: ' + file);
    else writeFileSync(file, content, { flag: 'wx' });
}
export function prepareCoveragePreflight({ verifyOnly = false, ...unsupported } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(unsupported).length) throw Error('P24-invalid-options');
    const protocol = freezeMultilayerExperimentProtocol({ verifyOnly: true }), parent = loadCoverageParent(), evidence = loadP6Evidence(), basinEvidence = read(resolve(root, basinFile));
    const generation = generateCoveragePreflight({ prior: parent.prior, evidence, basinEvidence, root }); assertFiniteTree(generation);
    const validations = generation.candidates.map(r => validateCoverageRow(r, { evidence, basinEvidence, root }));
    if (new Set(validations.map(v => v.candidateId)).size !== validations.length) throw Error('P24-duplicate-candidate');
    const parentIds = new Set(parent.prior.candidates.map(r => r.candidate.candidateId));
    if (validations.some(v => parentIds.has(v.candidateId))) throw Error('P24-parent-id-replaced');
    const familyMap = new Map(parent.prior.families.map(f => [f.routeFamilyId, f]));
    for (const { candidate: c } of generation.candidates) {
        const f = familyMap.get(c.routeFamilyId);
        if (!f || c.routeLineageId !== f.routeLineageId || c.taskId !== f.taskId || c.taskFamilyId !== f.taskFamilyId
            || JSON.stringify(c.graph.inventory) !== JSON.stringify(f.inventory)) throw Error('P24-lineage-or-task-drift');
    }
    const context = { version: COVERAGE_VERSION, protocolSHA256: protocol.protocolSHA256,
        parentDirectory: P23_PARENT, parentManifestSHA256: parent.parentManifestSHA256, parentGeometrySHA256: parent.parentGeometrySHA256,
        parentPhysicalContextHash: parent.parentPhysicalContextHash, evidenceContextHash: evidence.evidenceContextHash,
        basinFile, basinSHA256: sha(readFileSync(resolve(root, basinFile))), physicsForFutureTrials: GENERAL_PHYSICS,
        sourceHashes: sources(), assetHashes: parent.assetHashes, generationSHA256: sha(json(generation)),
        runtime: { node: process.version, platform: process.platform, arch: process.arch },
        physicalExecutionAuthorized: false, first120BatchAuthorized: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
    const geometryContextHash = sha(JSON.stringify(context)), output = resolve(root, 'output/physical-multilayer-coverage/p24-v1', geometryContextHash.slice(0, 16));
    if (existsSync(resolve(output, 'output-manifest.json'))) verifyCoverageManifest(output);
    const allRows = [...parent.prior.candidates, ...generation.candidates];
    const distribution = rows => rows.reduce((m, r) => (m[r.geometryAudit.functionalEntities] = (m[r.geometryAudit.functionalEntities] ?? 0) + 1, m), {});
    const strata = rows => rows.reduce((m, r) => { const n = r.geometryAudit.plannedReusedEntities.length; m[n === 0 ? 'noReuse' : n === 1 ? 'oneReusedEntity' : 'multipleReusedEntities']++; return m; }, { noReuse: 0, oneReusedEntity: 0, multipleReusedEntities: 0 });
    const gates = { uniqueCandidateIds: true, originalGeometryAndPortGates: true, originalReleaseAudit: true, exactEntityCounts: true,
        noNonfiniteNumbers: true, inheritedFamiliesAndInventory: true, unchangedParentHashes: true, noInventedPhysicalLabels: true,
        twelveParentStructuralFamilies: familyMap.size === 12, sizes13To16: [13, 14, 15, 16].every(n => validations.some(v => v.functional === n)),
        singleReuseCoverage: allRows.some(r => r.geometryAudit.plannedReusedEntities.length === 1),
        full6To16SizeCoverage: Array.from({ length: 11 }, (_, i) => i + 6).every(n => allRows.some(r => r.geometryAudit.functionalEntities === n)),
        actualCrossBaseLayerTraversalCoverage: false, fixed120RunPlanFrozen: false, crashRecoveryValidatedForPhysicalBatch: false };
    const report = { version: COVERAGE_VERSION, geometryContextHash, stageStatus: 'partial-coverage-progress-not-ready-for-120',
        newGeometryCandidates: generation.candidates.length, newCountDistribution: distribution(generation.candidates),
        referencedParentGeometryCandidates: parent.prior.candidates.length, combinedFamilyCandidates: allRows.length,
        combinedCountDistributionExcludingInterfaceControl: distribution(allRows), combinedStrata: strata(allRows),
        independentStructuralFamilies: familyMap.size, newIndependentStructuralFamilies: 0,
        separateParentInterfaceControl: { functionalEntities: 6, countedAsIndependentFamily: false, file: P23_PARENT + '/straight-interface-control.json' },
        singleReuseSearches: generation.log.filter(r => Object.hasOwn(r, 'expanded')).length,
        singleReuseExpanded: generation.log.reduce((s, r) => s + (r.expanded ?? 0), 0),
        releasePending: generation.releaseAudits.filter(r => r.status !== 'reference-clearance-compatible').map(r => ({ modelName: r.modelName, modeId: r.modeId, referenceClearanceGLB: r.referenceClearanceGLB, minimumAllowedClearanceGLB: r.minimumAllowedClearanceGLB })),
        gates, newPhysicalRuns: 0, physicalLabelsCopiedIntoNewContext: 0, newNotRun: generation.candidates.length,
        oldThirtySecondAndP23PhysicalResultsUnchanged: true, splitCreated: false, lineageInheritedAcrossVersions: true,
        sealedTestLabelsOpened: false, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false, readyFor120PhysicalBatch: false,
        limitations: ['No single-reused-entity candidate found in this fixed grammar and bounded search; this does not prove impossibility.',
            '5-8 top-curve releases remain pending under unchanged initialization; their static failures are not physical labels.',
            '13-16 entity variants are descendants of the existing 12 families, not 48 independent families.',
            'All new candidates are not-run. Geometry and release clearance do not establish Rapier or reality capture.',
            'Functional contact visits remain on base layer 1; ground supports do not demonstrate cross-base-layer traversal.',
            'The 120-candidate balanced run plan and crash recovery gates remain pending.'] };
    const index = generation.candidates.map(r => json({ candidateId: r.candidate.candidateId, geometryContextHash, taskId: r.candidate.taskId,
        taskFamilyId: r.candidate.taskFamilyId, routeFamilyId: r.candidate.routeFamilyId, routeLineageId: r.candidate.routeLineageId,
        geometryAudit: r.geometryAudit, runStatus: 'not-run', captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false })).join('');
    const files = { 'context-manifest.json': json(context), 'coverage-preflight.json': json(generation), 'candidate-index.jsonl': index,
        'quality-report.json': json(report), 'freeze-record.json': json({ geometryContextHash, candidateIds: validations.map(v => v.candidateId),
            parentPhysicalContextHash: parent.parentPhysicalContextHash, physicalExecutionAuthorized: false, frozenBeforePhysicalLabels: true, formalTrainingEligible: false }) };
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    for (const [file, content] of Object.entries(files)) immutable(resolve(output, file), content, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ geometryContextHash, files: Object.fromEntries(Object.entries(files).map(([f, bytes]) => [f, sha(bytes)])) }), verifyOnly);
    if (JSON.stringify(sources()) !== JSON.stringify(context.sourceHashes) || loadCoverageParent().parentManifestSHA256 !== parent.parentManifestSHA256) throw Error('P24-input-changed-during-run');
    freezeMultilayerExperimentProtocol({ verifyOnly: true }); verifyCoverageManifest(output);
    return { output, geometryContextHash, report };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const args = process.argv.slice(2); if (args.length !== 1 || !['--prepare-only', '--verify-only'].includes(args[0])) throw Error('usage: node scripts/prepare-multilayer-coverage-preflight.mjs --prepare-only|--verify-only');
        console.log(JSON.stringify(prepareCoveragePreflight({ verifyOnly: args[0] === '--verify-only' }), null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
