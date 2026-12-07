import { existsSync, mkdirSync, readFileSync, realpathSync } from 'node:fs';
import { resolve, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadCombinationPilot } from './run-reuse-landing-pilot.mjs';
import { P34_PROTECTED, P33_DIRECTORY } from './prepare-expanded-physical-source.mjs';
import { physicalLayoutSignature } from './lib/multilayer-batch-candidates.mjs';
import { buildFutureLeakageGroups } from './prepare-multilayer-balanced-batch.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { COUNTERFLOW_VERSION, COUNTERFLOW_SEED, COUNTERFLOW_FAMILY, generateCounterflowHoldout, validateCounterflowCandidate, counterflowWitnesses } from './lib/counterflow-holdout-preflight.mjs';

export const P35_PROTECTED = [...P34_PROTECTED, 'output/expanded-physical-graph-source/p34-v1/98720baefdc2ec42',
    'ml/data/expanded-physical-multichannel-graph/p34-v1/ba7ceae06bf95469'];
export const SEALED_ROLE = 'sealed-test-p35';
export const holdoutSnapshot = () => Object.fromEntries(P35_PROTECTED.map(d => [d, treeHashes(resolve(root, d))]));
export async function loadCounterflowInputs() {
    const base = await loadCombinationPilot(P33_DIRECTORY), currentRows = [...base.oldRows, ...base.parentDatasetRows, ...base.rows];
    const old = read(resolve(root, 'output/expanded-physical-graph-source/p34-v1/98720baefdc2ec42/graph-source.json'));
    if (currentRows.length !== 150 || JSON.stringify(old.assignments) !== JSON.stringify(base.reservation.assignments)) throw Error('P35-current150-roles-changed');
    return { ...base, currentRows, previousAssignments: old.assignments,
        history: [...base.historicalCandidates, ...currentRows.map(r => r.candidate)] };
}
export function reserveCounterflowRoles(generation, base) {
    const fresh = generation.candidates, ids = fresh.map(r => r.candidate.candidateId), newIds = new Set(ids);
    if (!generation.geometryComplete || fresh.length !== 12 || newIds.size !== 12 || new Set(fresh.map(r => r.signature)).size !== 12
        || generation.version !== COUNTERFLOW_VERSION || generation.seed !== COUNTERFLOW_SEED
        || generation.selectionUsesPhysicalLabels !== false || generation.newPhysicalRuns !== 0 || generation.gnnInvoked !== false) throw Error('P35-incomplete-or-untrusted-plan');
    const oldIds = new Set(base.history.map(c => c.candidateId)), oldLayouts = new Set(base.history.map(physicalLayoutSignature));
    if (ids.some(id => oldIds.has(id)) || fresh.some(r => oldLayouts.has(r.signature)) || base.history.some(c => counterflowWitnesses(c).length)) throw Error('P35-false-new-mechanism');
    const assignments = { ...base.previousAssignments }, groups = buildFutureLeakageGroups([...base.currentRows, ...fresh]);
    let freshComponents = 0;
    for (const g of groups) {
        const prior = g.candidateIds.filter(id => !newIds.has(id));
        if (g.candidateIds.some(id => newIds.has(id))) {
            if (prior.length) throw Error('P35-not-independent-connected-to-old-development'); freshComponents++;
            for (const id of g.candidateIds) assignments[id] = SEALED_ROLE;
        }
    }
    if (freshComponents !== 1 || Object.keys(assignments).length !== 162) throw Error('P35-single-new-family-required');
    for (const r of fresh) {
        const c = r.candidate, parent = c.ancestry?.candidateId;
        if (parent && (!newIds.has(parent) || assignments[parent] !== SEALED_ROLE)) throw Error('P35-mirror-parent-not-sealed-together');
    }
    if (Object.entries(base.previousAssignments).some(([id, role]) => assignments[id] !== role)) throw Error('P35-old-role-mutation');
    if (groups.some(g => new Set(g.candidateIds.map(id => assignments[id])).size !== 1)) throw Error('P35-existing-role-conflict');
    return { version: 'counterflow-sealed-role-reservation-p35-v1', assignments, groups: groups.map(g => ({ ...g,
        role: [...new Set(g.candidateIds.map(id => assignments[id]))].length === 1 ? assignments[g.candidateIds[0]] : 'conflict' })),
        currentDatasetCountsUnchanged: { train: 97, validation: 36, test: 17 }, newSealedCandidateCount: 12, newConnectedStructuralGroups: freshComponents,
        statisticalIndependenceProven: false, iidSampleCountClaimed: false, independentPaperTestClaimed: false,
        labelState: 'not-generated-not-opened', existing17TestNotUpgraded: true, newGraphDatasetCreated: false, formalTrainingEligible: false };
}
export async function prepareCounterflowHoldout({ verifyOnly = false, log = () => {}, ...unsupported } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(unsupported).length) throw Error('P35-preflight-only-no-run-training-or-parameter-overrides');
    const before = holdoutSnapshot(), base = await loadCounterflowInputs();
    log('几何搜索：不读取新标签，不运行Rapier，不调用GNN');
    const generation = generateCounterflowHoldout(base, base.history), reservation = reserveCounterflowRoles(generation, base);
    for (const row of generation.candidates) validateCounterflowCandidate(row, base);
    const sources = sourceTreeHashes(fileURLToPath(import.meta.url)), context = { version: COUNTERFLOW_VERSION, seed: COUNTERFLOW_SEED,
        generationSHA256: digest(json(generation)), reservationSHA256: digest(json(reservation)), sourceHashes: sources, protectedArtifacts: before,
        physicsForFutureOnly: base.context.physics, assetHashes: base.context.assetHashes, basinSHA256: digest(json(base.basinEvidence)),
        authorizedPhysicalTrials: 0, physicalRunCapabilityImplemented: false, inferenceOrTrainingAuthorized: false,
        newRole: SEALED_ROLE, oldP34GraphUnchanged: true, formalTrainingEligible: false };
    const contextHash = digest(json(context)), output = resolve(root, 'output/physical-counterflow-holdout/p35-v1', contextHash.slice(0, 16));
    if (JSON.stringify(holdoutSnapshot()) !== JSON.stringify(before)) throw Error('P35-protected-history-changed');
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    const freezeFile = resolve(output, 'pre-registration.json'), frozenAtUtc = existsSync(freezeFile) ? read(freezeFile).frozenAtUtc : new Date().toISOString();
    const distribution = values => values.reduce((m, v) => (m[v] = (m[v] ?? 0) + 1, m), {}), rows = generation.candidates;
    const quality = { version: COUNTERFLOW_VERSION, candidates: rows.length, notRun: rows.length, executionErrors: 0,
        captured: null, captureRate: null, labelsAvailable: 0, sealedRole: SEALED_ROLE,
        functionalEntities: distribution(rows.map(r => r.geometryAudit.functionalEntities)), plannedVisitsIncludingMK: distribution(rows.map(r => r.geometryAudit.visitsIncludingMK)),
        plannedReusedEntities: distribution(rows.map(r => r.geometryAudit.plannedReusedEntities.length)),
        modelCounts: distribution(rows.map(r => r.candidate.graph.entities[0].modelName)), mirrorPairs: rows.filter(r => r.candidate.ancestry).length,
        structuralGroups: reservation.newConnectedStructuralGroups, historicalGeometriesChecked: base.history.length,
        engineeringGates: { geometryRegistryRebuild: true, originalPortTolerances: true, distinctPhysicalHoles: true,
            releaseClearance: true, uniqueMKAndInventoryAndSupport: true, noOldCandidateOrFamilyRoleLeakage: true,
            oldObservedCounterflowMechanisms: 0, noLabelsGeneratedOrOpened: true, oldOutputsUnchanged: true },
        limitations: ['One structural family, not 12 independent experiments; mirrors stay together.',
            'Static registry/clearance is not physical completion; all outcomes unknown.',
            'Only final passive transfer to ground MK, not landing into a lower functional receiver.',
            'No claim of representative heldout coverage, statistical independence, model accuracy or paper-ready benchmark.'],
        readyForBoundedFuturePhysicalPilot: true, readyForTrustworthyGnnBenchmark: false, newPhysicalTrials: 0, optimizerSteps: 0, formalTrainingEligible: false };
    const files = { 'context-manifest.json': json(context), 'frozen-candidates.json': json(generation), 'sealed-role-reservation.json': json(reservation),
        'pre-registration.json': json({ contextHash, frozenAtUtc, labelsAvailable: 0, labelState: reservation.labelState,
            authorizedPhysicalTrials: 0, newRole: SEALED_ROLE, candidateIds: generation.candidates.map(r => r.candidate.candidateId),
            futureOpeningRequiresSeparateVersionedProtocol: true, formalTrainingEligible: false }), 'quality-report.json': json(quality) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ contextHash, files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])) }), verifyOnly);
    return { output: relative(root, output).replaceAll('\\', '/'), contextHash, quality };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const a = process.argv.slice(2); if (a.length > 1 || a.some(v => v !== '--verify-only')) throw Error('usage: node scripts/prepare-counterflow-holdout.mjs [--verify-only]');
        console.log(JSON.stringify(await prepareCounterflowHoldout({ verifyOnly: a.includes('--verify-only'), log: console.error }), null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
