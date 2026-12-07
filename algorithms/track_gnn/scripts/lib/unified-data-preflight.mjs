import { supportedChannelModes, validateChannelWalk } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createUnifiedContract, UNIFIED_OBSERVER_VERSION, UNIFIED_LABEL_VERSION } from '../../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';
import { GENERAL_PHYSICS } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';

export const P40_SEED = 20261022;
export const P40_VERSION = 'unified-physical-data-preflight-p40-v1';
export const COVERAGE_REQUIREMENTS = Object.freeze([
    'ordered-top-contact', 'upper-to-lower-different-hole', 'multiple-entity-reuse',
    'registered-drop-to-ground-receiver', 'reuse-before-lower-ground-receiver', 'long-route-14-to16'
]);
const directions = [[1, 0], [0, 1], [-1, 0], [0, -1]], angles = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
const stock = Object.freeze({ '1.glb': 16, '2.glb': 16, '4.glb': 16, '5.glb': 8, '6.glb': 8, '7.glb': 8, '8.glb': 8, 'MK.glb': 1 });
const mode = (model, from, to) => angles.flatMap(rotation => supportedChannelModes({ modelName: model, rotation }))
    .find(m => m.inputTravelDir === from && (to === null ? m.terminal : m.entryLane === 'top' && m.outputDir === to));

export function canonicalOpenTurnWord(word) {
    if (!/^[LR]*$/.test(word)) throw Error('P40-invalid-turn-word');
    const mirror = s => [...s].map(c => c === 'L' ? 'R' : 'L').join('');
    return [word, mirror(word), [...word].reverse().join(''), mirror([...word].reverse().join(''))].sort()[0];
}

export function generateSeedCandidates(args, historicalCandidates = []) {
    const old = new Set(historicalCandidates.map(physicalLayoutSignature)), signatures = new Set(), rows = [], rejected = [];
    for (let length = 6; length <= 16; length++) for (let profile = 0; profile < 3; profile++) {
        const entities = [], wanted = []; let col = 1, row = 1, incoming = 0, turnWord = '';
        const layer = profile === 2 ? 1 : 0;
        for (let i = 0; i < length - 1; i++) {
            let delta = 0;
            if (i > 0 && profile === 1 && i === Math.floor((length - 1) / 2)) delta = 1;
            if (i > 0 && profile === 2 && i % 2 === 1) delta = incoming === 0 ? 1 : 3;
            const output = (incoming + delta) % 4;
            const modelName = delta ? ['5.glb', '6.glb', '7.glb', '8.glb'][(P40_SEED + length + i) % 4] : i % 2 ? '4.glb' : '2.glb';
            const m = mode(modelName, incoming, output); if (!m) throw Error('P40-unregistered-mode');
            const instanceId = 'e' + i; entities.push({ instanceId, modelName, col, row, layer, rotation: m.rotation });
            wanted.push({ instanceId, modeId: m.id }); if (delta) turnWord += delta === 1 ? 'R' : 'L';
            col += directions[output][0]; row += directions[output][1]; incoming = output;
        }
        const mk = mode('MK.glb', incoming, null); entities.push({ instanceId: 'mk', modelName: 'MK.glb', col, row, layer, rotation: mk.rotation });
        const functional = [...entities];
        if (layer) for (const e of functional) entities.push({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 });
        const graph = buildNonuniformPhysicalGraph({ entities, inventory: stock, workspace: { cols: 18, rows: 18, layers: 2 } }, args.evidence);
        const walk = wanted.map(w => graph.nodes.find(n => n.instanceId === w.instanceId && n.modeId === w.modeId)?.channelId);
        const end = graph.nodes.find(n => n.instanceId === 'mk' && n.terminal);
        if (walk.some(id => !id) || !end) throw Error('P40-missing-selected-channel');
        validateChannelWalk(graph, [...walk, end.channelId]);
        const taskInput = { inventory: graph.inventory, workspace: graph.workspace, startModel: graph.nodes.find(n => n.channelId === walk[0]).modelName,
            startMode: graph.nodes.find(n => n.channelId === walk[0]).modeId, initialization: 'frozen-baseline-above-GLB-bounds' };
        // Match the OLD task identity recipe. Never launder a matching old task by renaming it.
        const taskFamilyId = 'p27-task-' + hash(taskInput).slice(0, 16);
        const body = { graph, walk, endChannelId: end.channelId, terminalTransfer: { type: 'contact' },
            taskId: taskFamilyId + '-development', taskFamilyId,
            routeFamilyId: 'p40-open-top-seed-cohort-family', routeLineageId: 'p40-open-top-seed-cohort-lineage',
            ancestry: null, recipe: { rootSeed: P40_SEED, kind: 'from-scratch-open-top-seed-only', profile, length, turnWord },
            generationPurpose: 'geometry-seed-preflight-not-complex-training-set', trainingEligible: false, formalTrainingEligible: false };
        const candidate = { version: P40_VERSION, candidateId: 'p40-' + hash(body).slice(0, 20), ...body };
        const signature = physicalLayoutSignature(candidate);
        if (old.has(signature) || signatures.has(signature)) { rejected.push({ length, profile, reason: 'historical-or-current-layout-duplicate' }); continue; }
        const contract = createUnifiedContract(candidate, args.basinEvidence), release = auditPhysicalRelease(candidate, args.root);
        if (release.status !== 'reference-clearance-compatible') throw Error('P40-release-pending');
        signatures.add(signature);
        rows.push({ candidate, release, signature, structuralShapeKey: canonicalOpenTurnWord(turnWord),
            semanticInput: contract.semanticInput, geometryAudit: { functionalEntities: length, visitsIncludingMK: walk.length + 1,
                supportEntities: entities.length - length, plannedReusedEntities: contract.plannedReusedEntities,
                betweenBaseLayerTransfers: 0, geometryStatus: 'geometry-verified', physicsVerified: false },
            reservedRole: 'unassigned-before-labels-no-training', runStatus: 'not-run', captureLabel: null, labelMask: false, formalTrainingEligible: false });
    }
    return { rows, rejected, historicalGeometryEntriesChecked: historicalCandidates.length,
        conservativeNewLineageCohorts: rows.length ? 1 : 0, independentStatisticalTasksClaimed: 0 };
}

export function coverageReport(rows) {
    const n = key => rows.filter(r => key(r)).length;
    const coverage = { 'ordered-top-contact': n(r => r.candidate.terminalTransfer.type === 'contact'),
        'upper-to-lower-different-hole': n(r => r.geometryAudit.plannedReusedEntities.length > 0),
        'multiple-entity-reuse': n(r => r.geometryAudit.plannedReusedEntities.length > 1),
        'registered-drop-to-ground-receiver': n(r => r.candidate.intermediateTransfers?.length > 0),
        'reuse-before-lower-ground-receiver': n(r => r.candidate.intermediateTransfers?.length > 0 && r.geometryAudit.plannedReusedEntities.length > 1),
        'long-route-14-to16': n(r => r.geometryAudit.functionalEntities >= 14) };
    return { version: P40_VERSION, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        physics: GENERAL_PHYSICS, candidateCount: rows.length, byMechanism: coverage,
        missingMechanisms: COVERAGE_REQUIREMENTS.filter(k => !coverage[k]), coverageComplete: COVERAGE_REQUIREMENTS.every(k => coverage[k] > 0),
        actualIndependentFamiliesEstablished: false, allNewCandidatesNotRun: rows.every(r => r.runStatus === 'not-run' && r.captureLabel === null && !r.labelMask),
        physicalLabels: 0, authorizedRapierRuns: 0, readyForBulkPhysics: false, readyForTraining: false,
        rolesFrozen: false, splitNotCreated: true, tensorConverterImplemented: false, formalTrainingEligible: false,
        nextRequiredGates: ['new-reuse-and-landing-geometries-not-heldout-descendants', 'task-and-ancestry-role-audit-before-labels',
            'runtime-adapter-plus-small-real-Rapier-smoke', 'full-trajectory-new-contract-replay', 'new-graph-codec-for-static-transition-input'] };
}
