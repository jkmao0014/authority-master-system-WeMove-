import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createReuseLandingContract, LOWER_LANDING_INTERFACE } from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { buildFutureLeakageGroups } from '../prepare-multilayer-balanced-batch.mjs';

export const COMBINATION_VERSION = 'reuse-then-ground-route-p33-v1';
export function generateReuseLandingCandidates(base) {
    // Select by the already-frozen GEOMETRY mechanism only, never by outcomes.
    const parents = base.rows.filter(r => r.candidate.mechanism === 'straight-fed-curved-return');
    if (parents.length !== 6) throw Error('P33-six-frozen-parent-geometries-required');
    const candidates = parents.map((parentRow, runIndex) => {
        const parent = parentRow.candidate, source = parent.graph.nodes.find(n => n.channelId === parent.walk.at(-1)), direction = source.mode.outputDir, dx = direction === 0 ? 1 : -1;
        if (![0, 2].includes(direction)) throw Error('P33-source-direction');
        const functional = parent.graph.entities.filter(e => e.modelName !== '1.glb' && e.modelName !== 'MK.glb');
        const rotation = direction === 0 ? 0 : Math.PI;
        for (const [offset, instanceId, modelName] of [[1, 'receiver', '4.glb'], [2, 'ground-straight', '2.glb'], [3, 'mk', 'MK.glb']]) {
            const col = source.placement.col + dx * offset, row = source.placement.row;
            if (parent.graph.entities.some(e => e.modelName !== 'MK.glb' && e.col === col && e.row === row)) throw Error('P33-tail-column-not-free');
            functional.push({ instanceId, modelName, col, row, layer: 0, rotation });
        }
        const entities = [...functional, ...parent.graph.entities.filter(e => e.modelName === '1.glb')];
        const graph = buildNonuniformPhysicalGraph({ entities, inventory: parent.graph.inventory, workspace: parent.graph.workspace }, base.evidence);
        const node = id => graph.nodes.find(n => n.instanceId === id && (n.terminal || n.mode.entryLane === 'top' && n.mode.inputTravelDir === direction && n.mode.outputDir === direction));
        const receiver = node('receiver'), straight = node('ground-straight'), end = node('mk');
        if (!receiver || !straight || !end || end.mode.inputTravelDir !== direction) throw Error('P33-tail-modes');
        const body = { graph, walk: [...parent.walk, receiver.channelId, straight.channelId], endChannelId: end.channelId, terminalTransfer: { type: 'contact' },
            intermediateTransfers: [{ from: parent.walk.at(-1), to: receiver.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier',
                hardConstraintPassed: null, interfaceVersion: LOWER_LANDING_INTERFACE }],
            taskId: parent.taskId, taskFamilyId: parent.taskFamilyId, routeFamilyId: parent.routeFamilyId, routeLineageId: parent.routeLineageId,
            ancestry: { candidateId: parent.candidateId, taskFamilyId: parent.taskFamilyId, routeFamilyId: parent.routeFamilyId, routeLineageId: parent.routeLineageId,
                relationship: 'exact-P32-ordered-prefix-derived-not-independent-test' },
            recipe: { kind: 'reuse-prefix-then-adjacent-ground-receiver-straight-MK', parentCandidateId: parent.candidateId, prefixWalkSHA256: hash(parent.walk) },
            mechanism: 'reuse-before-lower-functional-route', generationPurpose: 'development-combination-pilot-not-new-independent-family', trainingEligible: false, formalTrainingEligible: false };
        const candidate = { version: COMBINATION_VERSION, candidateId: 'p33-' + hash(body).slice(0, 20), ...body };
        const contract = createReuseLandingContract(candidate, base.basinEvidence), release = auditPhysicalRelease(candidate, base.root);
        if (release.status !== 'reference-clearance-compatible') throw Error('P33-release-pending');
        return { candidate, release, signature: physicalLayoutSignature(candidate), runIndex,
            geometryAudit: { functionalEntities: functional.length, supportEntities: entities.length - functional.length, visitsIncludingMK: candidate.walk.length + 1,
                plannedReusedEntities: contract.plannedReusedEntities, plannedNonMKBaseLayers: [0, 1], interfaceVersion: LOWER_LANDING_INTERFACE,
                geometryStatus: 'contact-prefix-and-suffix-verified-passive-transfer-pending-Rapier', physicsVerified: false },
            runStatus: 'not-run', captureLabel: null, labelMask: false };
    });
    if (new Set(candidates.map(r => r.signature)).size !== 6) throw Error('P33-duplicate-layout');
    return { version: COMBINATION_VERSION, candidates, selectionUsesLabels: false, newIndependentFamilies: 0, physicalRuns: 0, gnnInvoked: false, formalTrainingEligible: false };
}
export function validateReuseLandingCandidate(row, base) {
    const parent = base.parentRows.find(r => r.candidate.candidateId === row.candidate.ancestry?.candidateId);
    if (!parent) throw Error('P33-unknown-parent');
    // Reconstruct all six children using geometry only; compare this exact body,
    // metadata, original family and prefix. No alias renaming or parent laundering.
    const regenerated = generateReuseLandingCandidates({ ...base, rows: base.parentRows }).candidates.find(r => r.candidate.ancestry.candidateId === parent.candidate.candidateId);
    if (JSON.stringify(regenerated) !== JSON.stringify(row)) throw Error('P33-frozen-child-geometry-or-ancestry-mismatch');
    return true;
}
export function inheritReuseLandingRoles(base, freshRows) {
    const oldRows = [...base.oldRows, ...base.parentDatasetRows], prior = base.parentReservation.assignments, assignments = {}, groups = [];
    if (oldRows.length !== 144 || freshRows.length !== 6 || Object.keys(prior).length !== 144) throw Error('P33-role-scope');
    const all = [...oldRows, ...freshRows], ids = all.map(r => r.candidate.candidateId);
    if (new Set(ids).size !== 150) throw Error('P33-role-duplicate-ids');
    for (const group of buildFutureLeakageGroups(all)) {
        const roles = [...new Set(group.candidateIds.map(id => prior[id]).filter(Boolean))];
        if (roles.length !== 1) throw Error('P33-role-conflict-or-new-component-no-auto-resplit');
        for (const id of group.candidateIds) assignments[id] = roles[0];
        groups.push({ ...group, split: roles[0] });
    }
    if (Object.entries(prior).some(([id, role]) => assignments[id] !== role) || freshRows.some(r => assignments[r.candidate.candidateId] !== 'validation')) throw Error('P33-role-changed');
    return { version: 'inherited-family-roles-p33-v1', assignments, groups, newIndependentComponents: 0, newModelTestSetClaimed: false,
        prospectiveCounts: Object.values(assignments).reduce((m, role) => (m[role] = (m[role] ?? 0) + 1, m), {}),
        oldRolesUnchanged: true, rolesInheritedBeforeNewLabels: true, newGraphDatasetCreated: false, formalTrainingEligible: false };
}
