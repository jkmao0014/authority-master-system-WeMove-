import { buildFutureLeakageGroups } from '../prepare-multilayer-balanced-batch.mjs';

// Reservation for a FUTURE development graph version. Never mutates P30's split,
// and never reads physical outcomes. A connected component is indivisible.
export function reserveDevelopmentTaskRoles(oldRows, newRows, priorAssignments) {
    const allRows = [...oldRows, ...newRows], ids = allRows.map(r => r.candidate.candidateId), byId = new Map(allRows.map(r => [r.candidate.candidateId, r]));
    if (new Set(ids).size !== ids.length || Object.keys(priorAssignments).length !== 120
        || Object.keys(priorAssignments).some(id => !byId.has(id))) throw Error('P32-invalid-reservation-input');
    const newIds = new Set(newRows.map(r => r.candidate.candidateId)), assignments = {}, groups = [];
    for (const group of buildFutureLeakageGroups(allRows)) {
        const roles = [...new Set(group.candidateIds.map(id => priorAssignments[id]).filter(Boolean))];
        if (roles.length > 1 || roles.some(role => !['train', 'validation', 'test'].includes(role))) throw Error('P32-existing-split-conflict-stop-no-auto-resplit');
        const novel = group.candidateIds.every(id => newIds.has(id));
        if (!roles.length && (!novel || !group.candidateIds.every(id => byId.get(id).candidate.mechanism === 'straight-fed-curved-return'))) throw Error('P32-unregistered-new-component');
        // Predeclared before the new labels: one novel mechanism goes to validation,
        // NOT whichever split improves class balance after simulation.
        const role = roles[0] ?? 'validation';
        for (const id of group.candidateIds) assignments[id] = role;
        groups.push({ ...group, split: role, newOnlyComponent: novel, inheritedRole: Boolean(roles.length) });
    }
    if (Object.entries(priorAssignments).some(([id, role]) => assignments[id] !== role)) throw Error('P32-old-role-changed');
    const novelGroups = groups.filter(g => g.newOnlyComponent);
    if (novelGroups.length !== 1 || novelGroups[0].candidateIds.length !== 6 || newRows.length !== 12) throw Error('P32-wrong-new-component-count');
    return { version: 'family-role-reservation-p32-v1', assignments, groups,
        reservedCounts: Object.values(assignments).reduce((m, role) => (m[role] = (m[role] ?? 0) + 1, m), {}),
        newOnlyDisconnectedComponents: 1, newOnlyCandidates: 6, existingRolesUnchanged: true, newPhysicalLabelsUsedForReservation: false,
        newRoleRule: 'novel-straight-fed-curved-return-component-to-development-validation-before-labels',
        existingP30SplitRewritten: false, newGraphDatasetCreated: false, independentPaperTestClaimed: false,
        prospectiveDevelopmentOnly: true, trainingEligible: false, formalTrainingEligible: false };
}
