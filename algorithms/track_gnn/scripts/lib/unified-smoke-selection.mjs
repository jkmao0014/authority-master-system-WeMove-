import { hash } from './multilayer-batch-candidates.mjs';

export const SMOKE_VERSION = 'stratified-unified-real-smoke-p42-v1';
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
export function selectUnifiedSmoke(generation) {
    const strata = [
        ['straight-fed-curved-return', 'train-new', 2], ['straight-fed-curved-return', 'validation-new', 2],
        ['reuse-before-lower-ground-receiver', 'train-new', 4],
        ['registered-drop-to-ground-receiver', 'train-new', 2], ['registered-drop-to-ground-receiver', 'validation-new', 2]
    ];
    const selected = [], notes = [];
    for (const [mechanism, role, count] of strata) {
        const pool = generation.rows.filter(r => r.candidate.mechanism === mechanism && r.reservedRole === role)
            .sort((a, b) => a.geometryAudit.functionalEntities - b.geometryAudit.functionalEntities
                || cmp(hash([20261022, a.candidate.candidateId]), hash([20261022, b.candidate.candidateId])));
        if (pool.length < count) throw Error('P42-smoke-stratum-missing');
        // Alternate shortest/longest, preferring a new root until roots run out.
        const used = new Set();
        for (let i = 0; i < count; i++) {
            const candidates = i % 2 ? [...pool].reverse() : pool;
            const next = candidates.find(r => !used.has(r.structuralRootId)) ?? candidates[0];
            selected.push(next); used.add(next.structuralRootId); pool.splice(pool.indexOf(next), 1);
        }
        notes.push({ mechanism, role, planned: count, sourceCandidates: pool.length + count });
    }
    if (selected.length !== 12 || new Set(selected.map(r => r.candidate.candidateId)).size !== 12) throw Error('P42-smoke-selection-count');
    return { version: SMOKE_VERSION, rows: selected.map((row, runIndex) => ({ ...row, runIndex })), strata: notes,
        unselectedCandidateIds: generation.rows.filter(r => !selected.some(s => s.candidate.candidateId === r.candidate.candidateId)).map(r => r.candidate.candidateId),
        selectionUsesOutcomes: false, selectionUsesGnn: false, sourceRolesUnchanged: true, formalTrainingEligible: false };
}
