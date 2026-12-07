export const SEALED_PHYSICS_VERSION = 'counterflow-blind-real-rapier-labeling-p36-v1';
export const SEALED_ROLE = 'sealed-test-p35';
export function authorizeSealedPurpose(purpose) {
    // Procedural boundary, NOT an encryption/OS permission boundary. The physical
    // engine and integrity QA must read labels; model selection/analysis must not.
    if (!['physical-labeling', 'integrity-qa'].includes(purpose)) throw Error('P36-sealed-label-access-denied');
    return true;
}
export function fixedPairedOrder(rows) {
    if (rows.length !== 12 || new Set(rows.map(r => r.candidate.candidateId)).size !== 12) throw Error('P36-exact12-required');
    const roots = rows.filter(r => r.candidate.ancestry === null), children = rows.filter(r => r.candidate.ancestry);
    if (roots.length !== 6 || children.length !== 6) throw Error('P36-six-mirror-pairs-required');
    const result = [];
    for (const root of roots) {
        const mirrors = children.filter(r => r.candidate.ancestry.candidateId === root.candidate.candidateId);
        if (mirrors.length !== 1) throw Error('P36-mirror-parent-mismatch'); result.push(root.candidate.candidateId, mirrors[0].candidate.candidateId);
    }
    if (new Set(result).size !== 12) throw Error('P36-order-duplicates');
    return result;
}
export function choosePendingIds(order, projection, maxNew) {
    if (!Number.isInteger(maxNew) || maxNew < 1 || maxNew > 4) throw Error('P36-batch-cap-1-to4');
    if (projection.rows.length !== order.length || new Set(projection.rows.map(r => r.candidateId)).size !== order.length
        || projection.rows.some(r => !order.includes(r.candidateId))) throw Error('P36-progress-identity-mismatch');
    if (projection.rows.some(r => r.runStatus === 'interrupted-unresolved')) throw Error('P36-unresolved-claim-no-auto-rerun');
    if (projection.rows.some(r => r.runStatus === 'execution-error')) throw Error('P36-preserved-execution-error-needs-diagnosis');
    if (projection.rows.some(r => !['completed', 'not-run'].includes(r.runStatus))) throw Error('P36-unknown-run-status');
    const pending = new Set(projection.rows.filter(r => r.runStatus === 'not-run').map(r => r.candidateId));
    return order.filter(id => pending.has(id)).slice(0, maxNew);
}
export function publicSealedProgress(order, projection, physicalContextHash) {
    // Explicit allowlist: never spread raw projection rows, records or evaluations.
    if (projection.rows.length !== order.length || new Set(projection.rows.map(r => r.candidateId)).size !== order.length
        || projection.rows.some(r => !order.includes(r.candidateId))) throw Error('P36-public-progress-identity');
    const rows = order.map(candidateId => ({ candidateId, runStatus: projection.rows.find(r => r.candidateId === candidateId).runStatus }));
    const count = s => rows.filter(r => r.runStatus === s).length;
    if (rows.some(r => !['completed', 'not-run', 'execution-error', 'interrupted-unresolved'].includes(r.runStatus))) throw Error('P36-public-progress-status');
    const completed = count('completed'), errors = count('execution-error'), notRun = count('not-run'), unresolved = count('interrupted-unresolved');
    return { version: SEALED_PHYSICS_VERSION, physicalContextHash, planned: order.length, completed, notRun,
        executionErrors: errors, interruptedUnresolved: unresolved, physicalComplete: completed === order.length && errors === 0 && unresolved === 0,
        labelsGenerated: completed, labelRole: SEALED_ROLE, modelTestOpened: false, evaluationMetricsPublished: false,
        labelIntegrityQaReadsAllowed: true, modelSelectionOrTrainingLabelAccessAllowed: false,
        protectionLevel: 'procedural-version-and-tooling-isolation-not-encryption-or-OS-access-control',
        rows, gnnInvoked: false, trainingEpochs: 0, optimizerSteps: 0, trainingEligible: false, formalTrainingEligible: false };
}
