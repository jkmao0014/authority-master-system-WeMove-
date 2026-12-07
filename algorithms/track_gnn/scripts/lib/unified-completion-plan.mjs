import { digest, json } from './physical-pilot-files.mjs';

export const COMPLETION_VERSION = 'unified-physical-cohort-completion-p43-v1';
const need = (ok, why) => { if (!ok) throw Error('P43-plan-' + why); };
export function executionContract(context, runtimeSourceHashes) {
    need(context.sourceContextHash && context.physics && context.assetHashes && context.basinSHA256 && context.runtime
        && Object.keys(runtimeSourceHashes).length > 0, 'missing-execution-contract');
    return { version: 'shared-unified-simulation-contract-p43-v1', sourceContextHash: context.sourceContextHash,
        physics: context.physics, runtimeVersion: context.runtimeVersion, observerVersion: context.observerVersion,
        labelVersion: context.labelVersion, runtime: context.runtime, assetHashes: context.assetHashes,
        basinSHA256: context.basinSHA256, runtimeSourceHashes };
}
export function reuseProof(row, record, origin, targetExecutionContract) {
    need(json(origin.executionContract) === json(targetExecutionContract), 'execution-contract-mismatch');
    need(record.candidateId === row.candidate.candidateId && record.candidateSHA256 === digest(JSON.stringify(row.candidate)), 'candidate-content-mismatch');
    need(record.physicalContextHash === origin.physicalContextHash && record.sourceContextHash === targetExecutionContract.sourceContextHash
        && record.reservedRole === row.reservedRole && record.runStatus === 'completed' && record.trialIndex === 0, 'origin-or-role-mismatch');
    need(json(record.physics) === json(targetExecutionContract.physics) && record.runtimeVersion === targetExecutionContract.runtimeVersion
        && record.observerVersion === targetExecutionContract.observerVersion && record.labelVersion === targetExecutionContract.labelVersion
        && record.engineVersion === targetExecutionContract.runtime.engine, 'record-simulation-mismatch');
    return { candidateId: record.candidateId, candidateSHA256: record.candidateSHA256, reservedRole: row.reservedRole,
        originalPhysicalContextHash: record.physicalContextHash, sharedExecutionContractSHA256: digest(json(targetExecutionContract)),
        originalRecordSHA256: digest(json(record)), recordFile: origin.recordFile, envelopeSHA256: origin.envelopeSHA256,
        originalRecordUnmodified: true, wholeBatchContextHashIsNotRewritten: true };
}
export function remainingRunPlan(generation, smokeIds) {
    need(generation.rows.length === 60 && smokeIds.length === 12 && new Set(smokeIds).size === 12, 'source-count');
    const remaining = generation.rows.filter(r => !smokeIds.includes(r.candidate.candidateId));
    need(remaining.length === 48 && smokeIds.every(id => generation.rows.some(r => r.candidate.candidateId === id)), 'smoke-identity');
    // Geometry-only deterministic round robin, never a success/GNN ordering.
    const queues = new Map();
    for (const row of remaining) {
        const key = row.candidate.mechanism + ':' + row.reservedRole;
        if (!queues.has(key)) queues.set(key, []); queues.get(key).push(row);
    }
    for (const pool of queues.values()) pool.sort((a, b) => a.geometryAudit.functionalEntities - b.geometryAudit.functionalEntities
        || (a.candidate.candidateId < b.candidate.candidateId ? -1 : a.candidate.candidateId > b.candidate.candidateId ? 1 : 0));
    const rows = [];
    while (rows.length < 48) for (const key of [...queues.keys()].sort()) {
        const row = queues.get(key).shift(); if (row) rows.push({ ...row, runIndex: rows.length });
    }
    return { version: COMPLETION_VERSION, rows, reusedIds: [...smokeIds], authorizedIds: rows.map(r => r.candidate.candidateId),
        allIds: generation.rows.map(r => r.candidate.candidateId), sourceRolesUnchanged: true,
        batches: [0, 1, 2].map(i => ({ batch: i + 1, candidateIds: rows.slice(i * 16, i * 16 + 16).map(r => r.candidate.candidateId) })),
        selectionUsesLabels: false, selectionUsesGnn: false, formalTrainingEligible: false };
}
const dist = values => values.reduce((m, v) => (m[v] = (m[v] ?? 0) + 1, m), {});
const stats = values => values.length ? { count: values.length, min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length }
    : { count: 0, min: null, max: null, mean: null };
export function completionSummary(rows, entries) {
    need(new Set(entries.map(e => e.record.candidateId)).size === entries.length, 'duplicate-result');
    const byId = new Map(rows.map(r => [r.candidate.candidateId, r]));
    need(entries.every(e => byId.has(e.record.candidateId)), 'unexpected-result');
    const valid = entries.filter(e => e.record.runStatus === 'completed'), captured = valid.filter(e => e.record.evaluation.captured);
    const by = key => Object.fromEntries([...new Set(rows.map(key))].sort().map(k => {
        const group = valid.filter(e => key(byId.get(e.record.candidateId)) === k), success = group.filter(e => e.record.evaluation.captured).length;
        return [k, { completed: group.length, captured: success, captureRate: group.length ? success / group.length : null,
            terminations: dist(group.map(e => e.record.termination)), effectiveMotionTime: stats(group.map(e => e.record.evaluation.effectiveMotionTime)) }];
    }));
    const positive = captured.length, negative = valid.length - positive, limitations = [];
    if (!negative) limitations.push('no-observed-physical-negative; capture-classifier-and-balanced-classification-metrics-not-supported');
    limitations.push('no-new-validation-root-for-reuse-then-ground-landing', 'small-seven-group-development-validation-not-final-test');
    return { planned: 60, completed: valid.length, captured: positive, physicalNegative: negative,
        captureRate: valid.length ? positive / valid.length : null,
        executionErrors: entries.filter(e => e.record.runStatus === 'execution-error').length,
        notRun: 60 - entries.length, physicalComplete: valid.length === 60, labelDistribution: { capture1: positive, capture0: negative },
        terminations: dist(valid.map(e => e.record.termination)),
        observedEffectiveMotionTime: stats(valid.map(e => e.record.evaluation.effectiveMotionTime)),
        successfulEffectiveMotionTime: stats(captured.map(e => e.record.evaluation.effectiveMotionTime)),
        trajectoryLength: stats(valid.map(e => e.record.evaluation.trajectoryLength)), trajectorySamples: valid.reduce((n, e) => n + e.record.trajectory.length, 0),
        byMechanism: by(r => r.candidate.mechanism), byRole: by(r => r.reservedRole), byLength: by(r => r.geometryAudit.functionalEntities),
        failures: valid.filter(e => !e.record.evaluation.captured).map(({ record: r }) => ({ candidateId: r.candidateId, termination: r.termination,
            firstUncompletedVisit: r.evaluation.firstUncompletedVisit, failureSequenceIndex: r.evaluation.failureSequenceIndex,
            intermediateTransfer: r.evaluation.intermediateTransfer, lastSample: r.evaluation.lastSample })),
        classificationDevelopmentReady: positive > 0 && negative > 0 && valid.length === 60,
        graphConversionReady: valid.length === 60, trainingReady: false, limitations,
        formalTrainingEligible: false };
}
