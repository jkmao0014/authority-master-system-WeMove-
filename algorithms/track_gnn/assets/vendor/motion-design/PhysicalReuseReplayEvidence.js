// Read-only P21 presentation boundary. No physics executor, training or label writes.
export const P21_VERSION = 'physical-reuse-replay-p21-v1';
export const SOURCE_BASE = 'output/physical-return-combinations/v1/caba1edbbf216b91/';
export const SOURCE_CONTEXT = 'caba1edbbf216b91d721eac929c7135eb3fa6b2b11aa2bd1164bc395f7e6cd50';
export const SOURCE_MANIFEST_SHA256 = '88505f8f223c17999b1984b9e3cfc4ec97a69e5188eb00e14569c4d0a8a98868';
export const REPLAY_BASE = 'output/physical-reuse-replay/v1/p20-caba1edbbf216b91/';
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const fail = message => { throw Error(message); };
const finite = value => typeof value === 'number' && Number.isFinite(value);
function noNonfinite(value) {
    if (typeof value === 'number' && !finite(value)) fail('nonfinite-evidence');
    if (value && typeof value === 'object') for (const item of Object.values(value)) noNonfinite(item);
}
export function validateReplayBundle(bundle) {
    noNonfinite(bundle);
    if (bundle.version !== P21_VERSION || bundle.physicalContextHash !== SOURCE_CONTEXT
        || bundle.sourceManifestSHA256 !== SOURCE_MANIFEST_SHA256 || bundle.sourceBase !== SOURCE_BASE
        || bundle.formalTrainingEligible !== false || bundle.trainingEligible !== false
        || bundle.newPhysicalRuns !== 0 || bundle.gnnInvoked !== false) fail('replay-context-mismatch');
    if (!Array.isArray(bundle.candidates) || bundle.candidates.length !== 30) fail('replay-candidate-count');
    const ids = new Set();
    for (const c of bundle.candidates) {
        if (!/^p20-[a-f0-9]{20}$/.test(c.candidateId) || ids.has(c.candidateId)) fail('duplicate-or-invalid-candidate');
        ids.add(c.candidateId);
        if (c.physicalContextHash !== SOURCE_CONTEXT || c.trainingEligible !== false || c.formalTrainingEligible !== false) fail('candidate-context-mismatch');
        const entities = new Map(c.entities.map(e => [e.instanceId, e]));
        if (entities.size !== c.entities.length || c.entities.filter(e => e.modelName === 'MK.glb').length !== 1
            || c.entities.filter(e => e.modelName !== '1.glb').length !== 7 || c.channels.length !== 9) fail('invalid-replay-entities');
        for (const e of c.entities) if (!bundle.assetHashes[e.modelName] || ![e.col, e.row, e.layer, e.rotation].every(finite)) fail('invalid-entity-placement');
        if (new Set(c.channels.map(n => n.physicalChannelId)).size !== c.channels.length) fail('repeated-physical-channel');
        for (const [i, n] of c.channels.entries()) if (!entities.has(n.instanceId) || !n.channelId || !n.physicalChannelId
            || ![n.input?.x, n.input?.y, n.input?.z].every(finite)
            || (i < 8 ? ![n.output?.x, n.output?.y, n.output?.z].every(finite) : n.output !== null)) fail('invalid-replay-channel');
        if (c.runStatus === 'not-run') {
            if (c.recordFile !== null || c.diagnostic !== null || c.captureLabel !== null || c.labelMask !== false) fail('not-run-label-leak');
        } else if (c.runStatus === 'completed') {
            if (c.recordFile !== c.candidateId + '-trial-0.json' || !/^[a-f0-9]{64}$/.test(c.recordSHA256)
                || !c.diagnostic || !c.labelMask || c.captureLabel !== Number(c.diagnostic.captured)) fail('invalid-record-reference');
        } else fail('unsupported-replay-status');
    }
    const completed = bundle.candidates.filter(c => c.runStatus === 'completed');
    if (completed.length !== 8 || completed.filter(c => c.captureLabel === 1).length !== 4
        || bundle.candidates.filter(c => c.runStatus === 'not-run').length !== 22
        || !completed.some(c => c.candidateId === bundle.defaultCandidateId && c.captureLabel === 1)) fail('replay-summary-mismatch');
    return bundle;
}
export function validateReplayRecord(record, candidate, bundle) {
    noNonfinite(record);
    if (candidate.runStatus !== 'completed' || record.candidateId !== candidate.candidateId
        || record.physicalContextHash !== bundle.physicalContextHash || record.trialIndex !== 0
        || record.runStatus !== 'completed' || record.executionError !== null
        || record.trainingEligible !== false || record.formalTrainingEligible !== false
        || !same(record.diagnostic, candidate.diagnostic)) fail('record-candidate-mismatch');
    const raw = record.raw, points = raw?.trajectory, entities = new Set(candidate.entities.map(e => e.instanceId));
    if (!raw || raw.candidateId !== candidate.candidateId || raw.physicalContextHash !== bundle.physicalContextHash
        || raw.engine !== 'Rapier3D' || raw.runStatus !== 'completed' || raw.executionError !== null
        || raw.trainingEligible !== false || raw.formalTrainingEligible !== false
        || raw.termination !== candidate.diagnostic.termination
        || raw.evaluation.captured !== candidate.diagnostic.captured || raw.evaluation.labelMask !== true
        || !Array.isArray(points) || points.length < 2 || points[0].time !== 0) fail('invalid-raw-record');
    let previous = -1;
    for (const p of points) {
        if (![p.time, p.x, p.y, p.z, p.speed, p.velocity?.x, p.velocity?.y, p.velocity?.z,
            p.angularVelocity?.x, p.angularVelocity?.y, p.angularVelocity?.z].every(finite)
            || p.time <= previous || !Array.isArray(p.contacts) || p.contacts.some(id => !entities.has(id))) fail('invalid-trajectory-sample');
        previous = p.time;
    }
    if (Math.abs(points.at(-1).time - candidate.diagnostic.observedThrough) > 1e-8) fail('trajectory-duration-mismatch');
    for (const [i, visit] of candidate.diagnostic.orderedVisits.entries()) {
        if (visit.channelId !== candidate.channels[i].channelId || visit.sequenceIndex !== i) fail('visit-order-mismatch');
        for (const step of [visit.contactStep, visit.exitStep]) if (step !== null && (!Number.isInteger(step) || step < 0 || step >= points.length)) fail('invalid-event-step');
        if (visit.exitStep !== null && (visit.contactStep === null || visit.exitStep < visit.contactStep)) fail('exit-before-contact');
    }
    if (candidate.diagnostic.captured) {
        const evidence = candidate.diagnostic.captureEvidence;
        if (candidate.diagnostic.orderedVisits.some(v => v.exitStep === null) || !candidate.diagnostic.airborneObserved
            || !candidate.diagnostic.completedPhysicalReuse || !evidence?.observation?.captured
            || evidence.step !== points.length - 1 || raw.termination !== 'captured') fail('invalid-capture-evidence');
    }
    return record;
}
export function sampleReplay(points, seconds) {
    if (!points?.length || !finite(seconds)) fail('invalid-playback-input');
    const time = Math.max(0, Math.min(points.at(-1).time, seconds));
    let low = 0, high = points.length - 1;
    while (low < high) { const mid = Math.ceil((low + high) / 2); if (points[mid].time <= time) low = mid; else high = mid - 1; }
    const a = points[low], b = points[Math.min(low + 1, points.length - 1)];
    const ratio = b.time === a.time ? 0 : (time - a.time) / (b.time - a.time);
    return { time, step: low, x: a.x + (b.x - a.x) * ratio, y: a.y + (b.y - a.y) * ratio,
        z: a.z + (b.z - a.z) * ratio, contacts: [...a.contacts], speed: a.speed + (b.speed - a.speed) * ratio };
}
export function replayProgress(candidate, record, seconds) {
    if (!record) return { phase: 'not-run', activeInstanceId: null, visits: [], reusedEntities: [] };
    const sample = sampleReplay(record.raw.trajectory, seconds), visits = candidate.diagnostic.orderedVisits.map(v => ({ ...v,
        status: v.exitStep !== null && v.exitStep <= sample.step ? 'exited'
            : v.contactStep !== null && v.contactStep <= sample.step ? 'contacted' : 'pending' }));
    const counts = new Map();
    for (const [i, v] of visits.entries()) if (v.status === 'exited') {
        const id = candidate.channels[i].instanceId; counts.set(id, (counts.get(id) || 0) + 1);
    }
    const current = visits.find(v => v.status !== 'exited'), atEnd = sample.time >= record.raw.trajectory.at(-1).time;
    return { sample, visits, reusedEntities: [...counts].filter(([, count]) => count > 1).map(([id]) => id),
        phase: atEnd ? candidate.diagnostic.termination : current?.status === 'contacted' ? 'contact' : current ? 'approaching' : 'terminal-flight',
        activeInstanceId: current && current.status === 'contacted' ? candidate.channels[current.sequenceIndex].instanceId : null,
        currentSequenceIndex: current?.sequenceIndex ?? 8 };
}
export function entityPoseCells(entity, cellSize) {
    if (![entity.col, entity.row, entity.layer, entity.rotation, cellSize].every(finite) || cellSize <= 0) fail('invalid-view-pose');
    return { x: entity.col + 0.5, y: entity.layer + 0.5, z: entity.row + 0.5, rotationY: entity.rotation, modelScale: 1 / cellSize };
}
export class ReplayClock {
    constructor(duration) { if (!finite(duration) || duration <= 0) fail('invalid-clock-duration'); this.duration = duration; this.time = 0; this.playing = false; this.speed = 1; this.last = null; }
    play() { if (this.time >= this.duration) this.time = 0; this.playing = true; this.last = null; }
    pause() { this.playing = false; this.last = null; }
    seek(time) { if (!finite(time)) fail('invalid-clock-seek'); this.time = Math.min(this.duration, Math.max(0, time)); this.last = null; }
    setSpeed(speed) { if (![0.25, 0.5, 1, 2, 4].includes(speed)) fail('invalid-playback-rate'); this.speed = speed; this.last = null; }
    tick(now) { if (!finite(now)) fail('invalid-clock-tick'); if (this.playing && this.last !== null) this.time = Math.min(this.duration, this.time + Math.max(0, now - this.last) * this.speed / 1000); this.last = now; if (this.time >= this.duration) this.pause(); return this.time; }
}
