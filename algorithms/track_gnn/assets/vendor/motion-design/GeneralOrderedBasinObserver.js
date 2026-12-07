import { UNIFORM_CHANNEL_PHYSICS, crossedChannelExit, validateChannelWalk } from './PhysicalChannelPlanning.js';
import { closedReuseEnvelope } from './ClosedPhysicalReuseSearch.js';
import { measuredPortConnection } from './MeasuredPhysicalChannels.js';
import { validateMkBasinEvidence, mkBasinObservation } from './MkBasinCapture.js';

export const GENERAL_OBSERVER_VERSION = 'general-ordered-basin-observer-p23-v1';
export const GENERAL_LABEL_VERSION = 'ordered-first-MK-basin-within-60s-p22-v1';
export const GENERAL_PHYSICS = Object.freeze({ ...UNIFORM_CHANNEL_PHYSICS,
    version: 'uniform-friction-gravity-60s-p22-v1', maxTime: 60, labelVersion: GENERAL_LABEL_VERSION });
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const finite = x => typeof x === 'number' && Number.isFinite(x);
const point = p => p && [p.x, p.y, p.z].every(finite);
function requireValid(ok, reason) { if (!ok) throw Error('P23-observer: ' + reason); }

export function createGeneralObserverContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
    requireValid(same(physics, GENERAL_PHYSICS), 'physics-override'); validateMkBasinEvidence(basinEvidence);
    const graph = candidate.graph, audit = validateChannelWalk(graph, candidate.walk, { requireMK: false });
    const nodes = candidate.walk.map(id => graph.nodes.find(n => n.channelId === id));
    const end = graph.nodes.find(n => n.channelId === candidate.endChannelId);
    requireValid(nodes.length > 0 && nodes.length + 1 <= 32 && nodes.every(n => !n.terminal && point(n.input) && point(n.output)
        && n.mode.geometryStatus === 'verified' && n.mode.transferType === 'contact'
        && ['straight', 'curve', 'drop'].includes(n.mode.ability)), 'invalid-ordered-walk');
    requireValid(end?.terminal && end.modelName === 'MK.glb' && end.mode.geometryStatus === 'verified'
        && graph.entities.filter(e => e.modelName === 'MK.glb').length === 1, 'unique-MK-required');
    requireValid(graph.entities.filter(e => e.modelName !== '1.glb').length >= 6
        && graph.entities.filter(e => e.modelName !== '1.glb').length <= 16 && graph.workspace.layers <= 2, 'scope-exceeded');
    const visited = new Set([...nodes.map(n => n.instanceId), end.instanceId]);
    requireValid(graph.entities.every(e => e.modelName === '1.glb' || visited.has(e.instanceId)), 'unused-functional-entity');
    const worldKey = p => [p.x, p.y, p.z].map(v => Number(v.toFixed(8))).join(',');
    const physicalGeometry = nodes.map(n => n.instanceId + ':' + [worldKey(n.input), worldKey(n.output)].sort().join('|'));
    requireValid(new Set(physicalGeometry).size === nodes.length, 'same-hole-alias-loop');
    for (let i = 1; i < nodes.length; i++) requireValid(measuredPortConnection(nodes[i - 1], nodes[i]).ok, 'unverified-port-transition');
    const last = nodes.at(-1), transferType = candidate.terminalTransfer?.type;
    requireValid(['contact', 'passive-flight'].includes(transferType), 'undeclared-terminal-transfer');
    if (transferType === 'contact') requireValid(measuredPortConnection(last, end).ok, 'contact-terminal-not-continuous');
    else {
        requireValid(last.output.y > end.input.y && candidate.proposedFlight?.from === last.channelId
            && candidate.proposedFlight?.to === end.channelId && candidate.proposedFlight.hardConstraintPassed === null
            && candidate.proposedFlight.geometryStatus === 'requires-rapier', 'unverified-passive-terminal');
        const dir = last.mode.outputDir, delta = [[1, 0], [0, 1], [-1, 0], [0, -1]][dir];
        requireValid(end.placement.col === last.placement.col + delta[0] && end.placement.row === last.placement.row + delta[1]
            && end.mode.inputTravelDir === dir && !graph.entities.some(e => e.instanceId !== end.instanceId
                && e.col === end.placement.col && e.row === end.placement.row), 'passive-terminal-column-or-direction');
    }
    // This corridor is the existing P12 terminal scope, NOT a fabricated trajectory.
    const release = last.output, e = end.placement, margin = physics.captureRadius;
    const terminalRegion = { minX: Math.min(release.x, end.input.x, e.col) - margin,
        maxX: Math.max(release.x, end.input.x, e.col + 1) + margin,
        minZ: Math.min(release.z, end.input.z, e.row) - margin, maxZ: Math.max(release.z, end.input.z, e.row + 1) + margin,
        minY: e.layer + basinEvidence.floorCellHeight + physics.radiusCells - physics.captureHeightTolerance,
        maxY: Math.max(release.y, end.input.y) + physics.radiusCells + physics.gateHeightTolerance };
    return { version: GENERAL_OBSERVER_VERSION, candidateId: candidate.candidateId, graph, nodes, end,
        plannedReusedEntities: audit.reusedEntities, transferType, terminalRegion, physics, basinEvidence };
}

export function initialGeneralState(contract) {
    return { phase: 'ordered-contact', index: 0, visits: contract.nodes.map((n, i) => ({ sequenceIndex: i,
        channelId: n.channelId, instanceId: n.instanceId, physicalChannelId: n.physicalChannelId, contactStep: null, exitStep: null })),
        futureContacts: contract.nodes.map(() => false), released: false, airborneObserved: false,
        actualReusedEntities: [], captured: false, captureEvidence: null, failureType: null, failureSequenceIndex: null };
}
export function generalMotionScope(sample, state, contract) {
    if (state.captured || state.failureType) return false;
    if (!state.released) return closedReuseEnvelope(sample, contract.nodes[state.index], contract.physics);
    const r = contract.terminalRegion;
    return sample.x >= r.minX && sample.x <= r.maxX && sample.z >= r.minZ && sample.z <= r.maxZ && sample.y >= r.minY && sample.y <= r.maxY;
}
export function validateGeneralSample(sample, previous, step, contract) {
    requireValid(Number.isInteger(step) && step >= 0 && point(sample) && finite(sample.time) && finite(sample.speed)
        && point(sample.velocity) && point(sample.angularVelocity) && sample.speed >= 0
        && sample.time >= 0 && sample.time <= contract.physics.maxTime + 1e-8, 'nonfinite-or-invalid-sample');
    requireValid(Math.abs(sample.time - step * contract.physics.timeStep) <= 1e-8
        && Math.abs(sample.speed - Math.hypot(sample.velocity.x, sample.velocity.y, sample.velocity.z)) <= 1e-6, 'sample-time-or-speed-mismatch');
    const known = new Set(contract.graph.entities.map(e => e.instanceId));
    requireValid(Array.isArray(sample.contacts) && new Set(sample.contacts).size === sample.contacts.length
        && sample.contacts.every(id => known.has(id)), 'unknown-or-duplicate-contact');
    if (previous) requireValid(sample.time > previous.time, 'unordered-samples');
}
export function advanceGeneralState(state, prior, sample, step, contract) {
    requireValid(!state.captured && !state.failureType, 'sample-after-terminal-event');
    validateGeneralSample(sample, prior, step, contract);
    if (!state.released) {
        // Wrong order requires a witnessed future-channel exit, not mere adjacent contact.
        for (let i = state.index + 1; i < contract.nodes.length; i++) {
            const n = contract.nodes[i];
            if (sample.contacts.includes(n.instanceId) && closedReuseEnvelope(sample, n, contract.physics)) state.futureContacts[i] = true;
            if (state.futureContacts[i] && crossedChannelExit(prior, sample, n, contract.physics)) {
                state.failureType = 'wrong-order'; state.failureSequenceIndex = i; state.phase = 'failed'; return state;
            }
        }
        const n = contract.nodes[state.index], visit = state.visits[state.index];
        if (visit.contactStep === null && sample.contacts.includes(n.instanceId) && closedReuseEnvelope(sample, n, contract.physics)) visit.contactStep = step;
        if (visit.contactStep !== null && crossedChannelExit(prior, sample, n, contract.physics)) {
            visit.exitStep = step;
            const completed = state.visits.filter(v => v.exitStep !== null), byEntity = new Map();
            for (const v of completed) { if (!byEntity.has(v.instanceId)) byEntity.set(v.instanceId, new Set()); byEntity.get(v.instanceId).add(v.physicalChannelId); }
            state.actualReusedEntities = [...byEntity].filter(([, channels]) => channels.size > 1).map(([id]) => id);
            if (state.index === contract.nodes.length - 1) { state.released = true; state.phase = 'terminal-' + contract.transferType; }
            else state.index++;
        }
    }
    if (state.released && sample.contacts.length === 0) state.airborneObserved = true;
    if (sample.contacts.includes(contract.end.instanceId)) {
        const allExits = state.visits.every(v => v.exitStep !== null), eligible = allExits
            && (contract.transferType !== 'passive-flight' || state.airborneObserved);
        const observation = mkBasinObservation(sample, sample.contacts, contract.end.placement, contract.basinEvidence, { eligible });
        if (observation.captured) { state.captured = true; state.phase = 'captured'; state.captureEvidence = { step, time: sample.time, position: sample, observation }; }
        else if (!allExits && observation.rawMKContact && observation.withinCaptureRadius && observation.withinHeightBand
            && observation.nearMeasuredFloor && observation.sphereInsideBasin) {
            state.failureType = 'wrong-order'; state.failureSequenceIndex = contract.nodes.length; state.phase = 'failed';
        }
    }
    return state;
}

export function summarizeGeneralObservation(state, trajectory, termination, effectiveMotionTime, trajectoryLength, contract) {
    requireValid(trajectory.length >= 2 && ['captured', 'wrong-order', 'timeout', 'fell-out', 'stalled', 'missed-capture'].includes(termination), 'invalid-termination');
    requireValid(finite(effectiveMotionTime) && finite(trajectoryLength), 'invalid-metrics');
    const elapsedTime = trajectory.at(-1).time, captured = state.captured;
    requireValid((termination === 'captured') === captured && (termination === 'wrong-order') === (state.failureType === 'wrong-order'), 'termination-state-mismatch');
    if (termination === 'timeout') requireValid(Math.abs(elapsedTime - contract.physics.maxTime) <= 1e-8, 'incomplete-60s-observation');
    const first = state.visits.find(v => v.exitStep === null), firstNode = first && contract.nodes[first.sequenceIndex];
    return { observerVersion: GENERAL_OBSERVER_VERSION, labelVersion: GENERAL_LABEL_VERSION, captured, captureLabel: Number(captured), labelMask: true,
        termination, elapsedTime, effectiveMotionTime, trajectoryLength, effectiveMotionTimeCensored: termination === 'timeout',
        labelMasks: { captureWithinHorizon: true, observedEffectiveMotionTime: true, successfulEffectiveMotionTime: captured,
            completedCaptureTime: captured }, visits: state.visits, actualReusedEntities: state.actualReusedEntities,
        airborneObserved: state.airborneObserved, captureEvidence: state.captureEvidence,
        orderedVisitedFunctionalBaseLayers: [...new Set(state.visits.filter(v => v.contactStep !== null)
            .map(v => contract.nodes[v.sequenceIndex].placement.layer))].sort((a, b) => a - b),
        capturedMKBaseLayer: captured ? contract.end.placement.layer : null,
        completedWithinEntityHeightChangeVisits: state.visits.filter(v => v.exitStep !== null
            && Math.abs(contract.nodes[v.sequenceIndex].input.y - contract.nodes[v.sequenceIndex].output.y) > 1e-7).length,
        firstUncompletedVisit: first ? { sequenceIndex: first.sequenceIndex, instanceId: firstNode.instanceId, modelName: firstNode.modelName } : null,
        failureSequenceIndex: state.failureSequenceIndex, lastSample: trajectory.at(-1), trainingEligible: false, formalTrainingEligible: false };
}
export function replayGeneralTrajectory(trajectory, candidate, basinEvidence, termination, physics = GENERAL_PHYSICS) {
    const contract = createGeneralObserverContract(candidate, basinEvidence, physics), state = initialGeneralState(contract);
    requireValid(Array.isArray(trajectory) && trajectory.length >= 2, 'missing-trajectory'); validateGeneralSample(trajectory[0], null, 0, contract);
    let effectiveMotionTime = 0, trajectoryLength = 0;
    for (let i = 1; i < trajectory.length; i++) {
        const prior = trajectory[i - 1], p = trajectory[i]; validateGeneralSample(p, prior, i, contract);
        if (p.speed > physics.speedThreshold && generalMotionScope(p, state, contract)) effectiveMotionTime += p.time - prior.time;
        trajectoryLength += Math.hypot(p.x - prior.x, p.y - prior.y, p.z - prior.z); advanceGeneralState(state, prior, p, i, contract);
    }
    return summarizeGeneralObservation(state, trajectory, termination, effectiveMotionTime, trajectoryLength, contract);
}
