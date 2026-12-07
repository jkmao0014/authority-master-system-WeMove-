import { validateChannelWalk, crossedChannelExit } from './PhysicalChannelPlanning.js';
import { measuredPortConnection } from './MeasuredPhysicalChannels.js';
import { closedReuseEnvelope } from './ClosedPhysicalReuseSearch.js';
import { validateMkBasinEvidence, mkBasinObservation } from './MkBasinCapture.js';
import { GENERAL_PHYSICS, initialGeneralState, validateGeneralSample, summarizeGeneralObservation } from './GeneralOrderedBasinObserver.js';

export const INTERMEDIATE_OBSERVER_VERSION = 'ordered-intermediate-flight-observer-p25-v1';
const requireValid = (condition, reason) => { if (!condition) throw Error('P25-observer: ' + reason); };
const inside = (p, r) => p.x >= r.minX && p.x <= r.maxX && p.y >= r.minY && p.y <= r.maxY && p.z >= r.minZ && p.z <= r.maxZ;
export function createIntermediateContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
    requireValid(JSON.stringify(physics) === JSON.stringify(GENERAL_PHYSICS), 'physics-override'); validateMkBasinEvidence(basinEvidence);
    const graph = candidate.graph, nodes = candidate.walk.map(id => graph.nodes.find(n => n.channelId === id)), end = graph.nodes.find(n => n.channelId === candidate.endChannelId);
    requireValid(nodes.length >= 5 && nodes.length + 1 <= 32 && nodes.every(n => n && !n.terminal && n.mode.geometryStatus === 'verified'
        && n.mode.transferType === 'contact' && ['straight', 'curve', 'drop'].includes(n.mode.ability)), 'invalid-ordered-walk');
    const functional = graph.entities.filter(e => e.modelName !== '1.glb'), visited = new Set([...nodes.map(n => n.instanceId), end?.instanceId]);
    requireValid(functional.length >= 6 && functional.length <= 16 && graph.workspace.layers <= 2 && functional.every(e => visited.has(e.instanceId)), 'scope-or-unused-entity');
    requireValid(end?.terminal && end.modelName === 'MK.glb' && graph.entities.filter(e => e.modelName === 'MK.glb').length === 1, 'unique-MK-required');
    const key = p => [p.x, p.y, p.z].map(v => Number(v.toFixed(8))).join(',');
    requireValid(new Set(nodes.map(n => n.instanceId + ':' + [key(n.input), key(n.output)].sort().join('|'))).size === nodes.length, 'same-hole-repeat');
    requireValid(candidate.intermediateTransfers?.length === 1 && candidate.terminalTransfer?.type === 'contact', 'one-intermediate-contact-terminal-only');
    const transfer = candidate.intermediateTransfers[0], index = nodes.findIndex(n => n.channelId === transfer.from), a = nodes[index], b = nodes[index + 1];
    requireValid(a && b && transfer.to === b.channelId && transfer.type === 'passive-flight-candidate'
        && transfer.geometryStatus === 'requires-rapier' && transfer.hardConstraintPassed === null, 'undeclared-or-forged-transfer');
    // P25 deliberately covers only the pre-existing P3 adjacent eastward interface.
    // A gap is never inserted into graph.edges or passed off as a strict contact.
    requireValid(a.modelName === '11.glb' && a.mode.ability === 'drop' && b.modelName === '4.glb' && b.mode.entryLane === 'top'
        && a.mode.outputDir === 0 && b.mode.inputTravelDir === 0 && a.placement.layer === 1 && b.placement.layer === 0
        && b.placement.col === a.placement.col + 1 && b.placement.row === a.placement.row
        && a.output.y > b.input.y && Math.hypot(a.output.x - b.input.x, a.output.z - b.input.z) < 1e-7,
    'unregistered-intermediate-interface');
    requireValid(!measuredPortConnection(a, b).ok, 'flight-must-not-be-a-contact-edge');
    validateChannelWalk(graph, candidate.walk.slice(0, index + 1), { requireMK: false });
    validateChannelWalk(graph, [...candidate.walk.slice(index + 1), end.channelId]);
    for (let i = 1; i < nodes.length; i++) if (i !== index + 1) requireValid(measuredPortConnection(nodes[i - 1], nodes[i]).ok, 'unverified-contact');
    const last = nodes.at(-1); requireValid(measuredPortConnection(last, end).ok, 'terminal-contact-not-continuous');
    const counts = new Map(); for (const n of nodes) counts.set(n.instanceId, (counts.get(n.instanceId) ?? 0) + 1);
    const plannedReusedEntities = [...counts].filter(([, n]) => n > 1).map(([id]) => id);
    // Same endpoint-derived flight scope used by P3, fixed before any new trajectory.
    const flightRegion = { minX: a.output.x - .25, maxX: b.placement.col + 1.25,
        minZ: Math.min(a.output.z, b.input.z) - .5, maxZ: Math.max(a.output.z, b.input.z) + .5,
        minY: b.input.y + physics.radiusCells - physics.captureHeightTolerance,
        maxY: a.output.y + physics.radiusCells + physics.gateHeightTolerance };
    const e = end.placement, margin = physics.captureRadius;
    const terminalRegion = { minX: Math.min(last.output.x, end.input.x, e.col) - margin, maxX: Math.max(last.output.x, end.input.x, e.col + 1) + margin,
        minZ: Math.min(last.output.z, end.input.z, e.row) - margin, maxZ: Math.max(last.output.z, end.input.z, e.row + 1) + margin,
        minY: e.layer + basinEvidence.floorCellHeight + physics.radiusCells - physics.captureHeightTolerance,
        maxY: Math.max(last.output.y, end.input.y) + physics.radiusCells + physics.gateHeightTolerance };
    return { version: INTERMEDIATE_OBSERVER_VERSION, candidateId: candidate.candidateId, graph, nodes, end, physics, basinEvidence,
        plannedReusedEntities, transferType: 'contact', intermediate: { index, from: a, to: b, region: flightRegion }, terminalRegion };
}
export function initialIntermediateState(contract) {
    return { ...initialGeneralState(contract), intermediateTransfer: { from: contract.intermediate.from.channelId, to: contract.intermediate.to.channelId,
        releasedStep: null, airborneStep: null, landedStep: null, landingEvidence: null } };
}
export function intermediateMotionScope(p, state, contract) {
    if (state.captured || state.failureType) return false;
    if (state.phase === 'intermediate-flight') return inside(p, contract.intermediate.region);
    return state.released ? inside(p, contract.terminalRegion) : closedReuseEnvelope(p, contract.nodes[state.index], contract.physics);
}
export function advanceIntermediateState(state, prior, p, step, c) {
    requireValid(!state.captured && !state.failureType, 'sample-after-terminal-event'); validateGeneralSample(p, prior, step, c);
    // A future-channel exit, not mere incidental contact, proves wrong ordering.
    if (!state.released) for (let i = state.index + 1; i < c.nodes.length; i++) {
        const n = c.nodes[i]; if (p.contacts.includes(n.instanceId) && closedReuseEnvelope(p, n, c.physics)) state.futureContacts[i] = true;
        if (state.futureContacts[i] && crossedChannelExit(prior, p, n, c.physics)) { state.failureType = 'wrong-order'; state.failureSequenceIndex = i; state.phase = 'failed'; return state; }
    }
    const transfer = state.intermediateTransfer;
    if (state.phase === 'intermediate-flight') {
        if (!p.contacts.length && transfer.airborneStep === null) { transfer.airborneStep = step; state.airborneObserved = true; }
        if (transfer.airborneStep !== null && p.contacts.includes(c.intermediate.to.instanceId) && closedReuseEnvelope(p, c.intermediate.to, c.physics)) {
            transfer.landedStep = step; transfer.landingEvidence = { step, time: p.time, position: { x: p.x, y: p.y, z: p.z },
                contacts: [...p.contacts], receiverChannelId: c.intermediate.to.channelId };
            state.phase = 'ordered-contact'; state.visits[state.index].contactStep = step;
        }
    }
    if (!state.released && state.phase === 'ordered-contact') {
        const n = c.nodes[state.index], visit = state.visits[state.index];
        if (visit.contactStep === null && p.contacts.includes(n.instanceId) && closedReuseEnvelope(p, n, c.physics)) visit.contactStep = step;
        if (visit.contactStep !== null && crossedChannelExit(prior, p, n, c.physics)) {
            visit.exitStep = step;
            const byEntity = new Map(); for (const v of state.visits.filter(v => v.exitStep !== null)) {
                if (!byEntity.has(v.instanceId)) byEntity.set(v.instanceId, new Set()); byEntity.get(v.instanceId).add(v.physicalChannelId);
            }
            state.actualReusedEntities = [...byEntity].filter(([, channels]) => channels.size > 1).map(([id]) => id);
            if (state.index === c.intermediate.index) { transfer.releasedStep = step; state.index++; state.phase = 'intermediate-flight';
                if (!p.contacts.length) { transfer.airborneStep = step; state.airborneObserved = true; } }
            else if (state.index === c.nodes.length - 1) { state.released = true; state.phase = 'terminal-contact'; }
            else state.index++;
        }
    }
    if (p.contacts.includes(c.end.instanceId)) {
        const allExits = state.visits.every(v => v.exitStep !== null), completeTransfer = transfer.releasedStep !== null && transfer.airborneStep !== null && transfer.landedStep !== null;
        const observation = mkBasinObservation(p, p.contacts, c.end.placement, c.basinEvidence, { eligible: allExits && completeTransfer });
        if (observation.captured) { state.captured = true; state.phase = 'captured'; state.captureEvidence = { step, time: p.time, position: p, observation }; }
        else if ((!allExits || !completeTransfer) && observation.rawMKContact && observation.withinCaptureRadius && observation.withinHeightBand && observation.nearMeasuredFloor && observation.sphereInsideBasin) {
            state.failureType = 'wrong-order'; state.failureSequenceIndex = c.nodes.length; state.phase = 'failed';
        }
    }
    return state;
}
export function summarizeIntermediate(state, trajectory, termination, effectiveMotionTime, trajectoryLength, contract) {
    const result = summarizeGeneralObservation(state, trajectory, termination, effectiveMotionTime, trajectoryLength, contract);
    const t = state.intermediateTransfer;
    requireValid(!state.captured || t.releasedStep !== null && t.airborneStep !== null && t.landedStep !== null, 'capture-without-transfer');
    return { ...result, observerVersion: INTERMEDIATE_OBSERVER_VERSION, intermediateTransfer: t,
        betweenEntityBaseLayerTransitionCompleted: t.landedStep !== null,
        betweenEntityBaseLayerTransition: { from: contract.intermediate.from.placement.layer, to: contract.intermediate.to.placement.layer } };
}
export function replayIntermediateTrajectory(trajectory, candidate, basinEvidence, termination) {
    const c = createIntermediateContract(candidate, basinEvidence), state = initialIntermediateState(c);
    requireValid(Array.isArray(trajectory) && trajectory.length >= 2, 'missing-trajectory'); validateGeneralSample(trajectory[0], null, 0, c);
    let effective = 0, length = 0;
    for (let step = 1; step < trajectory.length; step++) {
        const prior = trajectory[step - 1], p = trajectory[step]; validateGeneralSample(p, prior, step, c);
        if (p.speed > c.physics.speedThreshold && intermediateMotionScope(p, state, c)) effective += p.time - prior.time;
        length += Math.hypot(p.x - prior.x, p.y - prior.y, p.z - prior.z); advanceIntermediateState(state, prior, p, step, c);
    }
    return summarizeIntermediate(state, trajectory, termination, effective, length, c);
}
