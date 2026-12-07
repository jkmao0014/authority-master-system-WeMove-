import { validateChannelWalk } from './PhysicalChannelPlanning.js';
import { measuredPortConnection } from './MeasuredPhysicalChannels.js';
import { NONUNIFORM_GEOMETRY_VERSION, NONUNIFORM_PROOF_HASHES } from './NonuniformPhysicalChannels.js';
import { validateMkBasinEvidence } from './MkBasinCapture.js';
import { GENERAL_PHYSICS, validateGeneralSample } from './GeneralOrderedBasinObserver.js';
import { initialIntermediateState, intermediateMotionScope, advanceIntermediateState, summarizeIntermediate } from './IntermediateFlightObserver.js';

export const REUSE_LANDING_VERSION = 'ordered-reuse-before-lower-landing-p33-v1';
export const REUSE_LANDING_LABEL_VERSION = 'ordered-reuse-landing-first-MK-basin-60s-p33-v1';
export const LOWER_LANDING_INTERFACE = 'registered-7-8-descending-lower-to-adjacent-ground-4-top-p33-v1';
const requireValid = (condition, reason) => { if (!condition) throw Error('P33-observer: ' + reason); };
export function createReuseLandingContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
    requireValid(JSON.stringify(physics) === JSON.stringify(GENERAL_PHYSICS), 'physics-override'); validateMkBasinEvidence(basinEvidence);
    const graph = candidate.graph, nodes = candidate.walk.map(id => graph.nodes.find(n => n.channelId === id)), end = graph.nodes.find(n => n.channelId === candidate.endChannelId);
    requireValid(nodes.length >= 5 && nodes.length + 1 <= 32 && nodes.every(n => n && !n.terminal && n.mode.geometryStatus === 'verified'
        && n.mode.transferType === 'contact' && ['straight', 'curve', 'drop'].includes(n.mode.ability)), 'invalid-ordered-walk');
    const functional = graph.entities.filter(e => e.modelName !== '1.glb'), visited = new Set([...nodes.map(n => n.instanceId), end?.instanceId]);
    requireValid(functional.length >= 6 && functional.length <= 16 && graph.workspace.layers === 2 && functional.every(e => visited.has(e.instanceId)), 'scope-or-unused-entity');
    requireValid(end?.terminal && end.modelName === 'MK.glb' && graph.entities.filter(e => e.modelName === 'MK.glb').length === 1, 'unique-MK-required');
    const key = p => [p.x, p.y, p.z].map(v => Number(v.toFixed(8))).join(',');
    requireValid(new Set(nodes.map(n => n.instanceId + ':' + [key(n.input), key(n.output)].sort().join('|'))).size === nodes.length, 'same-hole-repeat');
    requireValid(candidate.intermediateTransfers?.length === 1 && candidate.terminalTransfer?.type === 'contact', 'one-intermediate-contact-terminal-only');
    const transfer = candidate.intermediateTransfers[0], index = nodes.findIndex(n => n.channelId === transfer.from), a = nodes[index], b = nodes[index + 1];
    requireValid(a && b && transfer.to === b.channelId && transfer.type === 'passive-flight-candidate'
        && transfer.geometryStatus === 'requires-rapier' && transfer.hardConstraintPassed === null && transfer.interfaceVersion === LOWER_LANDING_INTERFACE, 'undeclared-or-forged-transfer');
    const expected = a.modelName === '7.glb' ? { modeId: '7.glb:nonuniform:0:1-0', direction: 0, delta: 1 }
        : a.modelName === '8.glb' ? { modeId: '8.glb:nonuniform:0:1-2', direction: 2, delta: -1 } : null;
    requireValid(expected && a.modeId === expected.modeId && a.mode.entryLane === 'lower-high' && a.mode.exitLane === 'lower-low'
        && a.mode.geometryCalibrationVersion === NONUNIFORM_GEOMETRY_VERSION && a.mode.geometryEvidenceSHA256 === NONUNIFORM_PROOF_HASHES[a.modelName]
        && b.modelName === '4.glb' && b.mode.entryLane === 'top' && b.mode.ability === 'straight'
        && a.mode.outputDir === expected.direction && b.mode.inputTravelDir === expected.direction && b.mode.outputDir === expected.direction
        && a.placement.layer === 1 && b.placement.layer === 0 && b.placement.col === a.placement.col + expected.delta
        && b.placement.row === a.placement.row && a.output.y > b.input.y
        && Math.hypot(a.output.x - b.input.x, a.output.z - b.input.z) < 1e-7, 'unregistered-lower-landing-interface');
    requireValid(!measuredPortConnection(a, b).ok && !graph.edges.some(e => e.from === a.channelId && e.to === b.channelId), 'flight-must-not-be-contact');
    const prefix = nodes.slice(0, index + 1), suffix = nodes.slice(index + 1);
    requireValid(prefix.every(n => n.placement.layer === 1) && suffix.every(n => n.placement.layer === 0) && end.placement.layer === 0, 'two-layer-prefix-suffix-required');
    const audit = validateChannelWalk(graph, candidate.walk.slice(0, index + 1), { requireMK: false });
    validateChannelWalk(graph, [...candidate.walk.slice(index + 1), end.channelId]);
    requireValid(audit.reusedEntities.length >= 2 && audit.reusedEntities.includes(a.instanceId), 'reuse-before-transfer-required');
    for (let i = 1; i < nodes.length; i++) if (i !== index + 1) requireValid(measuredPortConnection(nodes[i - 1], nodes[i]).ok, 'unverified-contact');
    const last = nodes.at(-1); requireValid(measuredPortConnection(last, end).ok, 'terminal-contact-not-continuous');
    // Same endpoint margins as P25, reflected for westward transfer; no larger tolerances.
    const flightRegion = { minX: Math.min(a.output.x, b.placement.col) - .25, maxX: Math.max(a.output.x, b.placement.col + 1) + .25,
        minZ: Math.min(a.output.z, b.input.z) - .5, maxZ: Math.max(a.output.z, b.input.z) + .5,
        minY: b.input.y + physics.radiusCells - physics.captureHeightTolerance,
        maxY: a.output.y + physics.radiusCells + physics.gateHeightTolerance };
    const e = end.placement, margin = physics.captureRadius;
    const terminalRegion = { minX: Math.min(last.output.x, end.input.x, e.col) - margin, maxX: Math.max(last.output.x, end.input.x, e.col + 1) + margin,
        minZ: Math.min(last.output.z, end.input.z, e.row) - margin, maxZ: Math.max(last.output.z, end.input.z, e.row + 1) + margin,
        minY: e.layer + basinEvidence.floorCellHeight + physics.radiusCells - physics.captureHeightTolerance,
        maxY: Math.max(last.output.y, end.input.y) + physics.radiusCells + physics.gateHeightTolerance };
    return { version: REUSE_LANDING_VERSION, candidateId: candidate.candidateId, graph, nodes, end, physics, basinEvidence,
        plannedReusedEntities: audit.reusedEntities, transferType: 'contact', intermediate: { index, from: a, to: b, region: flightRegion }, terminalRegion };
}
export const initialReuseLandingState = contract => initialIntermediateState(contract);
export const reuseLandingMotionScope = (p, state, contract) => intermediateMotionScope(p, state, contract);
export function advanceReuseLandingState(state, prior, sample, step, contract) {
    advanceIntermediateState(state, prior, sample, step, contract);
    if (state.intermediateTransfer.releasedStep !== null) requireValid(contract.plannedReusedEntities.every(id => state.actualReusedEntities.includes(id)), 'release-before-reuse-completed');
    return state;
}
export function summarizeReuseLanding(state, trajectory, termination, effective, length, contract) {
    const summary = summarizeIntermediate(state, trajectory, termination, effective, length, contract), transfer = state.intermediateTransfer;
    const before = contract.plannedReusedEntities.filter(id => state.visits.filter(v => v.instanceId === id && v.exitStep !== null
        && transfer.releasedStep !== null && v.exitStep <= transfer.releasedStep).length > 1);
    const combined = before.length >= 2 && transfer.releasedStep !== null && transfer.airborneStep !== null && transfer.landedStep !== null;
    requireValid(!state.captured || combined, 'capture-without-reuse-then-landing');
    return { ...summary, observerVersion: REUSE_LANDING_VERSION, labelVersion: REUSE_LANDING_LABEL_VERSION, interfaceVersion: LOWER_LANDING_INTERFACE,
        reusedEntitiesBeforeTransfer: before, reuseThenLandingCompleted: combined };
}
export function replayReuseLanding(trajectory, candidate, basinEvidence, termination) {
    const c = createReuseLandingContract(candidate, basinEvidence), state = initialReuseLandingState(c);
    requireValid(Array.isArray(trajectory) && trajectory.length >= 2, 'missing-trajectory'); validateGeneralSample(trajectory[0], null, 0, c);
    let effective = 0, length = 0;
    for (let i = 1; i < trajectory.length; i++) {
        const a = trajectory[i - 1], b = trajectory[i]; validateGeneralSample(b, a, i, c);
        if (b.speed > c.physics.speedThreshold && reuseLandingMotionScope(b, state, c)) effective += b.time - a.time;
        length += Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z); advanceReuseLandingState(state, a, b, i, c);
    }
    return summarizeReuseLanding(state, trajectory, termination, effective, length, c);
}
