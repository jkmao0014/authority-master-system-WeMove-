// P51 independent geometry validators: frozen creators copied with only their entity upper bound changed.
// Runtime transition/timing semantics are reused, not reimplemented or guided.
import { validateChannelWalk } from './PhysicalChannelPlanning.js';
import { measuredPortConnection } from './MeasuredPhysicalChannels.js';
import { NONUNIFORM_GEOMETRY_VERSION, NONUNIFORM_PROOF_HASHES } from './NonuniformPhysicalChannels.js';
import { validateMkBasinEvidence } from './MkBasinCapture.js';
import { GENERAL_PHYSICS } from './GeneralOrderedBasinObserver.js';
import { LOWER_LANDING_INTERFACE } from './ReuseThenLandingObserver.js';
const GENERAL_OBSERVER_VERSION='extended-general-contract-p51-v1';
const INTERMEDIATE_OBSERVER_VERSION='extended-intermediate-contract-p51-v1';
const REUSE_LANDING_VERSION='extended-reuse-landing-contract-p51-v1';
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const point=p=>p&&[p.x,p.y,p.z].every(Number.isFinite);
const requireValid=(ok,reason)=>{if(!ok)throw Error('P51-observer: '+reason);};
export function createExtendedGeneralContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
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
        && graph.entities.filter(e => e.modelName !== '1.glb').length <= 24 && graph.workspace.layers <= 2, 'scope-exceeded');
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

export function createExtendedIntermediateContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
    requireValid(JSON.stringify(physics) === JSON.stringify(GENERAL_PHYSICS), 'physics-override'); validateMkBasinEvidence(basinEvidence);
    const graph = candidate.graph, nodes = candidate.walk.map(id => graph.nodes.find(n => n.channelId === id)), end = graph.nodes.find(n => n.channelId === candidate.endChannelId);
    requireValid(nodes.length >= 5 && nodes.length + 1 <= 32 && nodes.every(n => n && !n.terminal && n.mode.geometryStatus === 'verified'
        && n.mode.transferType === 'contact' && ['straight', 'curve', 'drop'].includes(n.mode.ability)), 'invalid-ordered-walk');
    const functional = graph.entities.filter(e => e.modelName !== '1.glb'), visited = new Set([...nodes.map(n => n.instanceId), end?.instanceId]);
    requireValid(functional.length >= 6 && functional.length <= 24 && graph.workspace.layers <= 2 && functional.every(e => visited.has(e.instanceId)), 'scope-or-unused-entity');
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

export function createExtendedReuseLandingContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
    requireValid(JSON.stringify(physics) === JSON.stringify(GENERAL_PHYSICS), 'physics-override'); validateMkBasinEvidence(basinEvidence);
    const graph = candidate.graph, nodes = candidate.walk.map(id => graph.nodes.find(n => n.channelId === id)), end = graph.nodes.find(n => n.channelId === candidate.endChannelId);
    requireValid(nodes.length >= 5 && nodes.length + 1 <= 32 && nodes.every(n => n && !n.terminal && n.mode.geometryStatus === 'verified'
        && n.mode.transferType === 'contact' && ['straight', 'curve', 'drop'].includes(n.mode.ability)), 'invalid-ordered-walk');
    const functional = graph.entities.filter(e => e.modelName !== '1.glb'), visited = new Set([...nodes.map(n => n.instanceId), end?.instanceId]);
    requireValid(functional.length >= 6 && functional.length <= 24 && graph.workspace.layers === 2 && functional.every(e => visited.has(e.instanceId)), 'scope-or-unused-entity');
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

