import * as RAPIER from '../../src/rapier.es.js';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { initializeChannelRapier } from './physical-channel-rapier.mjs';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { runGeneralOrderedTrial, validateGeneralOrderedRecord } from './general-ordered-rapier.mjs';
import { GENERAL_PHYSICS as physics, validateGeneralSample } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { createIntermediateContract, initialIntermediateState, intermediateMotionScope, advanceIntermediateState,
    summarizeIntermediate, replayIntermediateTrajectory } from '../../assets/vendor/motion-design/IntermediateFlightObserver.js';

// Additive runtime adapter. P25's registered 11->4 interface and observer stay unchanged;
// admission to the exact P27 frozen candidate set is enforced by the batch controller.
export async function runBalancedTrial(candidate, options) {
    if (!candidate.intermediateTransfers) return runGeneralOrderedTrial(candidate, options);
    const { root, basinEvidence, physicalContextHash } = options;
    if (!root || !/^[a-f0-9]{64}$/.test(physicalContextHash)) throw Error('P28-missing-runtime-context');
    const contract = createIntermediateContract(candidate, basinEvidence), p = physics, s = p.cellSize, release = auditPhysicalRelease(candidate, root);
    if (release.status !== 'reference-clearance-compatible' || contract.nodes[0].mode.inputTravelDir !== 0) throw Error('P28-unverified-eastward-release');
    await initializeChannelRapier(); const world = new RAPIER.World({ x: 0, y: p.gravityCells * s, z: 0 }); world.timestep = p.timeStep;
    const colliders = new Map(), triangleEvidence = [], colliderFriction = [];
    try {
        for (const e of candidate.graph.entities) {
            const mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName));
            const body = world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation((e.col + .5) * s, (e.layer + .5) * s, (e.row + .5) * s)
                .setRotation({ x: 0, y: Math.sin(e.rotation / 2), z: 0, w: Math.cos(e.rotation / 2) }));
            const collider = world.createCollider(RAPIER.ColliderDesc.trimesh(mesh.vertices, mesh.indices).setFriction(p.friction).setRestitution(p.restitution), body);
            colliders.set(e.instanceId, collider); triangleEvidence.push({ instanceId: e.instanceId, sha256: mesh.sha256, triangles: mesh.triangleCount }); colliderFriction.push(collider.friction());
        }
        const initialPosition = release.initialPosition;
        const ball = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(initialPosition.x * s, initialPosition.y * s, initialPosition.z * s)
            .setLinvel(p.initialSpeedCells * s, 0, 0).setCcdEnabled(true).setLinearDamping(p.linearDamping).setAngularDamping(p.angularDamping));
        const bc = world.createCollider(RAPIER.ColliderDesc.ball(p.radiusCells * s).setMass(p.mass).setFriction(p.friction).setRestitution(p.restitution), ball);
        const inertia = ball.principalInertia(), bodyProperties = { mass: ball.mass(), principalInertiaWorld: { x: inertia.x, y: inertia.y, z: inertia.z } };
        const trajectory = [{ time: 0, ...initialPosition, velocity: { x: p.initialSpeedCells, y: 0, z: 0 }, angularVelocity: { x: 0, y: 0, z: 0 }, speed: p.initialSpeedCells, contacts: [] }];
        const state = initialIntermediateState(contract); validateGeneralSample(trajectory[0], null, 0, contract);
        let termination = 'timeout', effective = 0, length = 0, lastMotion = 0;
        for (let step = 1; step <= Math.round(p.maxTime / p.timeStep); step++) {
            // No guidance, seam penalties, velocity reassignment or extra impulses.
            world.step(); const position = ball.translation(), v = ball.linvel(), w = ball.angvel();
            const sample = { time: step * p.timeStep, x: position.x / s, y: position.y / s, z: position.z / s,
                velocity: { x: v.x / s, y: v.y / s, z: v.z / s }, angularVelocity: { x: w.x, y: w.y, z: w.z }, speed: Math.hypot(v.x, v.y, v.z) / s, contacts: [] };
            for (const [id, collider] of colliders) world.contactPair(bc, collider, m => { if ((m.numContacts() || m.numSolverContacts()) && !sample.contacts.includes(id)) sample.contacts.push(id); });
            const prior = trajectory.at(-1); validateGeneralSample(sample, prior, step, contract);
            if (sample.speed > p.speedThreshold && intermediateMotionScope(sample, state, contract)) effective += sample.time - prior.time;
            length += Math.hypot(sample.x - prior.x, sample.y - prior.y, sample.z - prior.z);
            advanceIntermediateState(state, prior, sample, step, contract); trajectory.push(sample);
            if (state.captured) { termination = 'captured'; break; } if (state.failureType) { termination = state.failureType; break; }
            if (sample.speed > p.speedThreshold) lastMotion = sample.time;
            if (sample.y < -1 || sample.x < 0 || sample.z < 0 || sample.x > candidate.graph.workspace.cols || sample.z > candidate.graph.workspace.rows) { termination = 'fell-out'; break; }
            if (sample.time - lastMotion > p.stallWait) { termination = 'stalled'; break; }
        }
        return { candidateId: candidate.candidateId, physicalContextHash, trialIndex: 0, runStatus: 'completed', executionError: null,
            engine: 'Rapier3D', engineVersion: RAPIER.version(), physics: p, initialPosition, bodyProperties, triangleEvidence,
            colliderFriction, ballFriction: bc.friction(), trajectory, termination,
            evaluation: summarizeIntermediate(state, trajectory, termination, effective, length, contract), trainingEligible: false, formalTrainingEligible: false };
    } finally { world.free(); }
}

export function validateBalancedRecord(record, candidate, { root, basinEvidence, physicalContextHash }) {
    if (!candidate.intermediateTransfers) return validateGeneralOrderedRecord(record, candidate, { root, basinEvidence, physicalContextHash });
    createIntermediateContract(candidate, basinEvidence);
    if (record.candidateId !== candidate.candidateId || record.physicalContextHash !== physicalContextHash || record.trialIndex !== 0
        || record.trainingEligible !== false || record.formalTrainingEligible !== false) throw Error('P28-record-context-mismatch');
    if (record.runStatus === 'execution-error') {
        if (!record.executionError || record.trajectory != null || record.evaluation != null || record.captureLabel !== null || record.labelMask !== false) throw Error('P28-unmasked-execution-error');
        return true;
    }
    if (record.runStatus !== 'completed' || record.executionError !== null || record.engine !== 'Rapier3D' || record.engineVersion !== RAPIER.version()
        || JSON.stringify(record.physics) !== JSON.stringify(physics)) throw Error('P28-invalid-physical-record');
    const initial = record.trajectory?.[0], expected = auditPhysicalRelease(candidate, root).initialPosition;
    if (!initial || JSON.stringify(record.initialPosition) !== JSON.stringify(expected) || initial.x !== expected.x || initial.y !== expected.y || initial.z !== expected.z
        || JSON.stringify(initial.velocity) !== JSON.stringify({ x: physics.initialSpeedCells, y: 0, z: 0 }) || Object.values(initial.angularVelocity).some(v => v !== 0)) throw Error('P28-initial-state-changed');
    if (record.triangleEvidence.length !== candidate.graph.entities.length || record.colliderFriction.length !== candidate.graph.entities.length
        || [...record.colliderFriction, record.ballFriction].some(f => !Number.isFinite(f) || Math.abs(f - physics.friction) > 1e-6)) throw Error('P28-collider-or-friction-changed');
    for (const e of candidate.graph.entities) {
        const mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName)), actual = record.triangleEvidence.find(v => v.instanceId === e.instanceId);
        if (!actual || actual.sha256 !== mesh.sha256 || actual.triangles !== mesh.triangleCount) throw Error('P28-mesh-changed');
    }
    if (Math.abs(record.bodyProperties.mass - physics.mass) > 1e-6 || !Number.isFinite(record.bodyProperties.mass)
        || !Object.values(record.bodyProperties.principalInertiaWorld).every(v => Number.isFinite(v) && v > 0)) throw Error('P28-invalid-body-properties');
    const replay = replayIntermediateTrajectory(record.trajectory, candidate, basinEvidence, record.termination);
    if (JSON.stringify(replay) !== JSON.stringify(record.evaluation)) throw Error('P28-observer-replay-mismatch');
    const last = record.trajectory.at(-1);
    if (record.termination === 'fell-out' && !(last.y < -1 || last.x < 0 || last.z < 0 || last.x > candidate.graph.workspace.cols || last.z > candidate.graph.workspace.rows)) throw Error('P28-unproved-fell-out');
    if (record.termination === 'stalled' && last.time - (record.trajectory.filter(p => p.speed > physics.speedThreshold).at(-1)?.time ?? 0) <= physics.stallWait) throw Error('P28-unproved-stalled');
    if (record.termination === 'missed-capture' && Math.abs(last.time - physics.maxTime) > 1e-8) throw Error('P28-incomplete-missed-capture');
    return true;
}

export function cachedRecordValidator(rows, options, validate = validateBalancedRecord) {
    const byId = new Map(rows.map(r => [r.candidate.candidateId, r.candidate])), verified = new Map();
    return (record, id) => {
        const candidate = byId.get(id);
        if (!candidate || record.candidateId !== id || record.physicalContextHash !== options.physicalContextHash) throw Error('P28-unselected-or-context-mismatched-record');
        const finite = v => { if (typeof v === 'number' && !Number.isFinite(v)) throw Error('P28-nonfinite'); if (v && typeof v === 'object') Object.values(v).forEach(finite); };
        finite(record);
        const payloadHash = createHash('sha256').update(JSON.stringify(record)).digest('hex');
        if (verified.get(id) !== payloadHash) {
            validate(record, candidate, options);
            if (record.runStatus === 'completed' && record.engineVersion !== RAPIER.version()) throw Error('P28-engine-version-mismatch');
            verified.set(id, payloadHash);
        }
        return true;
    };
}
