import * as RAPIER from '../../src/rapier.es.js';
import { resolve } from 'node:path';
import { initializeChannelRapier } from './physical-channel-rapier.mjs';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { DIRS } from '../../assets/vendor/motion-design/Math.js';
import { GENERAL_PHYSICS, createGeneralObserverContract, initialGeneralState, validateGeneralSample, generalMotionScope,
    advanceGeneralState, summarizeGeneralObservation, replayGeneralTrajectory } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

export async function runGeneralOrderedTrial(candidate, { root, basinEvidence, physicalContextHash } = {}) {
    if (!root || !/^[a-f0-9]{64}$/.test(physicalContextHash)) throw Error('P23-missing-runtime-context');
    const contract = createGeneralObserverContract(candidate, basinEvidence), p = GENERAL_PHYSICS, s = p.cellSize;
    const release = auditPhysicalRelease(candidate, root);
    if (release.status !== 'reference-clearance-compatible') throw Error('P23-release-not-verified');
    await initializeChannelRapier(); const world = new RAPIER.World({ x: 0, y: p.gravityCells * s, z: 0 }); world.timestep = p.timeStep;
    const colliders = new Map(), triangleEvidence = [], colliderFriction = [];
    try {
        for (const e of candidate.graph.entities) {
            const mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName)), body = world.createRigidBody(RAPIER.RigidBodyDesc.fixed()
                .setTranslation((e.col + 0.5) * s, (e.layer + 0.5) * s, (e.row + 0.5) * s)
                .setRotation({ x: 0, y: Math.sin(e.rotation / 2), z: 0, w: Math.cos(e.rotation / 2) }));
            const collider = world.createCollider(RAPIER.ColliderDesc.trimesh(mesh.vertices, mesh.indices).setFriction(p.friction).setRestitution(p.restitution), body);
            colliders.set(e.instanceId, collider); triangleEvidence.push({ instanceId: e.instanceId, sha256: mesh.sha256, triangles: mesh.triangleCount }); colliderFriction.push(collider.friction());
        }
        const first = contract.nodes[0], d = DIRS[first.mode.inputTravelDir], initialPosition = release.initialPosition;
        const ball = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(initialPosition.x * s, initialPosition.y * s, initialPosition.z * s)
            .setLinvel(d.x * p.initialSpeedCells * s, 0, d.z * p.initialSpeedCells * s).setCcdEnabled(true)
            .setLinearDamping(p.linearDamping).setAngularDamping(p.angularDamping));
        const bc = world.createCollider(RAPIER.ColliderDesc.ball(p.radiusCells * s).setMass(p.mass).setFriction(p.friction).setRestitution(p.restitution), ball);
        const inertia = ball.principalInertia(), bodyProperties = { mass: ball.mass(), principalInertiaWorld: { x: inertia.x, y: inertia.y, z: inertia.z } };
        const trajectory = [{ time: 0, ...initialPosition, velocity: { x: d.x * p.initialSpeedCells, y: 0, z: d.z * p.initialSpeedCells },
            angularVelocity: { x: 0, y: 0, z: 0 }, speed: p.initialSpeedCells, contacts: [] }], state = initialGeneralState(contract);
        validateGeneralSample(trajectory[0], null, 0, contract);
        let termination = 'timeout', effectiveMotionTime = 0, trajectoryLength = 0, lastMotion = 0;
        for (let step = 1; step <= Math.round(p.maxTime / p.timeStep); step++) {
            // Exactly one initial velocity. No per-brick penalties, guidance or later assignments.
            world.step(); const position = ball.translation(), v = ball.linvel(), w = ball.angvel();
            const sample = { time: step * p.timeStep, x: position.x / s, y: position.y / s, z: position.z / s,
                velocity: { x: v.x / s, y: v.y / s, z: v.z / s }, angularVelocity: { x: w.x, y: w.y, z: w.z },
                speed: Math.hypot(v.x, v.y, v.z) / s, contacts: [] };
            for (const [id, collider] of colliders) world.contactPair(bc, collider, manifold => {
                if ((manifold.numContacts() > 0 || manifold.numSolverContacts() > 0) && !sample.contacts.includes(id)) sample.contacts.push(id);
            });
            const prior = trajectory.at(-1); validateGeneralSample(sample, prior, step, contract);
            if (sample.speed > p.speedThreshold && generalMotionScope(sample, state, contract)) effectiveMotionTime += sample.time - prior.time;
            trajectoryLength += Math.hypot(sample.x - prior.x, sample.y - prior.y, sample.z - prior.z);
            advanceGeneralState(state, prior, sample, step, contract); trajectory.push(sample);
            if (state.captured) { termination = 'captured'; break; }
            if (state.failureType) { termination = state.failureType; break; }
            if (sample.speed > p.speedThreshold) lastMotion = sample.time;
            if (sample.y < -1 || sample.x < 0 || sample.z < 0 || sample.x > candidate.graph.workspace.cols || sample.z > candidate.graph.workspace.rows) { termination = 'fell-out'; break; }
            if (sample.time - lastMotion > p.stallWait) { termination = 'stalled'; break; }
        }
        const evaluation = summarizeGeneralObservation(state, trajectory, termination, effectiveMotionTime, trajectoryLength, contract);
        return { candidateId: candidate.candidateId, physicalContextHash, trialIndex: 0, runStatus: 'completed', executionError: null,
            engine: 'Rapier3D', engineVersion: RAPIER.version(), physics: p, initialPosition, bodyProperties, triangleEvidence,
            colliderFriction, ballFriction: bc.friction(), trajectory, termination, evaluation, trainingEligible: false, formalTrainingEligible: false };
    } finally { world.free(); }
}
export function validateGeneralOrderedRecord(record, candidate, { root, basinEvidence, physicalContextHash }) {
    if (record.candidateId !== candidate.candidateId || record.physicalContextHash !== physicalContextHash || record.trialIndex !== 0
        || record.trainingEligible !== false || record.formalTrainingEligible !== false) throw Error('P23-record-context-mismatch');
    if (record.runStatus === 'execution-error') {
        if (!record.executionError || record.trajectory != null || record.evaluation != null || record.captureLabel !== null || record.labelMask !== false) throw Error('P23-unmasked-execution-error');
        return true;
    }
    if (record.runStatus !== 'completed' || record.executionError !== null || record.engine !== 'Rapier3D'
        || JSON.stringify(record.physics) !== JSON.stringify(GENERAL_PHYSICS)) throw Error('P23-invalid-physical-record');
    const expectedInitial = auditPhysicalRelease(candidate, root).initialPosition;
    if (JSON.stringify(record.initialPosition) !== JSON.stringify(expectedInitial) || record.trajectory[0].x !== expectedInitial.x
        || record.trajectory[0].y !== expectedInitial.y || record.trajectory[0].z !== expectedInitial.z) throw Error('P23-release-changed');
    const direction = DIRS[candidate.graph.nodes.find(n => n.channelId === candidate.walk[0]).mode.inputTravelDir], initial = record.trajectory[0];
    if (initial.velocity.x !== direction.x * GENERAL_PHYSICS.initialSpeedCells || initial.velocity.y !== 0
        || initial.velocity.z !== direction.z * GENERAL_PHYSICS.initialSpeedCells || Object.values(initial.angularVelocity).some(v => v !== 0)) throw Error('P23-initial-velocity-changed');
    if (record.triangleEvidence.length !== candidate.graph.entities.length || record.colliderFriction.length !== candidate.graph.entities.length
        || [...record.colliderFriction, record.ballFriction].some(f => !Number.isFinite(f) || Math.abs(f - GENERAL_PHYSICS.friction) > 1e-6)) throw Error('P23-mesh-or-friction-changed');
    for (const e of candidate.graph.entities) {
        const expected = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName)), actual = record.triangleEvidence.find(v => v.instanceId === e.instanceId);
        if (!actual || actual.sha256 !== expected.sha256 || actual.triangles !== expected.triangleCount) throw Error('P23-collider-changed');
    }
    if (!Number.isFinite(record.bodyProperties.mass) || Math.abs(record.bodyProperties.mass - GENERAL_PHYSICS.mass) > 1e-6
        || !Object.values(record.bodyProperties.principalInertiaWorld).every(v => Number.isFinite(v) && v > 0)) throw Error('P23-invalid-body-properties');
    const replay = replayGeneralTrajectory(record.trajectory, candidate, basinEvidence, record.termination);
    if (JSON.stringify(replay) !== JSON.stringify(record.evaluation)) throw Error('P23-observer-replay-mismatch');
    const last = record.trajectory.at(-1);
    if (record.termination === 'fell-out' && !(last.y < -1 || last.x < 0 || last.z < 0 || last.x > candidate.graph.workspace.cols || last.z > candidate.graph.workspace.rows)) throw Error('P23-unproved-fell-out');
    if (record.termination === 'stalled') {
        const moving = record.trajectory.filter(p => p.speed > GENERAL_PHYSICS.speedThreshold).at(-1)?.time ?? 0;
        if (last.time - moving <= GENERAL_PHYSICS.stallWait) throw Error('P23-unproved-stalled');
    }
    if (record.termination === 'missed-capture' && Math.abs(last.time - GENERAL_PHYSICS.maxTime) > 1e-8) throw Error('P23-incomplete-missed-capture');
    return true;
}
