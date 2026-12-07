import * as RAPIER from '../../src/rapier.es.js';
import { resolve } from 'node:path';
import { DIRS } from '../../assets/vendor/motion-design/Math.js';
import { initializeChannelRapier } from './physical-channel-rapier.mjs';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { GENERAL_PHYSICS as physics, validateGeneralSample } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { createReuseLandingContract, initialReuseLandingState, reuseLandingMotionScope, advanceReuseLandingState,
    summarizeReuseLanding, replayReuseLanding } from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';

// New observer adapter only. World, colliders, mass, CCD and all physical settings
// are the P28 baseline. Initial direction follows the task's measured first port.
export async function runReuseLandingTrial(candidate, { root, basinEvidence, physicalContextHash }) {
    if (!root || !/^[a-f0-9]{64}$/.test(physicalContextHash)) throw Error('P33-missing-runtime-context');
    const contract = createReuseLandingContract(candidate, basinEvidence), release = auditPhysicalRelease(candidate, root), p = physics, s = p.cellSize;
    if (release.status !== 'reference-clearance-compatible') throw Error('P33-unverified-release');
    const d = DIRS[contract.nodes[0].mode.inputTravelDir], initialVelocity = { x: d.x * p.initialSpeedCells, y: 0, z: d.z * p.initialSpeedCells };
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
            .setLinvel(initialVelocity.x * s, 0, initialVelocity.z * s).setCcdEnabled(true).setLinearDamping(p.linearDamping).setAngularDamping(p.angularDamping));
        const bc = world.createCollider(RAPIER.ColliderDesc.ball(p.radiusCells * s).setMass(p.mass).setFriction(p.friction).setRestitution(p.restitution), ball);
        const inertia = ball.principalInertia(), bodyProperties = { mass: ball.mass(), principalInertiaWorld: { x: inertia.x, y: inertia.y, z: inertia.z } };
        const trajectory = [{ time: 0, ...initialPosition, velocity: initialVelocity, angularVelocity: { x: 0, y: 0, z: 0 }, speed: p.initialSpeedCells, contacts: [] }];
        const state = initialReuseLandingState(contract); validateGeneralSample(trajectory[0], null, 0, contract);
        let termination = 'timeout', effective = 0, length = 0, lastMotion = 0;
        for (let step = 1; step <= Math.round(p.maxTime / p.timeStep); step++) {
            world.step(); const position = ball.translation(), v = ball.linvel(), w = ball.angvel();
            const sample = { time: step * p.timeStep, x: position.x / s, y: position.y / s, z: position.z / s,
                velocity: { x: v.x / s, y: v.y / s, z: v.z / s }, angularVelocity: { x: w.x, y: w.y, z: w.z }, speed: Math.hypot(v.x, v.y, v.z) / s, contacts: [] };
            for (const [id, collider] of colliders) world.contactPair(bc, collider, m => { if ((m.numContacts() || m.numSolverContacts()) && !sample.contacts.includes(id)) sample.contacts.push(id); });
            const prior = trajectory.at(-1); validateGeneralSample(sample, prior, step, contract);
            if (sample.speed > p.speedThreshold && reuseLandingMotionScope(sample, state, contract)) effective += sample.time - prior.time;
            length += Math.hypot(sample.x - prior.x, sample.y - prior.y, sample.z - prior.z);
            advanceReuseLandingState(state, prior, sample, step, contract); trajectory.push(sample);
            if (state.captured) { termination = 'captured'; break; } if (state.failureType) { termination = state.failureType; break; }
            if (sample.speed > p.speedThreshold) lastMotion = sample.time;
            if (sample.y < -1 || sample.x < 0 || sample.z < 0 || sample.x > candidate.graph.workspace.cols || sample.z > candidate.graph.workspace.rows) { termination = 'fell-out'; break; }
            if (sample.time - lastMotion > p.stallWait) { termination = 'stalled'; break; }
        }
        return { candidateId: candidate.candidateId, physicalContextHash, trialIndex: 0, runStatus: 'completed', executionError: null,
            engine: 'Rapier3D', engineVersion: RAPIER.version(), physics: p, initialPosition, bodyProperties, triangleEvidence, colliderFriction,
            ballFriction: bc.friction(), trajectory, termination, evaluation: summarizeReuseLanding(state, trajectory, termination, effective, length, contract),
            trainingEligible: false, formalTrainingEligible: false };
    } finally { world.free(); }
}
export function validateReuseLandingRecord(record, candidate, { root, basinEvidence, physicalContextHash }) {
    const contract = createReuseLandingContract(candidate, basinEvidence);
    if (record.candidateId !== candidate.candidateId || record.physicalContextHash !== physicalContextHash || record.trialIndex !== 0
        || record.trainingEligible !== false || record.formalTrainingEligible !== false) throw Error('P33-record-context');
    if (record.runStatus === 'execution-error') {
        if (!record.executionError || record.trajectory != null || record.evaluation != null || record.captureLabel !== null || record.labelMask !== false) throw Error('P33-unmasked-execution-error');
        return true;
    }
    if (record.runStatus !== 'completed' || record.executionError !== null || record.engine !== 'Rapier3D' || record.engineVersion !== RAPIER.version()
        || JSON.stringify(record.physics) !== JSON.stringify(physics)) throw Error('P33-record-physics-or-engine');
    const first = record.trajectory?.[0], expected = auditPhysicalRelease(candidate, root).initialPosition, d = DIRS[contract.nodes[0].mode.inputTravelDir];
    if (!first || JSON.stringify(record.initialPosition) !== JSON.stringify(expected) || first.x !== expected.x || first.y !== expected.y || first.z !== expected.z
        || JSON.stringify(first.velocity) !== JSON.stringify({ x: d.x * physics.initialSpeedCells, y: 0, z: d.z * physics.initialSpeedCells })
        || Object.values(first.angularVelocity).some(v => v !== 0)) throw Error('P33-initial-state-changed');
    if (record.triangleEvidence.length !== candidate.graph.entities.length || record.colliderFriction.length !== candidate.graph.entities.length
        || [...record.colliderFriction, record.ballFriction].some(f => !Number.isFinite(f) || Math.abs(f - physics.friction) > 1e-6)) throw Error('P33-collider-or-friction-changed');
    for (const e of candidate.graph.entities) {
        const mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName)), actual = record.triangleEvidence.find(v => v.instanceId === e.instanceId);
        if (!actual || actual.sha256 !== mesh.sha256 || actual.triangles !== mesh.triangleCount) throw Error('P33-mesh-changed');
    }
    if (Math.abs(record.bodyProperties.mass - physics.mass) > 1e-6 || !Number.isFinite(record.bodyProperties.mass)
        || !Object.values(record.bodyProperties.principalInertiaWorld).every(v => Number.isFinite(v) && v > 0)) throw Error('P33-body-properties');
    if (JSON.stringify(replayReuseLanding(record.trajectory, candidate, basinEvidence, record.termination)) !== JSON.stringify(record.evaluation)) throw Error('P33-observer-replay-mismatch');
    const last = record.trajectory.at(-1);
    if (record.termination === 'fell-out' && !(last.y < -1 || last.x < 0 || last.z < 0 || last.x > candidate.graph.workspace.cols || last.z > candidate.graph.workspace.rows)) throw Error('P33-unproved-fell-out');
    if (record.termination === 'stalled' && last.time - (record.trajectory.filter(p => p.speed > physics.speedThreshold).at(-1)?.time ?? 0) <= physics.stallWait) throw Error('P33-unproved-stalled');
    if (record.termination === 'missed-capture' && Math.abs(last.time - physics.maxTime) > 1e-8) throw Error('P33-incomplete-missed-capture');
    return true;
}
