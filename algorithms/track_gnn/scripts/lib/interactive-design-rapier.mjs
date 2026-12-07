// Independent interactive admission; the simulation loop and validator are copied exactly from the frozen 120s runtime.
// No TRAIN-role impersonation; no old physical labels or parameters are changed.
import * as RAPIER from '../../src/rapier.es.js';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { DIRS } from '../../assets/vendor/motion-design/Math.js';
import { initializeChannelRapier } from './physical-channel-rapier.mjs';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { validateGeneralSample } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { DIAGNOSTIC_PHYSICS as physics, createHorizonContract, initialHorizonState, horizonMotionScope, advanceHorizonState, summarizeHorizon, replayHorizon,
    HORIZON_OBSERVER_VERSION, HORIZON_LABEL_VERSION, EXTENDED_SCOPE_VERSION } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';

export const INTERACTIVE_RUNTIME_VERSION = 'interactive-design-rapier-v1';
const requireValid = (ok, why) => { if (!ok) throw Error('Interactive-runtime-' + why); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const sha = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const outside = (p, c) => p.y < -1 || p.x < 0 || p.z < 0 || p.x > c.graph.workspace.cols || p.z > c.graph.workspace.rows;
function runtimeOptions(options) {
    const { root, basinEvidence, physicalContextHash, sourceContextHash, reservedRole, ...extra } = options ?? {};
    requireValid(root && basinEvidence && /^[a-f0-9]{64}$/.test(physicalContextHash) && /^[a-f0-9]{64}$/.test(sourceContextHash)
        && reservedRole === 'interactive-development' && !Object.keys(extra).length, 'options-or-override');
    return { root, basinEvidence, physicalContextHash, sourceContextHash, reservedRole };
}
export function interactiveExecutionError(candidate, options, error) {
    const { physicalContextHash, sourceContextHash, reservedRole } = runtimeOptions(options);
    return { candidateId: candidate.candidateId, candidateSHA256: sha(candidate), physicalContextHash, sourceContextHash, reservedRole,
        runtimeVersion: INTERACTIVE_RUNTIME_VERSION, observerVersion: HORIZON_OBSERVER_VERSION, labelVersion: HORIZON_LABEL_VERSION, scopeVersion: EXTENDED_SCOPE_VERSION, diagnosticOnly: true,
        trialIndex: 0, runStatus: 'execution-error', executionError: error?.stack ?? String(error),
        trajectory: null, evaluation: null, captureLabel: null, labelMask: false, trainingEligible: false, formalTrainingEligible: false };
}
// The world/mesh/body/contact construction and external stop policy are copied
// from the frozen P28/P33 baseline. P53-B changes the observation horizon only; event ordering and material settings remain frozen.
export async function runInteractiveTrial(candidate, options) {
    const { root, basinEvidence, physicalContextHash, sourceContextHash, reservedRole } = runtimeOptions(options);
    const contract = createHorizonContract(candidate, basinEvidence), release = auditPhysicalRelease(candidate, root), p = physics, s = p.cellSize;
    requireValid(release.status === 'reference-clearance-compatible', 'release-pending');
    const startedAtUtc = new Date().toISOString(), d = DIRS[contract.nodes[0].mode.inputTravelDir];
    const initialVelocity = { x: d.x * p.initialSpeedCells, y: 0, z: d.z * p.initialSpeedCells };
    await initializeChannelRapier(); const world = new RAPIER.World({ x: 0, y: p.gravityCells * s, z: 0 }); world.timestep = p.timeStep;
    const colliders = new Map(), triangleEvidence = [], colliderFriction = [], colliderRestitution = [];
    try {
        for (const e of candidate.graph.entities) {
            const mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName));
            const body = world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation((e.col + .5) * s, (e.layer + .5) * s, (e.row + .5) * s)
                .setRotation({ x: 0, y: Math.sin(e.rotation / 2), z: 0, w: Math.cos(e.rotation / 2) }));
            const collider = world.createCollider(RAPIER.ColliderDesc.trimesh(mesh.vertices, mesh.indices).setFriction(p.friction).setRestitution(p.restitution), body);
            colliders.set(e.instanceId, collider); triangleEvidence.push({ instanceId: e.instanceId, sha256: mesh.sha256, triangles: mesh.triangleCount });
            colliderFriction.push(collider.friction()); colliderRestitution.push(collider.restitution());
        }
        const initialPosition = release.initialPosition;
        const ball = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(initialPosition.x * s, initialPosition.y * s, initialPosition.z * s)
            .setLinvel(initialVelocity.x * s, 0, initialVelocity.z * s).setCcdEnabled(true).setLinearDamping(p.linearDamping).setAngularDamping(p.angularDamping));
        const bc = world.createCollider(RAPIER.ColliderDesc.ball(p.radiusCells * s).setMass(p.mass).setFriction(p.friction).setRestitution(p.restitution), ball);
        const inertia = ball.principalInertia(), bodyProperties = { mass: ball.mass(), principalInertiaWorld: { x: inertia.x, y: inertia.y, z: inertia.z } };
        const trajectory = [{ time: 0, ...initialPosition, velocity: initialVelocity, angularVelocity: { x: 0, y: 0, z: 0 }, speed: p.initialSpeedCells, contacts: [] }];
        const state = initialHorizonState(contract); validateGeneralSample(trajectory[0], null, 0, contract);
        let termination = 'timeout', effective = 0, length = 0, lastMotion = 0;
        for (let step = 1; step <= Math.round(p.maxTime / p.timeStep); step++) {
            // One initial velocity only: no channel guidance, seam loss, resets or impulses.
            world.step(); const position = ball.translation(), v = ball.linvel(), w = ball.angvel();
            const sample = { time: step * p.timeStep, x: position.x / s, y: position.y / s, z: position.z / s,
                velocity: { x: v.x / s, y: v.y / s, z: v.z / s }, angularVelocity: { x: w.x, y: w.y, z: w.z }, speed: Math.hypot(v.x, v.y, v.z) / s, contacts: [] };
            for (const [id, collider] of colliders) world.contactPair(bc, collider, m => {
                if ((m.numContacts() || m.numSolverContacts()) && !sample.contacts.includes(id)) sample.contacts.push(id);
            });
            const prior = trajectory.at(-1); validateGeneralSample(sample, prior, step, contract);
            if (sample.speed > p.speedThreshold && horizonMotionScope(sample, state, contract)) effective += sample.time - prior.time;
            length += Math.hypot(sample.x - prior.x, sample.y - prior.y, sample.z - prior.z);
            advanceHorizonState(state, prior, sample, step, contract); trajectory.push(sample);
            if (state.captured) { termination = 'captured'; break; }
            if (state.failureType) { termination = state.failureType; break; }
            if (sample.speed > p.speedThreshold) lastMotion = sample.time;
            if (outside(sample, candidate)) { termination = 'fell-out'; break; }
            if (sample.time - lastMotion > p.stallWait) { termination = 'stalled'; break; }
        }
        return { candidateId: candidate.candidateId, candidateSHA256: sha(candidate), physicalContextHash, sourceContextHash, reservedRole,
            runtimeVersion: INTERACTIVE_RUNTIME_VERSION, observerVersion: HORIZON_OBSERVER_VERSION, labelVersion: HORIZON_LABEL_VERSION, scopeVersion: EXTENDED_SCOPE_VERSION, diagnosticOnly: true,
            trialIndex: 0, runStatus: 'completed', executionError: null, startedAtUtc, finishedAtUtc: new Date().toISOString(),
            engine: 'Rapier3D', engineVersion: RAPIER.version(), physics: p, initialPosition, bodyProperties, triangleEvidence, colliderFriction,
            colliderRestitution, ballFriction: bc.friction(), ballRestitution: bc.restitution(),
            trajectory, termination, evaluation: summarizeHorizon(state, trajectory, termination, effective, length, contract),
            trainingEligible: false, formalTrainingEligible: false };
    } finally { world.free(); }
}
export function validateInteractiveRecord(record, candidate, options) {
    const { root, basinEvidence, physicalContextHash, sourceContextHash, reservedRole } = runtimeOptions(options);
    const finite = value => {
        if (typeof value === 'number') requireValid(Number.isFinite(value), 'nonfinite');
        else if (value && typeof value === 'object') Object.values(value).forEach(finite);
    };
    finite(record);
    requireValid(record.candidateId === candidate.candidateId && record.candidateSHA256 === sha(candidate)
        && record.physicalContextHash === physicalContextHash && record.sourceContextHash === sourceContextHash && record.reservedRole === reservedRole
        && record.runtimeVersion === INTERACTIVE_RUNTIME_VERSION && record.observerVersion === HORIZON_OBSERVER_VERSION && record.labelVersion === HORIZON_LABEL_VERSION
        && record.scopeVersion === EXTENDED_SCOPE_VERSION && record.diagnosticOnly === true && record.trialIndex === 0 && record.trainingEligible === false && record.formalTrainingEligible === false, 'record-context');
    if (record.runStatus === 'execution-error') {
        requireValid(typeof record.executionError === 'string' && record.executionError.length > 0 && record.trajectory === null && record.evaluation === null
            && record.captureLabel === null && record.labelMask === false, 'unmasked-execution-error'); return true;
    }
    requireValid(record.runStatus === 'completed' && record.executionError === null && record.engine === 'Rapier3D' && record.engineVersion === RAPIER.version()
        && same(record.physics, physics), 'physics-or-engine');
    requireValid(Number.isFinite(Date.parse(record.startedAtUtc)) && Number.isFinite(Date.parse(record.finishedAtUtc))
        && Date.parse(record.finishedAtUtc) >= Date.parse(record.startedAtUtc), 'runtime-times');
    const c = createHorizonContract(candidate, basinEvidence), first = record.trajectory?.[0], expected = auditPhysicalRelease(candidate, root).initialPosition;
    const d = DIRS[c.nodes[0].mode.inputTravelDir];
    requireValid(first && same(record.initialPosition, expected) && first.x === expected.x && first.y === expected.y && first.z === expected.z
        && same(first.velocity, { x: d.x * physics.initialSpeedCells, y: 0, z: d.z * physics.initialSpeedCells })
        && same(first.angularVelocity, { x: 0, y: 0, z: 0 }), 'initial-state');
    const n = candidate.graph.entities.length;
    requireValid(record.triangleEvidence?.length === n && new Set(record.triangleEvidence.map(e => e.instanceId)).size === n
        && record.colliderFriction?.length === n && record.colliderRestitution?.length === n
        && [...record.colliderFriction, record.ballFriction].every(f => Number.isFinite(f) && Math.abs(f - physics.friction) < 1e-6)
        && [...record.colliderRestitution, record.ballRestitution].every(f => Number.isFinite(f) && Math.abs(f - physics.restitution) < 1e-6), 'material-or-mesh');
    for (const e of candidate.graph.entities) {
        const mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', e.modelName)), actual = record.triangleEvidence.find(t => t.instanceId === e.instanceId);
        requireValid(actual && actual.sha256 === mesh.sha256 && actual.triangles === mesh.triangleCount, 'mesh-changed');
    }
    requireValid(record.bodyProperties && Number.isFinite(record.bodyProperties.mass) && Math.abs(record.bodyProperties.mass - physics.mass) < 1e-6
        && Object.values(record.bodyProperties.principalInertiaWorld).length === 3
        && Object.values(record.bodyProperties.principalInertiaWorld).every(v => Number.isFinite(v) && v > 0), 'body-properties');
    requireValid(['captured', 'wrong-order', 'timeout', 'fell-out', 'stalled'].includes(record.termination), 'unsupported-termination');
    const replay = replayHorizon(record.trajectory, candidate, basinEvidence, record.termination);
    requireValid(same(replay, record.evaluation), 'online-offline-replay-mismatch');
    // Check the same external stops at every step, not just a plausible last sample.
    let lastMotion = 0;
    for (let i = 1; i < record.trajectory.length; i++) {
        const sample = record.trajectory[i]; if (sample.speed > physics.speedThreshold) lastMotion = sample.time;
        const external = outside(sample, candidate) ? 'fell-out' : sample.time - lastMotion > physics.stallWait ? 'stalled' : null;
        if (i < record.trajectory.length - 1) requireValid(external === null, 'missed-earlier-stop');
        else if (!['captured', 'wrong-order'].includes(record.termination)) requireValid(record.termination === (external ?? 'timeout'), 'unproved-termination');
    }
    return true;
}




