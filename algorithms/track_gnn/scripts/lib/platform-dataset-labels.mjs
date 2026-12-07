import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { sha, stable } from './platform-simulation.mjs';
export const LABEL_VERSION = 'platform-ordered-completion-training-labels-v1';
export const OBSERVER_POLICY = Object.freeze({ gateHorizontalTolerance: .25, gateHeightTolerance: .16,
    speedThresholdCells: .025, speedThreshold_mps: .0012, cellSize_mm: 48, timeStep_s: 1 / 240 });
const need = (ok, why) => { if (!ok) throw Error('platform-dataset-label: ' + why); };
export const LABEL_RULES = Object.freeze({ version: LABEL_VERSION,
    completion: 'all ordered nonterminal exits + all declared airborne transfers + qualified MK contact before frozen platform stop',
    timeTarget: 'observer effective moving seconds, only for successful records; stop/tail/stationary duration never a positive reward',
    negatives: 'explicit irreversible ordered/flight violation, or no success at platform rested/grounded/left_workspace termination',
    censored: 'no success or irreversible violation before goal tail or safety budget ends; not automatically a negative',
    errors: 'execution failure -> all target masks false; missing/corrupted evidence -> abort construction, never manufacture negative',
    scope: 'deterministic simulation under fixed release, solver, observer and stopping policy; not real-world feasibility proof',
    observerPolicy: OBSERVER_POLICY });

export function validateObserverSettings(s) {
    need(s?.physics?.cellSize === 48 && s.physics.gateHorizontalTolerance === .25 && s.physics.gateHeightTolerance === .16
        && s.physics.speedThreshold === .025, 'observation settings differ from frozen label protocol');
    need(s.basinRule && s.basinEvidence && s.visits.length >= 2, 'missing static observation evidence');
}
export function derivePlatformLabel(record, { environmentHash, profile, protocolHash } = {}) {
    if (record.runStatus === 'execution-error') {
        need(record.executionError, 'execution error without evidence');
        return { version: LABEL_VERSION, protocolHash, status: 'execution-error', captureLabel: null, classificationMask: false,
            successfulEffectiveMotionTime_s: null, timeRegressionMask: false, reason: 'execution-error', realWorldValidated: false };
    }
    need(record.runStatus === 'completed' && record.executionError === null, 'incomplete execution');
    need(record.environmentHash === environmentHash && sha(stable(record.environment)) === environmentHash, 'environment identity');
    const sim = record.simulation, o = record.observation;
    need(stable(sim.ball) === stable(profile.ball) && stable(sim.gravity_mps2) === '[0,0,-9.81]' && sim.time_step_s === 1 / 240, 'actual engine parameters');
    need(o && o.observerVersion === record.environment.observerVersion && o.radius_m === profile.ball.radius_m, 'observer version/radius');
    need(Number.isInteger(o.steps) && o.steps > 0 && Math.abs(o.steps / 240 - sim.elapsed_s) < 1e-9 && /^[a-f0-9]{64}$/.test(record.stepSHA256), 'incomplete step observation');
    need(o.gateTolerances.horizontalCells === .25 && o.gateTolerances.heightCells === .16, 'gate settings');
    need(Number.isFinite(o.effectiveTime_s) && o.effectiveTime_s >= 0 && o.effectiveTime_s <= sim.elapsed_s + 1e-9, 'invalid effective time');
    need(Array.isArray(o.visits) && o.visits.length === o.expectedExits
        && o.completedExits === o.visits.filter(v => v.exitStep !== null).length, 'visit bookkeeping');
    const flights = o.flights.filter(Boolean), irreversibleFlight = flights.some(f => f.regionViolations > 0);
    let status, value = null, reason, time = null;
    if (o.captureObserved) {
        need(o.capture && !o.failure && !irreversibleFlight && o.completedExits === o.expectedExits, 'unsupported success claim');
        need(o.visits.every((v, i) => v.contactStep !== null && v.exitStep !== null && v.contactStep <= v.exitStep
            && v.exitStep <= o.capture.step && (!i || o.visits[i - 1].exitStep < v.exitStep)), 'success exit/contact order');
        need(flights.every(f => f.releasedStep !== null && f.airborneStep !== null && f.landedStep !== null
            && f.releasedStep <= f.airborneStep && f.airborneStep <= f.landedStep && f.landedStep <= o.capture.step), 'missing declared flight evidence');
        need(o.capture.observation?.qualified === true && Math.abs(o.capture.time - o.capture.step / 240) < 1e-9
            && o.capture.time <= sim.elapsed_s && o.effectiveTime_s <= o.capture.time + 1e-9 && o.effectiveTime_s > 0, 'capture/time evidence');
        status = 'success'; value = 1; reason = 'ordered-exits-declared-flights-and-MK'; time = o.effectiveTime_s;
    } else if (o.failure || irreversibleFlight) {
        status = 'failure'; value = 0; reason = o.failure?.kind ?? 'declared-flight-region-violation';
    } else if (['rested', 'grounded', 'left_workspace'].includes(sim.termination.cause)) {
        status = 'failure'; value = 0; reason = sim.termination.cause;
    } else if (['goal_passed', 'safety_limit'].includes(sim.termination.cause)) {
        status = 'censored'; reason = sim.termination.cause;
    } else throw Error('platform-dataset-label: unreviewed stop cause ' + sim.termination.cause);
    return { version: LABEL_VERSION, protocolHash, status, captureLabel: value, classificationMask: value !== null,
        successfulEffectiveMotionTime_s: time, timeRegressionMask: status === 'success', reason,
        captureTime_s: status === 'success' ? o.capture.time : null, observationHorizon_s: sim.elapsed_s,
        scope: 'fixed-platform-stop-policy', realWorldValidated: false };
}

export function staticTrainingInput(source, runtime, candidateId) {
    validateObserverSettings(source);
    const context = runtime.contextForCandidate(source, { candidateId });
    const { WTrack } = createRequire(import.meta.url)(resolve(runtime.bundleRoot, 'packages/compiled/core.cjs'));
    const endpoint = WTrack.endpoint(context.scheme, context.scheme.start), n = endpoint.normal, a = endpoint.position_m;
    const ball = runtime.profile.ball;
    const p = n[2] > .5 ? a.map((x, i) => x + n[i] * (ball.radius_m + .001)) : a.map((x, i) => x - n[i] * ball.radius_m * 1.6);
    const s = structuredClone(source);
    s.initialPosition = { x: p[0] / .048, y: p[2] / .048, z: -p[1] / .048 };
    s.physics = { version: 'fixed-platform-dataset-physics-v1', cellSize: 48, gravityCells: -9.81 / .048,
        friction: ball.friction, restitution: ball.restitution, linearDamping: .005, angularDamping: .04,
        radiusCells: ball.radius_m / .048, mass: 7800 * 4 * Math.PI * ball.radius_m ** 3 / 3,
        initialSpeedCells: ball.initial_speed_mps / .048, timeStep: 1 / 240, maxTime: 45, stallWait: .5,
        speedThreshold: .025, gateHorizontalTolerance: .25, gateHeightTolerance: .16,
        captureRadius: source.physics.captureRadius, captureHeightTolerance: source.physics.captureHeightTolerance,
        releasePolicy: 'platform-endpoint-based', profileId: runtime.profile.id, labelVersion: LABEL_VERSION };
    return { static: s, physicalContext: context, releasePosition_m: p };
}

export function physicalDatasetKey(s) {
    const order = new Map(s.entities.map((e, i) => [e.instanceId, i]));
    return sha(stable({ entities: s.entities.map(e => [e.modelName, e.col, e.row, e.layer, ((Math.round(e.rotation / (Math.PI / 2)) % 4) + 4) % 4]),
        visits: s.visits.map(v => [order.get(v.instanceId), v.modelName, v.modeId, v.input, v.output, v.inputDir, v.outputDir, v.terminal]),
        transitions: s.transitions, workspace: s.workspace, initialPosition: s.initialPosition, physics: s.physics,
        basinEvidence: s.basinEvidence, basinRule: s.basinRule }));
}
export function assertStaticOnly(value) {
    const forbidden = new Set(['label', 'labels', 'evaluation', 'observation', 'prediction', 'predictions', 'score', 'trajectory',
        'captureLabel', 'captureObserved', 'captureEvidence', 'effectiveMotionTime', 'successfulEffectiveMotionTime',
        'successfulEffectiveMotionTime_s', 'termination', 'runStatus', 'record', 'results']);
    const visit = v => { if (v && typeof v === 'object') for (const [key, x] of Object.entries(v)) {
        need(!forbidden.has(key), 'outcome field in model input: ' + key); visit(x);
    } }; visit(value); return true;
}
