// Same240Hz ordered-completion rules; explicitly validate the new3840Hz solver.
// Historical validators and label masks are left untouched.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {BALL} from './rendered-v085-data-v1.mjs';
export const LABEL_VERSION='rendered-unified-numerics-label-v1';
const need=(ok,why)=>{if(!ok)throw Error('numerics-label: '+why);};
export function derivePlatformLabel(record, { environmentHash, profile, protocolHash } = {}) {
    if (record.runStatus === 'execution-error') {
        need(record.executionError, 'execution error without evidence');
        return { version: LABEL_VERSION, protocolHash, status: 'execution-error', captureLabel: null, classificationMask: false,
            successfulEffectiveMotionTime_s: null, timeRegressionMask: false, reason: 'execution-error', realWorldValidated: false };
    }
    need(record.runStatus === 'completed' && record.executionError === null, 'incomplete execution');
    need(record.environmentHash === environmentHash && sha(stable(record.environment)) === environmentHash, 'environment identity');
    const sim = record.simulation, o = record.observation;
    need(record.parameters?.dt === Math.fround(1 / 3840) && record.parameters.iterations === 8 && record.parameters.predictionDistance === Math.fround(.002) && record.environment.numerics?.id === 'rendered-unified-numerics-v1', 'actual numerical solver profile');
    need(stable(sim.ball) === stable(profile.ball) && stable(sim.gravity_mps2) === '[0,0,-9.81]' && sim.time_step_s === 1 / 3840 && sim.observation_time_step_s === 1 / 240 && sim.solver_substeps === 16 && sim.physics_profile_id === 'rendered-unified-numerics-v1', 'actual engine parameters');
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
        scope: 'shared-numerics-fixed-platform-stop-policy', realWorldValidated: false };
}

export function fixedNumericsLabel(r,protocolHash){
 assert.deepEqual(r.simulation.ball,BALL);
 const base=derivePlatformLabel(r,{environmentHash:r.environmentHash,profile:{ball:BALL},protocolHash}),captureTime=r.observation.capture?.time??Infinity,
 transfers=r.simulation.transitions.filter(t=>t.kind==='free_flight'&&t.start_s<captureTime&&t.from_instance!==t.to_instance);
 if(base.status==='success'&&transfers.length)return{...base,status:'failure',captureLabel:0,classificationMask:true,successfulEffectiveMotionTime_s:null,timeRegressionMask:false,captureTime_s:null,reason:'undeclared-inter-block-flight',orderedStatus:base.status,interBlockFlights:transfers.length};
 return{...base,orderedStatus:base.status,interBlockFlights:transfers.length};
}
