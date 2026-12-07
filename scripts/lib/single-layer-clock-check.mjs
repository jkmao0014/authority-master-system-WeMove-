// Clock-only variants of the current production source; never write runtime files.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {PROJECT_ROOT, sha} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {contactBoreObservation} from '../../algorithms/track_gnn/scripts/lib/rendered-contacted-bore-observer-v2.mjs';
import {physicalMetrics} from '../../algorithms/track_gnn/scripts/lib/rendered-contact-calibration-v3.mjs';
import {goodQuality} from '../../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
const engines = new Map();
export async function clockEngine(frequency) {
    assert([1920,3840,7680].includes(frequency));
    if (engines.has(frequency)) return engines.get(frequency);
    const directory = resolve(PROJECT_ROOT,'assets/vendor/wemove-numerics/v1');
    const original = readFileSync(resolve(directory,'marble-sim.mjs'),'utf8');
    let code = original;
    const once=(from,to)=>{assert.equal(code.split(from).length,2);code=code.replace(from,to);};
    once("import * as RAPIER from './rapier.mjs';",'import * as RAPIER from '+JSON.stringify(pathToFileURL(resolve(directory,'rapier.mjs')).href)+';');
    if (frequency !== 3840) {
        const match=code.match(/export const PHYSICS_PROFILE = Object.freeze\((\{[^\n]+\})\);/);
        assert(match);
        const profile=JSON.parse(match[1]);
        Object.assign(profile,{id:profile.id+'-clock-'+frequency,time_step_s:1/frequency,
            solver_substeps:frequency/240,solver_frequency_hz:frequency});
        once(match[1],JSON.stringify(profile));
    }
    const canonicalCode=code;
    once('progress = () => {}, observe = () => {}) {','progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body}); } elapsed = (step + 1) / 240;');
    const load=source=>import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
    const value={engine:await load(code),canonical:await load(canonicalCode),originalSHA256:sha(original),
        clockSHA256:sha(canonicalCode),instrumentedSHA256:sha(code),frequency};
    engines.set(frequency,value);return value;
}
export async function clockCheck(entry,frequency) {
    const {plan,scheme}=entry.static,variant=await clockEngine(frequency),catalog=renderedCatalog();
    const check=catalog.WTrack.check(scheme),meshes=nativeProbeMeshes(scheme);
    const endpoints={start:catalog.WTrack.endpoint(scheme,scheme.start),finish:catalog.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected};
    const trace=[],solverTrace=[];let parameters;
    const simulation=await variant.engine.simulate(scheme,meshes,endpoints,()=>{},sample=>{
        if(sample.parameters)parameters=sample.parameters;
        const {parameters:ignored,...frame}=sample;trace.push(frame);
        if(frame.t===0)solverTrace.push({t:0,p:frame.p,v:frame.v,w:frame.w});
    },({step,substep,body})=>{
        const vec=v=>[v.x,v.y,v.z];
        solverTrace.push({t:(step*(frequency/240)+substep+1)/frequency,p:vec(body.translation()),v:vec(body.linvel()),w:vec(body.angvel())});
    });
    assert.equal(parameters.dt,Math.fround(1/frequency));assert.deepEqual(parameters.gravity,[0,0,-9.81]);
    assert.equal(parameters.iterations,8);assert.equal(parameters.predictionDistance,Math.fround(.002));
    assert.deepEqual(scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
    const observation=contactBoreObservation(plan,trace,solverTrace,simulation,frequency);
    const record={plan,scheme,trace,solverTrace,simulation,parameters,observation};
    const quality=physicalMetrics({...record,trace:solverTrace}),qualityPassed=goodQuality(quality);
    const canonicalTrace=[];let canonicalParameters;
    const canonicalSimulation=await variant.canonical.simulate(scheme,meshes,endpoints,()=>{},sample=>{
        if(sample.parameters)canonicalParameters=sample.parameters;
        const {parameters:ignored,...frame}=sample;canonicalTrace.push(frame);
    });
    assert.deepEqual(canonicalParameters,parameters);assert.deepEqual(canonicalTrace,trace);assert.deepEqual(canonicalSimulation,simulation);
    return {frequency,record,quality,passed:observation.status==='success'&&qualityPassed,
        productionParity:{passed:true,exactTraceAndSimulation:true,originalSHA256:variant.originalSHA256,
            clockSHA256:variant.clockSHA256,instrumentedSHA256:variant.instrumentedSHA256},trainingEligible:false};
}
export function qualifyClocks(defaultValue, probes, maximumRelativeSpread=.05) {
    assert.deepEqual(probes.map(probe=>probe.frequency).sort((a,b)=>a-b),[1920,7680]);
    const runs=[{frequency:3840,passed:defaultValue.label.status==='success',time_s:defaultValue.label.successfulEffectiveMotionTime_s},
        ...probes.map(probe=>({frequency:probe.frequency,passed:probe.passed,
            time_s:probe.passed?probe.record.observation.movingReleaseToCapture_s:null}))].sort((a,b)=>a.frequency-b.frequency);
    const allPassed=runs.every(run=>run.passed&&run.time_s>0);
    const mean=allPassed?runs.reduce((sum,run)=>sum+run.time_s,0)/3:null;
    const relativeSpread=allPassed?(Math.max(...runs.map(run=>run.time_s))-Math.min(...runs.map(run=>run.time_s)))/mean:null;
    return {passed:allPassed&&relativeSpread<=maximumRelativeSpread,runs,relativeSpread,maximumRelativeSpread,
        definition:'All three clocks must pass the original ordered route, MK, contact and energy checks; (max time - min time) / mean time <= threshold.',
        trainingEligible:false,realWorldValidated:false};
}
