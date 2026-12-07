// Read-only substep instrumentation of the actual production source; exact trace parity is mandatory.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {unifiedNumericsEngine} from './rendered-unified-numerics-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';
import {contactBoreObservation} from './rendered-contacted-bore-observer-v2.mjs';
import {physicalMetrics} from './rendered-contact-calibration-v3.mjs';
import {goodQuality} from './rendered-numerical-unification-v1.mjs';
import {pose3dEnvironment} from './rendered-pose3d-live-v1.mjs';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
import {runBullet, revision as bulletRevision} from '../../../../packages/marble-physics/bullet.mjs';
let instrumented;
export async function diagnosticProductionEngine(){
 await unifiedNumericsEngine();if(instrumented)return instrumented;
 const dir=resolve(root,'assets/vendor/wemove-numerics/v1'),original=readFileSync(resolve(dir,'marble-sim.mjs'),'utf8');let code=original;
 const once=(a,b)=>{assert.equal(code.split(a).length,2,a);code=code.replace(a,b);};
 once("import * as RAPIER from './rapier.mjs';",'import * as RAPIER from '+JSON.stringify(pathToFileURL(resolve(dir,'rapier.mjs')).href)+';');
 once('progress = () => {}, observe = () => {}) {','progress = () => {}, observe = () => {}, diagnose = () => {}) {');
 once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
  'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body}); } elapsed = (step + 1) / 240;');
 instrumented={engine:await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),originalSHA256:sha(original),instrumentedSHA256:sha(code)};
 return instrumented;
}
export async function simulatePose3dCandidate(entry,{checkQuality=true}={}){
 if(process.env.WEMOVE_LIVE_BULLET==='1') return simulatePose3dBullet(entry);
 const {plan,scheme}=entry.static,catalog=renderedCatalog(),check=catalog.WTrack.check(scheme),instrument=await diagnosticProductionEngine(),
  endpoints={start:catalog.WTrack.endpoint(scheme,scheme.start),finish:catalog.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},meshes=nativeProbeMeshes(scheme),
  trace=[],solverTrace=[],digest=createHash('sha256');let parameters;
 const simulation=await instrument.engine.simulate(scheme,meshes,endpoints,()=>{},sample=>{
  if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...frame}=sample;trace.push(frame);digest.update(JSON.stringify(frame)+'\n');
  if(frame.t===0)solverTrace.push({t:0,p:frame.p,v:frame.v,w:frame.w});
 },({step,substep,body})=>{const vec=v=>[v.x,v.y,v.z];solverTrace.push({t:(step*16+substep+1)/3840,p:vec(body.translation()),v:vec(body.linvel()),w:vec(body.angvel())});});
 assert.deepEqual(parameters.gravity,[0,0,-9.81]);assert.equal(parameters.dt,Math.fround(1/3840));assert.equal(parameters.iterations,8);assert.equal(parameters.predictionDistance,Math.fround(.002));
 assert.deepEqual(scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
 const environment=pose3dEnvironment(),observation=contactBoreObservation(plan,trace,solverTrace,simulation,3840),
  record={candidateId:entry.candidateId,plan,scheme,trace,solverTrace,simulation,parameters,observation,...environment,stepSHA256:digest.digest('hex'),trainingEligible:false};
 const quality=checkQuality?physicalMetrics({...record,trace:solverTrace}):null,qualityPassed=!checkQuality||goodQuality(quality),
  status=observation.status==='success'&&!qualityPassed?'numerically-uncertain':observation.status,
  label={status,reason:status==='numerically-uncertain'?'raw-mesh-or-energy-quality-check':observation.reason,
   captureLabel:status==='success'?1:status==='failure'?0:null,classificationMask:status==='success'||status==='failure',
   timeRegressionMask:status==='success',successfulEffectiveMotionTime_s:status==='success'?observation.movingReleaseToCapture_s:null,
   captureTime_s:status==='success'?observation.captureTime_s:null,singleProfileOnly:true,sixSettingQualified:false,realWorldValidated:false};
 const canonical=await unifiedNumericsEngine(),productionTrace=[];let productionParameters;
 const productionSimulation=await canonical.simulate(scheme,meshes,endpoints,()=>{},sample=>{if(sample.parameters)productionParameters=sample.parameters;const{parameters:ignored,...frame}=sample;productionTrace.push(frame);});
 assert.deepEqual(productionParameters,parameters);assert.deepEqual(productionTrace,trace);assert.deepEqual(productionSimulation,simulation);
 return{record,label,quality,productionParity:{passed:true,frames:trace.length,solverFrames:solverTrace.length,originalSHA256:instrument.originalSHA256,
  instrumentedSHA256:instrument.instrumentedSHA256,exactTraceAndSimulation:true},trainingEligible:false};
}
export async function simulatePose3dBullet(entry) {
 const {plan,scheme}=entry.static,{WTrack}=renderedCatalog(),check=WTrack.check(scheme);
 const endpoints={start:WTrack.endpoint(scheme,scheme.start),finish:WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected};
 const {simulation,observations:trace,solver:solverTrace}=await runBullet(scheme,nativeProbeMeshes(scheme),endpoints,{observe:true,substeps:true});
 const observation=contactBoreObservation(plan,trace,solverTrace,simulation,3840);
 const {status,reason}=observation, success=status==="success";
 const seconds=success?simulation.goal_reached_at_s:null;
 const label={status,reason,captureLabel:success?1:status==="failure"?0:null,classificationMask:success||status==="failure",
  timeRegressionMask:success,successfulEffectiveMotionTime_s:seconds,captureTime_s:seconds,realWorldValidated:false};
 const record={...pose3dEnvironment(),candidateId:entry.candidateId,plan,scheme,trace,solverTrace,simulation,observation,physicsRevision:bulletRevision,trainingEligible:false};
 return {record,label,trainingEligible:false};
}
