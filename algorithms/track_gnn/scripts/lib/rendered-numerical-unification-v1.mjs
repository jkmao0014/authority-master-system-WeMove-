// Controlled numerical experiments. Frozen historical engines/data are never rewritten.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';
import {calibratedCode,physicalMetrics} from './rendered-contact-calibration-v3.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';
import {reorderTriangles} from './rendered-contact-stability-v1.mjs';
import {batchObservation} from './rendered-multilayer-batch-physics-v1.mjs';
import {create3DObserver,label3D} from './rendered-3d-observer-v1.mjs';
import {sha} from './platform-simulation.mjs';

export function numericalCode(profile,horizon=1){
 const substeps=profile.frequency/240;assert(Number.isInteger(substeps)&&substeps>=1&&substeps<=128);
 let code=calibratedCode({...profile,id:profile.id,substeps:Math.min(substeps,32)});
 const once=(a,b)=>{assert.equal(code.split(a).length,2,a);code=code.replace(a,b);};
 if(substeps>32){once('world.timestep = 1 / 7680;',`world.timestep = 1 / ${profile.frequency};`);once('substep<32;',`substep<${substeps};`);}
 once('safety_budget_s:45',`safety_budget_s:${horizon}`);
 return code;
}
export const goodQuality=m=>m.maxEnergyGainPerMass_Jpkg<=.005&&m.maxSampledPenetration_mm<=.25&&m.insideSamples===0;
export async function numericalRun(job){
 const {candidate:c,profile:p,order='native',rebased=false,horizon=1}=job,code=numericalCode(p,horizon),engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
 const original=nativeProbeMeshes(c.scheme),anchor=original.find(m=>m.id===c.scheme.start.instance_id),translation=rebased?[-Math.fround(anchor.position_m[0]),-Math.fround(anchor.position_m[1]),0]:[0,0,0];
 const meshes=original.map(m=>({...m,positions:reorderTriangles(m.positions,order),position_m:rebased?m.position_m.map((x,i)=>Math.fround(x)+translation[i]):m.position_m}));
 const endpoint=e=>({...e,position_m:rebased?e.position_m.map((x,i)=>i<2?Math.fround(x)+translation[i]:x):e.position_m});
 const catalog=renderedCatalog(),check=catalog.WTrack.check(c.scheme),trace=[],solverTrace=[],digest=createHash('sha256');let parameters;
 const begin=performance.now();
 const simulation=await engine.simulate(c.scheme,meshes,{start:endpoint(catalog.WTrack.endpoint(c.scheme,c.scheme.start)),finish:endpoint(catalog.WTrack.endpoint(c.scheme,c.scheme.finish)),route:check.route,connected:check.connected},()=>{},sample=>{
  if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...f}=sample;f.p=f.p.map((x,i)=>x-translation[i]);trace.push(f);digest.update(JSON.stringify(f)+'\n');if(f.t===0)solverTrace.push({t:0,p:f.p,v:f.v,w:f.w});
 },({step,substep,body})=>{const vector=x=>[x.x,x.y,x.z];solverTrace.push({t:((step-1)*(p.frequency/240)+substep+1)/p.frequency,p:vector(body.translation()).map((x,i)=>x-translation[i]),v:vector(body.linvel()),w:vector(body.angvel())});});
 const simulationWall_ms=performance.now()-begin;
 assert.equal(parameters.dt,Math.fround(1/p.frequency));assert.equal(parameters.iterations,p.iterations);assert.equal(parameters.predictionDistance,Math.fround(p.prediction_m));assert.deepEqual(parameters.gravity,[0,0,-9.81]);
 const record={plan:c.plan,scheme:c.scheme,trace,solverTrace,simulation,parameters,translation_m:translation,stepSHA256:digest.digest('hex'),trainingEligible:false};
 let observation,label;
 if(c.observer==='batch'){observation=batchObservation(c.plan,trace,solverTrace,simulation,p.frequency);label={status:observation.status,reason:observation.reason,successfulEffectiveMotionTime_s:observation.status==='success'?observation.captureTime_s:null};}
 else{const observer=create3DObserver(c.plan);trace.forEach(f=>observer.observe(f));record.observation=observer.summarize(simulation);observation=record.observation;label=label3D(record);}
 record.observation=observation;
 const energy=f=>.5*f.v.reduce((s,x)=>s+x*x,0)+.2*.008**2*f.w.reduce((s,x)=>s+x*x,0)+9.81*f.p[2],initial=energy(solverTrace[0]);
 let solverEnergyGain=0;for(const f of solverTrace)solverEnergyGain=Math.max(solverEnergyGain,energy(f)-initial);
 return{id:job.id,caseId:c.id,profile:p.id,settings:p,order,rebased,horizon,codeSHA256:sha(code),record,label,metrics:physicalMetrics(record),solverEnergyGain_Jpkg:solverEnergyGain,simulationWall_ms,trainingEligible:false};
}
