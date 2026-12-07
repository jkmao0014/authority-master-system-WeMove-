// Experimental full-route screen. Production engine and models remain untouched.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {routeCode} from './rendered-origin-route-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';
import {reorderTriangles} from './rendered-contact-stability-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {create3DObserver,label3D} from './rendered-3d-observer-v1.mjs';
import {physicalMetrics} from './rendered-contact-calibration-v3.mjs';
import {sha} from './platform-simulation.mjs';
export function otherDescentCode(frequency){
 assert([15360,30720].includes(frequency));let code=routeCode(15360);
 if(frequency===30720){for(const[a,b]of[['world.timestep = 1 / 15360;','world.timestep = 1 / 30720;'],['substep<64;','substep<128;'],['origin-route-15360','origin-route-30720']]){assert.equal(code.split(a).length,2,a);code=code.replace(a,b);}}
 return code;
}
export async function otherDescentRun(job){
 const code=otherDescentCode(job.frequency),engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
 const c=renderedCatalog(),check=c.WTrack.check(job.scheme),original=nativeProbeMeshes(job.scheme),source=original.find(m=>m.id==='source');
 assert(source);assert.deepEqual(source.quaternion_xyzw,[0,0,0,1]);
 assert.deepEqual(job.scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
 const translation=[-Math.fround(source.position_m[0]),-Math.fround(source.position_m[1]),0];
 const meshes=original.map(m=>({...m,positions:reorderTriangles(m.positions,job.order),position_m:m.position_m.map((x,i)=>Math.fround(x)+translation[i])}));
 const endpoint=e=>({...e,position_m:e.position_m.map((x,i)=>i<2?Math.fround(x)+translation[i]:x)});
 const start=c.WTrack.endpoint(job.scheme,job.scheme.start),finish=c.WTrack.endpoint(job.scheme,job.scheme.finish);assert(start.normal[2]>.5);
 const trace=[],observer=create3DObserver(job.plan),digest=createHash('sha256');let parameters;
 const simulation=await engine.simulate(job.scheme,meshes,{start:endpoint(start),finish:endpoint(finish),route:check.route,connected:check.connected},()=>{},f=>{
  if(f.parameters)parameters=f.parameters;const{parameters:ignored,...frame}=f;frame.p=frame.p.map((x,i)=>x-translation[i]);
  trace.push(frame);observer.observe(frame);digest.update(JSON.stringify(frame)+'\n');
 });
 assert.equal(parameters.dt,Math.fround(1/job.frequency));assert.equal(parameters.iterations,12);assert.equal(parameters.predictionDistance,Math.fround(.00005));
 assert.equal(simulation.stop_policy.safety_budget_s,8);
 const record={plan:job.plan,scheme:job.scheme,trace,simulation,parameters,observation:observer.summarize(simulation),stepSHA256:digest.digest('hex'),trainingEligible:false};
 return{id:job.id,caseId:job.caseId,frequency:job.frequency,profile:'other-descent-'+job.frequency,order:job.order,codeSHA256:sha(code),translation_m:translation,
  record,label:{...label3D(record),qualification:'Retrospective two-layer development screen; experimental rebased coordinate/solver settings,8s safety limit. Not a production or training label.'},
  metrics:physicalMetrics(record),trainingEligible:false,diagnosticOnly:true};
}
