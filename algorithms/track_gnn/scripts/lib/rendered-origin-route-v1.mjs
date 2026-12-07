// Offline full-route validation of a coordinate transform, not a production engine.
import assert from'node:assert/strict';import{createHash}from'node:crypto';
import{calibratedCode,physicalMetrics}from'./rendered-contact-calibration-v3.mjs';import{nativeProbeMeshes}from'./rendered-receiver-probe-v1.mjs';import{reorderTriangles}from'./rendered-contact-stability-v1.mjs';import{renderedCatalog}from'./rendered-catalog-v1.mjs';import{create3DObserver,label3D}from'./rendered-3d-observer-v1.mjs';import{sha,stable}from'./platform-simulation.mjs';
export function routeCode(frequency){
 assert([7680,15360].includes(frequency));let code=calibratedCode({id:'origin-route-'+frequency,flags:152,substeps:32,iterations:12,prediction_m:.00005});
 const once=(a,b)=>{assert.equal(code.split(a).length,2,a);code=code.replace(a,b);};
 if(frequency===15360){once('world.timestep = 1 / 7680;','world.timestep = 1 / 15360;');once('substep<32;','substep<64;');}
 once('safety_budget_s:45','safety_budget_s:8');return code;
}
export async function originRoute(job){
 const code=routeCode(job.frequency),engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),c=renderedCatalog(),check=c.WTrack.check(job.scheme),original=nativeProbeMeshes(job.scheme),source=original.find(m=>m.id==='source');assert.deepEqual(source.quaternion_xyzw,[0,0,0,1]);
 const translation=job.rebased?[-Math.fround(source.position_m[0]),-Math.fround(source.position_m[1]),0]:[0,0,0],endpoint=e=>({...e,position_m:e.position_m.map((x,i)=>i<2?Math.fround(x)+translation[i]:x)}),meshes=original.map(m=>({...m,positions:reorderTriangles(m.positions,job.order),position_m:m.position_m.map((x,i)=>Math.fround(x)+translation[i])}));
 let maximumPoseRounding_mm=0;for(let i=0;i<meshes.length;i++)for(let k=0;k<3;k++)maximumPoseRounding_mm=Math.max(maximumPoseRounding_mm,Math.abs(Math.fround(meshes[i].position_m[k])-translation[k]-Math.fround(original[i].position_m[k]))*1000);
 const start=c.WTrack.endpoint(job.scheme,job.scheme.start),finish=c.WTrack.endpoint(job.scheme,job.scheme.finish);assert(start.normal[2]>.5,'This control validates top release only');
 const trace=[],digest=createHash('sha256'),observer=create3DObserver(job.plan);let parameters;
 const simulation=await engine.simulate(job.scheme,meshes,{start:endpoint(start),finish:endpoint(finish),route:check.route,connected:check.connected},()=>{},sample=>{if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...f}=sample;f.p=f.p.map((x,i)=>x-translation[i]);trace.push(f);digest.update(JSON.stringify(f)+'\n');observer.observe(f);});
 // Engine events retain rebased coordinates. The ordered observer only consumes transformed samples.
 const record={plan:job.plan,scheme:job.scheme,trace,simulation,parameters,observation:observer.summarize(simulation),stepSHA256:digest.digest('hex'),trainingEligible:false};
 const label={...label3D(record),qualification:'Eight-second offline full-route comparison. Unfinished8s is censored, not failed. Engine event positions are rebased, ordered observation samples are restored to original world coordinates.'};
 return {id:job.id,caseId:job.caseId,frequency:job.frequency,order:job.order,rebased:job.rebased,translation_m:translation,maximumPoseRounding_mm,codeSHA256:sha(code),record,label,metrics:physicalMetrics(record),trainingEligible:false,diagnosticOnly:true,environmentHash:sha(stable({translation,frequency:job.frequency,codeSHA256:sha(code),ball:job.scheme.ball})),qualification:'Horizontal coordinate transform only; every rigid-body pose is based on original Float32 stored pose. No steering, impulses, friction or gravity changes. Finite-ground boundaries remain remote. Stop/label safety budget8s is explicitly censored, not a45s label replacement.'};
}
