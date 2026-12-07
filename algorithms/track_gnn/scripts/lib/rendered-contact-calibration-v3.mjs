// Offline numerical calibration. Nothing in this module changes the live engine.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {stabilityEngineCode,reorderTriangles} from './rendered-contact-stability-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';
import {create3DObserver,label3D} from './rendered-3d-observer-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {modelQuery,applyR,transpose} from './rendered-two-layer-plans-v1.mjs';
import {completionManifest} from './rendered-completion-engine-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';
export const PROFILES=Object.freeze([
 {id:'fix-tight-3840',flags:152,substeps:16,iterations:12,prediction_m:.00005},
 {id:'fix-tight-7680',flags:152,substeps:32,iterations:12,prediction_m:.00005},
 {id:'original',flags:0,substeps:1,iterations:8,prediction_m:.002},
 {id:'fix-original',flags:152,substeps:1,iterations:8,prediction_m:.002},
 {id:'fix-small-480',flags:152,substeps:2,iterations:12,prediction_m:.0002},
 {id:'fix-small-960',flags:152,substeps:4,iterations:12,prediction_m:.0002},
 {id:'fix-small-1920',flags:152,substeps:8,iterations:12,prediction_m:.0002},
 {id:'fix-tight-960',flags:152,substeps:4,iterations:12,prediction_m:.00005},
 {id:'raw-small-960',flags:0,substeps:4,iterations:12,prediction_m:.0002},
]);
export function calibratedCode(profile){
 assert([0,152].includes(profile.flags)&&[1,2,4,8,16,32].includes(profile.substeps));assert([8,12].includes(profile.iterations));assert(profile.prediction_m>=.00005&&profile.prediction_m<=.002);
 let code=stabilityEngineCode({flags:0});const once=(a,b)=>{assert.equal(code.split(a).length,2,a);code=code.replace(a,b);};
 once('progress = () => {}, observe = () => {}) {','progress = () => {}, observe = () => {}, diagnose = () => {}) {');
 once('world.timestep = 1 / 240;',`world.timestep = 1 / ${240*profile.substeps};`);
 once('world.integrationParameters.numSolverIterations = 8;',`world.integrationParameters.numSolverIterations = ${profile.iterations};`);
 once('world.integrationParameters.normalizedPredictionDistance = PHYSICS_PROFILE.prediction_distance_m;',`world.integrationParameters.normalizedPredictionDistance = ${profile.prediction_m};`);
 if(profile.flags)once('PHYSICS_PROFILE.internal_edges_models.includes(scheme.definitions[item.definition_ref]?.model_id) ? PHYSICS_PROFILE.internal_edges_flags : 0',String(profile.flags));
 once('world.step(); elapsed = (step + 1) / 240;',`for(let substep=0;substep<${profile.substeps};substep++){const before={p:vector(body.translation()),v:vector(body.linvel())};world.step();diagnose({step:step+1,substep,before,world,body,sphere,ids});} elapsed = (step + 1) / 240;`);
 once("physics_profile_id: PHYSICS_PROFILE.id,",`physics_profile_id: ${JSON.stringify('contact-calibration-v3-'+profile.id)},`);
 return code;
}
export function closestSurface(record,frame){
 let minimum=frame.p[2]*1000,nearest='ground',inside=false;
 for(const e of record.plan.entities){const p=applyR(transpose(e.r),frame.p.map((x,i)=>x*1000-e.center_mm[i]));
  if(p.some(x=>Math.abs(x)>34))continue;const q=modelQuery(e.model).query,d=q.distance(p);
  if(d<minimum){minimum=d;nearest=e.id;inside=q.inside(p);}
 }
 return{distance_mm:minimum,nearest,inside,penetration_mm:inside?8+minimum:Math.max(0,8-minimum)};
}
export function physicalMetrics(record,{stride=1}={}){
 const radius=record.scheme.ball.radius_m,energy=f=>.5*f.v.reduce((s,x)=>s+x*x,0)+.2*radius**2*f.w.reduce((s,x)=>s+x*x,0)+9.81*f.p[2],initialEnergy=energy(record.trace[0]);
 let maximumEnergyGain=0,maximumPenetration=0,maxAt=null,insideSamples=0,samples=0;
 for(let i=0;i<record.trace.length;i++){const frame=record.trace[i];maximumEnergyGain=Math.max(maximumEnergyGain,energy(frame)-initialEnergy);
  if(i<80||i%stride===0||i===record.trace.length-1){const a=closestSurface(record,frame);samples++;if(a.inside)insideSamples++;if(a.penetration_mm>maximumPenetration){maximumPenetration=a.penetration_mm;maxAt={step:i,...a};}}
 }
 return{initialEnergyPerMass_Jpkg:initialEnergy,maxEnergyGainPerMass_Jpkg:maximumEnergyGain,maxSampledPenetration_mm:maximumPenetration,maxAt,insideSamples,samples,stride,
  qualification:'Sphere-to-nearest-raw-surface distance and mechanical energy checked on every saved240Hz frame. External solver substeps and CCD internal steps are not sampled; not a continuous penetration guarantee.'};
}
export async function simulateCalibrated(plan,scheme,profile,order='native',{normals=false,metrics=true}={}){
 const code=calibratedCode(profile),engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),catalog=renderedCatalog(),check=catalog.WTrack.check(scheme),observer=create3DObserver(plan),trace=[],digest=createHash('sha256'),contact=[];let parameters;
 const meshes=nativeProbeMeshes(scheme).map(m=>({...m,positions:reorderTriangles(m.positions,order)}));
 const simulation=await engine.simulate(scheme,meshes,{start:catalog.WTrack.endpoint(scheme,scheme.start),finish:catalog.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},()=>{},sample=>{if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...frame}=sample;trace.push(frame);digest.update(JSON.stringify(frame)+'\n');observer.observe(frame);},x=>{
  if(!normals||x.step>80)return;const pairs=[];
  x.world.contactPairsWith(x.sphere,other=>{const id=x.ids.get(other.handle);if(!['source','receiver'].includes(id))return;const rows=[];
   x.world.contactPair(x.sphere,other,(m,flipped)=>{let impulse=0;for(let i=0;i<m.numContacts();i++)impulse+=m.contactImpulse(i);if(!m.numSolverContacts()&&!impulse)return;
    const n=m.normal(),normal=[n.x,n.y,n.z].map(v=>flipped?v:-v);const points=Array.from({length:m.numSolverContacts()},(_,i)=>{const p=m.solverContactPoint(i);return{point_m:[p.x,p.y,p.z],distance_m:m.solverContactDist(i)};});rows.push({normalFromSurface:normal,observedImpulse_Ns:impulse,solverContacts:points});});
   pairs.push({id,rows});});contact.push({step:x.step,substep:x.substep,before:x.before,after:{p:[x.body.translation().x,x.body.translation().y,x.body.translation().z],v:[x.body.linvel().x,x.body.linvel().y,x.body.linvel().z]},pairs});
 });
 const m=completionManifest(),environment={version:'rendered-contact-calibration-v3',engineSHA256:m.nativeEngineSHA256,rapierSHA256:m.rapierSHA256,profile,order,codeSHA256:sha(code),ball:scheme.ball,gravity:[0,0,-9.81],sample_dt_s:1/240,solver_dt_s:1/(240*profile.substeps),flagsScope:profile.flags?'ALL static triangle meshes including1/MK':'Original native model rule'};
 const record={id:plan.id,plan,scheme,environment,environmentHash:sha(stable(environment)),simulation,parameters,trace,stepSHA256:digest.digest('hex'),observation:observer.summarize(simulation),trainingEligible:false};
 return{record,label:{...label3D(record),qualification:'Offline calibration; no model evaluation or training admission.'},metrics:metrics?physicalMetrics(record):null,contact,trainingEligible:false,diagnosticOnly:true};
}
