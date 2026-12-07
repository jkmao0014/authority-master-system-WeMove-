import assert from 'node:assert/strict';import {createHash} from 'node:crypto';
import {worldPort,applyR,transpose,modelQuery} from './rendered-two-layer-plans-v1.mjs';
import {otherDescentCode} from './rendered-other-descent-v1.mjs';import {calibratedCode,physicalMetrics} from './rendered-contact-calibration-v3.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';import {reorderTriangles} from './rendered-contact-stability-v1.mjs';
import {basinBoundaryClearance} from '../../assets/vendor/motion-design/MkBasinCapture.js';import {sha} from './platform-simulation.mjs';
export function batchCode(profile){
 return profile==='native-240'?calibratedCode({id:'batch-native',flags:0,substeps:1,iterations:8,prediction_m:.002}).replace('safety_budget_s:45','safety_budget_s:1'):
  otherDescentCode(Number(profile.split('-').at(-1))).replace('safety_budget_s:8','safety_budget_s:1');
}
export function gate(plan,steps,id,port,inward,after=-1){
 const e=plan.entities.find(e=>e.id===id),p=worldPort(e,port),n=p.normal.map(x=>inward?-x:x),signed=f=>f.p.reduce((s,x,i)=>s+(x*1000-p.position_mm[i])*n[i],0);
 for(let i=1;i<steps.length;i++){
  const a=steps[i-1],b=steps[i];if(b.t<after)continue;const da=signed(a),db=signed(b);if(!(da<=0&&db>=0&&db>da))continue;
  const f=-da/(db-da),point=a.p.map((x,j)=>x+(b.p[j]-x)*f),offset=Math.hypot(...point.map((x,j)=>x*1000-p.position_mm[j]));if(offset>4)continue;
  const local=applyR(transpose(e.r),point.map((x,j)=>x*1000-e.center_mm[j])),q=modelQuery(e.model).query,d=q.distance(local);if(d<7.75||q.inside(local))continue;
  return{time_s:a.t+(b.t-a.t)*f,point_m:point,offset_mm:offset,rawClearance_mm:d};
 }
 return null;
}
export function batchObservation(plan,trace,steps,simulation,frequency){
 const visits=[];let previous=0,missing=null;
 for(const [i,v] of plan.visits.slice(0,-1).entries()){
  const e=plan.entities.find(e=>e.id===v.id),input=worldPort(e,v.input),output=worldPort(e,v.output),isClosed=v.closedVertical===true;
  const entry=i===0&&input.normal[2]<.5?{time_s:0,point_m:trace[0].p,initialInside:true}:gate(plan,steps,v.id,v.input,true,previous-1/frequency);
  const exit=entry?gate(plan,steps,v.id,v.output,false,entry.time_s):null;
  const contacts=entry&&exit?trace.filter(f=>f.t>=entry.time_s-1/240&&f.t<=exit.time_s+1/240&&f.contacts.includes(v.id)):[];
  let radial=0;if(isClosed&&entry&&exit){assert(input.normal[2]===1&&output.normal[2]===-1);for(const f of steps)if(f.t>=entry.time_s&&f.t<=exit.time_s)radial=Math.max(radial,Math.hypot(f.p[0]*1000-e.center_mm[0],f.p[1]*1000-e.center_mm[1]));}
  const passed=Boolean(entry&&exit&&exit.time_s>entry.time_s&&entry.time_s>=previous-1/frequency&&(isClosed?radial<=.25:contacts.length>0));
  visits.push({id:v.id,entry,exit,contactSamples:contacts.length,closedVertical:isClosed,maximumRadial_mm:radial,passed});
  if(!passed){missing=v.id;break;}previous=exit.time_s;
 }
 const goal=simulation.goal_event,flights=simulation.transitions.filter(t=>t.kind==='free_flight'&&t.from_instance!==t.to_instance&&t.start_s<(goal?.t??simulation.elapsed_s));
 let capture=false,basin=null;
 if(goal?.kind==='mesh-basin-floor-contact'){
  const frame=trace.find(f=>Math.abs(f.t-goal.t)<1e-9),mk=plan.entities.find(e=>e.id==='finish'),q=renderedCatalog().proof.basin;
  if(frame){const p=applyR(transpose(mk.r),frame.p.map((x,i)=>x*1000-mk.center_mm[i])),gap=p[2]-q.floorLocalY-8,boundary=basinBoundaryClearance({x:p[0],y:p[2],z:-p[1]},q);
   basin={local_mm:p,floorGap_mm:gap,boundaryClearance_mm:boundary};capture=frame.contacts.includes('finish')&&Math.hypot(p[0],p[1])<=14.4&&Math.abs(gap)<=.96&&boundary>=7.04;}
 }
 const ordered=missing===null&&visits.length===plan.visits.length-1&&capture&&goal.t>previous,groundBefore=trace.some(f=>f.ground&&f.t<=(goal?.t??simulation.elapsed_s));
 let status,reason;
 if(ordered&&simulation.reached&&!flights.length&&!groundBefore){status='success';reason='all-declared-input-output-gates-and-native-MK';}
 else if(ordered){status='failure';reason=flights.length?'native-flight-not-exempted':'ground-before-goal';}
 else if(['rested','grounded','left_workspace'].includes(simulation.termination.cause)){status='failure';reason=simulation.termination.cause;}
 else{status='censored';reason=missing?'unverified-channel-'+missing:'no-ordered-MK-before-horizon';}
 let effective=0;if(capture)for(let i=1;i<trace.length&&trace[i].t<=goal.t;i++)if(Math.hypot(...trace[i].v)>.0012)effective+=trace[i].t-trace[i-1].t;
 return{version:'rendered-multilayer-declared-gates-v1',status,reason,visits,missing,captureObserved:capture,basin,orderedComplete:Boolean(ordered),nativeFlights:flights,
  captureTime_s:goal?.t??null,movingReleaseToCapture_s:capture?effective:null,trainingEligible:false,
  qualification:'Every declared input/output plane in solver order, radial<=4mm and raw aperture>=7.75mm, sampled contact on each curved/horizontal visit. Contactless allowed only on certified centred closed vertical bores with solver radial<=.25mm. Actual original MK floor contact; all native inter-block flight flags retained.1s unfinished is censored. Moving release-to-capture time is recorded separately, not silently substituted for old effective-time labels.'};
}
export async function batchRun(job){
 assert(job.evidence.staticQualified);const native=job.profile==='native-240',frequency=job.frequency,code=batchCode(job.profile),engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
 const original=nativeProbeMeshes(job.scheme),source=original.find(m=>m.id==='source'),translation=native?[0,0,0]:[-Math.fround(source.position_m[0]),-Math.fround(source.position_m[1]),0];
 const meshes=original.map(m=>({...m,positions:reorderTriangles(m.positions,job.order),position_m:native?m.position_m:m.position_m.map((x,i)=>Math.fround(x)+translation[i])}));
 const endpoint=e=>({...e,position_m:native?e.position_m:e.position_m.map((x,i)=>i<2?Math.fround(x)+translation[i]:x)}),c=renderedCatalog(),check=c.WTrack.check(job.scheme),trace=[],solverTrace=[],digest=createHash('sha256');let parameters;
 const simulation=await engine.simulate(job.scheme,meshes,{start:endpoint(c.WTrack.endpoint(job.scheme,job.scheme.start)),finish:endpoint(c.WTrack.endpoint(job.scheme,job.scheme.finish)),route:check.route,connected:check.connected},()=>{},sample=>{
  if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...f}=sample;f.p=f.p.map((x,i)=>x-translation[i]);trace.push(f);digest.update(JSON.stringify(f)+'\n');if(f.t===0)solverTrace.push({t:0,p:f.p,v:f.v,w:f.w});
 },({step,substep,body})=>{
  const t=((step-1)*(frequency/240)+substep+1)/frequency,p=body.translation(),v=body.linvel(),w=body.angvel();solverTrace.push({t,p:[p.x,p.y,p.z].map((x,i)=>x-translation[i]),v:[v.x,v.y,v.z],w:[w.x,w.y,w.z]});
 });
 assert.equal(parameters.dt,Math.fround(1/frequency));assert.equal(parameters.iterations,native?8:12);assert.equal(simulation.stop_policy.safety_budget_s,1);
 assert.deepEqual(job.scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});assert.deepEqual(parameters.gravity,[0,0,-9.81]);
 const observation=batchObservation(job.plan,trace,solverTrace,simulation,frequency),record={plan:job.plan,scheme:job.scheme,evidence:job.evidence,trace,solverTrace,simulation,parameters,observation,translation_m:translation,stepSHA256:digest.digest('hex'),trainingEligible:false};
 return{id:job.id,caseId:job.caseId,stage:job.stage,profile:job.profile,frequency,order:job.order,codeSHA256:sha(code),record,
  label:{status:observation.status,reason:observation.reason,successfulEffectiveMotionTime_s:observation.status==='success'?observation.captureTime_s:null,timeMetric:'release-to-native-MK-capture',trainingEligible:false},metrics:physicalMetrics(record),trainingEligible:false};
}
