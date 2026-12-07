// Versioned observation change only. The shared engine and v1 records stay frozen.
import assert from 'node:assert/strict';
import {worldPort,applyR,transpose} from './rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {gate} from './rendered-multilayer-batch-physics-v1.mjs';
import {basinBoundaryClearance} from '../../assets/vendor/motion-design/MkBasinCapture.js';
export const OBSERVER_VERSION='rendered-multilayer-declared-gates-contacted-bore-v2';
export const CLOSED_POLICY=Object.freeze({contactlessCentreline_mm:.25,contactedTube_mm:4,strictInIntervalContactRequired:true});
export function closedPassageEvidence({model,closedVertical,entry,exit,radial,strictContactSamples,input,output,entity,steps}){
 if(!closedVertical)return{applicable:false,passed:false,branch:null};
 assert(['2','3','4','5','6'].includes(model),'closed exemption restricted to original registered bore models');
 assert(input.normal[2]===1&&output.normal[2]===-1);
 assert(Math.hypot(input.position_mm[0]-entity.center_mm[0],input.position_mm[1]-entity.center_mm[1])<.00002);
 assert(Math.hypot(output.position_mm[0]-entity.center_mm[0],output.position_mm[1]-entity.center_mm[1])<.00002);
 if(!entry||!exit)return{applicable:true,passed:false,branch:null};
 if(radial<=CLOSED_POLICY.contactlessCentreline_mm)return{applicable:true,passed:true,branch:'centred-contactless-exemption',centrelineLimit_mm:.25};
 const insideSlab=steps.filter(f=>f.t>=entry.time_s&&f.t<=exit.time_s).every(f=>f.p[2]*1000<=input.position_mm[2]+.00002&&f.p[2]*1000>=output.position_mm[2]-.00002);
 const passed=strictContactSamples>0&&radial<=CLOSED_POLICY.contactedTube_mm&&insideSlab;
 return{applicable:true,passed,branch:passed?'contacted-registered-vertical-passage':null,strictContactSamples,insideSlab,contactedTubeLimit_mm:4};
}
export function contactBoreObservation(plan,trace,steps,simulation,frequency){
 const visits=[];let previous=0,missing=null;
 for(const [i,v] of plan.visits.slice(0,-1).entries()){
  const e=plan.entities.find(e=>e.id===v.id),input=worldPort(e,v.input),output=worldPort(e,v.output),isClosed=v.closedVertical===true;
  const entry=i===0&&input.normal[2]<.5?{time_s:0,point_m:trace[0].p,initialInside:true}:gate(plan,steps,v.id,v.input,true,previous-1/frequency);
  const exit=entry?gate(plan,steps,v.id,v.output,false,entry.time_s):null;
  const contacts=entry&&exit?trace.filter(f=>f.t>=entry.time_s-1/240&&f.t<=exit.time_s+1/240&&f.contacts.includes(v.id)):[];
  let radial=0;if(isClosed&&entry&&exit){assert(input.normal[2]===1&&output.normal[2]===-1);for(const f of steps)if(f.t>=entry.time_s&&f.t<=exit.time_s)radial=Math.max(radial,Math.hypot(f.p[0]*1000-e.center_mm[0],f.p[1]*1000-e.center_mm[1]));}
  const strictContacts=entry&&exit?trace.filter(f=>f.t>=entry.time_s&&f.t<=exit.time_s&&f.contacts.includes(v.id)):[];
  const closed=closedPassageEvidence({model:e.model,closedVertical:isClosed,entry,exit,radial,strictContactSamples:strictContacts.length,input,output,entity:e,steps});
  const passed=Boolean(entry&&exit&&exit.time_s>entry.time_s&&entry.time_s>=previous-1/frequency&&(isClosed?closed.passed:contacts.length>0));
  visits.push({id:v.id,entry,exit,contactSamples:contacts.length,closedVertical:isClosed,maximumRadial_mm:radial,strictContactSamples:strictContacts.length,closedPassage:closed,passed});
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
 return{version:OBSERVER_VERSION,status,reason,visits,missing,captureObserved:capture,basin,orderedComplete:Boolean(ordered),nativeFlights:flights,
  captureTime_s:goal?.t??null,movingReleaseToCapture_s:capture?effective:null,trainingEligible:false,
  qualification:'Version2 observer only. Original ordered plane gates(radial<=4mm,raw aperture>=7.75mm), MK floor capture, no ground before goal and every native cross-block flight flag retained. A closed vertical channel with actual in-interval wall contact can use the contacted-passage branch with all solver centres inside4mm and its vertical slab; contactless exemption still requires centred radial<=0.25mm. Numerical quality and six-setting stability are checked separately. No physics or mesh changes; no optimal-action claim.'};
}
