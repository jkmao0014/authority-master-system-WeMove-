// Conservative static generator prior, not a physics guarantee or a learned label.
// Original collision meshes and completion tolerances are unchanged.
import assert from 'node:assert/strict';
import {applyR,transpose,pointWorld,worldPort,modelQuery} from './rendered-two-layer-plans-v1.mjs';
import {stable,sha} from './platform-simulation.mjs';
export const POLICY_VERSION='horizontal-open-groove-gravity-and-aperture-v1';
export const POLICY=Object.freeze({horizontalHeightTolerance_mm:.02,faceTolerance_mm:.02,openingUpMinimum:1-1e-8,
 radius_mm:8,apertureCentreMargin_mm:.25,apertureAxialProbe_mm:.25,connectionTolerance_mm:.00002});
const norm=p=>Math.hypot(...p),sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((n,x,i)=>n+x*b[i],0);
export function pointOnArc(points,fraction){
 assert(points.length>=2);const lengths=points.slice(1).map((p,i)=>norm(sub(p,points[i]))),total=lengths.reduce((a,b)=>a+b,0);let left=total*fraction;
 for(let i=0;i<lengths.length;i++){if(left<=lengths[i]&&lengths[i]>0)return points[i].map((x,j)=>x+(points[i+1][j]-x)*left/lengths[i]);left-=lengths[i];}return points.at(-1);
}
const channelCache=new Map();
export function inspectGravityChannel(entity,visit){
 if(!visit.output)return{allowed:true,classification:'terminal',policy:POLICY_VERSION};
 assert(visit.witness?.length>=2,'Channel witness required');
 const key=sha(stable([entity.model,entity.r,visit.input,visit.output,visit.witness]));if(channelCache.has(key))return channelCache.get(key);
 const points=visit.witness.map(p=>applyR(entity.r,p)),range=Math.max(...points.map(p=>p[2]))-Math.min(...points.map(p=>p[2]));
 if(range>POLICY.horizontalHeightTolerance_mm){const result={allowed:true,classification:'nonhorizontal-original-channel',worldHeightRange_mm:range,policy:POLICY_VERSION};channelCache.set(key,result);return result;}
 const query=modelQuery(entity.model).query,openings=[];
 for(const fraction of [.25,.5,.75]){const p=pointOnArc(visit.witness,fraction);
  for(let axis=0;axis<3;axis++)for(const sign of [-1,1]){
   if(Math.abs(p[axis]-sign*24)>POLICY.faceTolerance_mm)continue;
   const outward=[0,0,0];outward[axis]=sign;
   // Use the true interior point and original mesh. The selected corridor must be
   // clear of the solid and exposed on the cube face, not just at a port endpoint.
   if(query.distance(p)<POLICY.radius_mm||query.inside(p))continue;
   const origin=p.map((x,i)=>x+outward[i]*.01),hits=query.hits(origin,outward).filter(x=>x>1e-5);
   if(hits.length&&hits[0]<48)continue;
   openings.push({fraction,point_mm:p,localNormal:outward,worldNormal:applyR(entity.r,outward)});
  }
 }
 const unsafe=openings.filter(o=>o.worldNormal[2]<POLICY.openingUpMinimum),allowed=unsafe.length===0,
  result={allowed,classification:openings.length?'horizontal-open-groove':'horizontal-interior-bore',
   reason:allowed?'accepted-static-prior':'horizontal-groove-opening-does-not-face-up',openings,worldHeightRange_mm:range,policy:POLICY_VERSION};
 channelCache.set(key,result);return result;
}
export function inspectGravityMode(m){return inspectGravityChannel({model:m.model,r:m.r},{input:m.input,output:m.output,witness:m.localPoints});}
function freePoint(entities,p){let clearance=p[2];let nearest='ground';
 for(const e of entities){const local=applyR(transpose(e.r),sub(p,e.center_mm)),q=modelQuery(e.model).query,d=q.distance(local);
  if(d<clearance){clearance=d;nearest=e.id;}if(d<POLICY.radius_mm+1e-5||q.inside(local))return{passed:false,clearance_mm:d,nearest:e.id};}
 return{passed:clearance>POLICY.radius_mm+1e-5,clearance_mm:clearance,nearest};
}
export function createGravityPolicy(){
 const windows=new Map(),stats={modeChecks:0,modeRejected:0,jointChecks:0,jointRejected:0,jointCacheHits:0,completeChecks:0,completeRejected:0};
 function mode(m){stats.modeChecks++;const result=inspectGravityMode(m);if(!result.allowed)stats.modeRejected++;return result;}
 function joint(entities,previous,next){
  stats.jointChecks++;const from=entities.find(e=>e.id===previous.id),to=entities.find(e=>e.id===next.id);assert(from&&to);
  const a=worldPort(from,previous.output),b=worldPort(to,next.input),gap=norm(sub(a.position_mm,b.position_mm));
  if(gap>POLICY.connectionTolerance_mm||norm(a.normal.map((x,i)=>x+b.normal[i]))>POLICY.connectionTolerance_mm){stats.jointRejected++;return{passed:false,reason:'unmatched-original-ports',gap_mm:gap};}
  const key=sha(stable([entities.map(e=>[e.id,e.model,e.center_mm,e.r]),previous.id,previous.output,next.id,next.input]));
  if(windows.has(key)){stats.jointCacheHits++;const r=windows.get(key);if(!r.passed)stats.jointRejected++;return r;}
  const travel=a.normal,axes=[[1,0,0],[0,1,0],[0,0,1]].filter(x=>Math.abs(dot(x,travel))<.5),[u,v]=axes;assert(u&&v);
  let minimum=Infinity,failed=null,samples=0;
  // A small centre-position disk on three planes checks a real common aperture,
  // not merely coincident port labels. This is a NEW generator margin, not a
  // relaxation or replacement of the unchanged dynamic4mm completion gate.
  const offsets=[[0,0],...Array.from({length:8},(_,i)=>[Math.cos(i*Math.PI/4)*POLICY.apertureCentreMargin_mm,Math.sin(i*Math.PI/4)*POLICY.apertureCentreMargin_mm])];
  outer:for(const axial of [-POLICY.apertureAxialProbe_mm,0,POLICY.apertureAxialProbe_mm])for(const[x,y]of offsets){
   const p=a.position_mm.map((z,i)=>z+travel[i]*axial+u[i]*x+v[i]*y),check=freePoint(entities,p);samples++;minimum=Math.min(minimum,check.clearance_mm);
   if(!check.passed){failed={point_mm:p,axial_mm:axial,offset_mm:[x,y],...check};break outer;}
  }
  const delta=sub(from.center_mm,to.center_mm).map(Math.abs),touchAxes=delta.filter(x=>Math.abs(x-48)<.00002).length,
   result={passed:!failed,reason:failed?'no-shared-sphere-centre-window':'sampled-shared-aperture',gap_mm:gap,samples,minimumClearance_mm:minimum,
    bodyRelation:touchAxes===1?'face-adjacent':touchAxes===2?'edge-adjacent':touchAxes===3?'corner-adjacent':'other',failed,
    generatorMargin_mm:POLICY.apertureCentreMargin_mm,notContinuousOrDynamicGuarantee:true};
  if(windows.size>=5000)windows.clear();windows.set(key,result);if(!result.passed)stats.jointRejected++;return result;
 }
 function plan(plan){stats.completeChecks++;const channels=[],joints=[];
  for(const visit of plan.visits.slice(0,-1)){const e=plan.entities.find(e=>e.id===visit.id),r=inspectGravityChannel(e,visit);channels.push({id:e.id,model:e.model,...r});if(!r.allowed){stats.completeRejected++;return{passed:false,reason:r.reason,channels,joints};}}
  for(let i=1;i<plan.visits.length;i++){const r=joint(plan.entities,plan.visits[i-1],plan.visits[i]);joints.push(r);if(!r.passed){stats.completeRejected++;return{passed:false,reason:r.reason,channels,joints};}}
  return{passed:true,channels,joints,policy:POLICY_VERSION};
 }
 return{version:POLICY_VERSION,settings:POLICY,stats,mode,joint,plan};
}
