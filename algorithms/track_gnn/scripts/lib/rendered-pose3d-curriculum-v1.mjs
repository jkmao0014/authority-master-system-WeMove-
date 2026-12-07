// Lossless 3D static inputs and observed-completion demonstrations, never optimal-action labels.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {worldPort} from './rendered-two-layer-plans-v1.mjs';
export const VERSION='rendered-kit16-pose3d-curriculum-v1';
export const MODELS=[...Array.from({length:12},(_,i)=>String(i+1)),'MK'];
export const PHYSICS={gravity_mps2:[0,0,-9.81],radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05,solverHz:3840,observationHz:240,iterations:8};
const round=x=>Math.round(x*1e8)/1e8;
export function staticRoute(row,inventory){
 const original=row.plan,first=original.visits[0],port=worldPort(original.entities.find(e=>e.id===first.id),first.input);
 const release=port.position_mm.map((x,i)=>x+port.normal[i]*(port.normal[2]>.5?9:-12.8));
 const point=p=>p.map((x,i)=>round(x-(i<2?release[i]:0))),ids=new Map();
 const entities=original.entities.map(e=>{const body={model:e.model,center_mm:point(e.center_mm),rotation:e.r};const id='e-'+sha(stable(body)).slice(0,16);ids.set(e.id,id);return{id,...body};}).sort((a,b)=>a.id.localeCompare(b.id));
 assert.equal(new Set(entities.map(e=>e.id)).size,entities.length);
 const endpoint=(e,p)=>{const q=worldPort(e,p);return{portId:p,position_mm:point(q.position_mm),normal:q.normal};};
 const visits=original.visits.map(v=>{const e=original.entities.find(e=>e.id===v.id);return{entityId:ids.get(v.id),input:endpoint(e,v.input),output:v.output?endpoint(e,v.output):null};});
 const task={inventory,physics:PHYSICS,maxLayers:4,releasePosition_mm:point(release),releaseNormal:port.normal};
 const input={version:VERSION,task,entities,visits};
 assert.equal(Object.values(inventory).reduce((a,b)=>a+b,0),16);assert.equal(inventory['1'],1);assert.equal(inventory.MK,1);
 const used=Object.fromEntries(MODELS.map(m=>[m,entities.filter(e=>e.model===m).length]));assert(MODELS.every(m=>used[m]<=inventory[m]));
 return input;
}
export function curriculum(input){
 const all=new Map(input.entities.map(e=>[e.id,e])),placed=new Map(),visits=[],steps=[];let seed;
 function prerequisites(id){const e=all.get(id),stack=input.entities.filter(b=>b.center_mm[0]===e.center_mm[0]&&b.center_mm[1]===e.center_mm[1]&&b.center_mm[2]<=e.center_mm[2]).sort((a,b)=>a.center_mm[2]-b.center_mm[2]);
  assert.equal(stack.length,(e.center_mm[2]+24)/48);return stack.filter(e=>!placed.has(e.id));}
 const state=()=>({version:VERSION,task:input.task,entities:[...placed.values()].sort((a,b)=>a.id.localeCompare(b.id)),visits:structuredClone(visits)});
 for(const [i,v] of input.visits.entries()){
  const before=state(),newEntities=prerequisites(v.entityId),alreadyPlaced=placed.has(v.entityId),alreadyVisited=visits.some(p=>p.entityId===v.entityId);
  const action={kind:alreadyVisited?'reuse-visited-entity':alreadyPlaced?'visit-preplaced-entity':'place-with-bearing-prerequisites',newEntities,visit:v};
  for(const e of newEntities)placed.set(e.id,e);visits.push(v);
  const used=Object.fromEntries(MODELS.map(m=>[m,[...placed.values()].filter(e=>e.model===m).length]));assert(MODELS.every(m=>used[m]<=input.task.inventory[m]));
  // The first release piece and its real load-bearing stack form a given seed.
  // No empty-scene planning ability is asserted from these teacher demonstrations.
  if(i)steps.push({index:i,state:before,action,inputKey:sha(stable({state:before,action})),stateKey:sha(stable(before))});else seed=state();
 }
 assert.equal(placed.size,input.entities.length,'all counted bodies must be placed or needed as bearing prerequisites');
 return{seed,steps,final:state()};
}
export function groupedRoles(layouts){
 const parent=new Map(layouts.map(r=>[r.id,r.id])),find=id=>{let p=id;while(parent.get(p)!==p)p=parent.get(p);while(parent.get(id)!==p){const n=parent.get(id);parent.set(id,p);id=n;}return p;};
 const join=(a,b)=>{a=find(a);b=find(b);if(a!==b)parent.set(a<b?b:a,a<b?a:b);},templates=new Map(),states=new Map();
 for(const r of layouts){if(templates.has(r.templateKey))join(r.id,templates.get(r.templateKey));else templates.set(r.templateKey,r.id);
  for(const s of r.decisions)if(states.has(s.stateKey))join(r.id,states.get(s.stateKey));else states.set(s.stateKey,r.id);}
 const groups=new Map();for(const r of layouts){const k=find(r.id);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r.id);}
 const sorted=[...groups.values()].map(ids=>({componentId:sha(stable(ids.toSorted())),ids:ids.toSorted()})).sort((a,b)=>a.componentId.localeCompare(b.componentId));
 const holdout=sorted.length>=3?Math.max(1,Math.floor(sorted.length*.25)):0;
 return sorted.map((g,i)=>({...g,role:i<holdout?'internal-development':'fit'}));
}
