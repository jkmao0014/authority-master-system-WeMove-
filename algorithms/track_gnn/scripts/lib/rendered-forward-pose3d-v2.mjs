// Offline forward actions on original cube poses. No GNN, physics feedback or future-layout lookup.
import assert from 'node:assert/strict';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {cubeRotations,applyR,quaternion,worldPort,pointWorld,certifyLayoutPath} from './rendered-two-layer-plans-v1.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {sha,stable} from './platform-simulation.mjs';
export const VERSION='rendered-forward-pose3d-v2';
const near=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<.00002;
const cell=p=>p.map(x=>Math.round(x*1e4)/1e4).join(',');
const sameBody=(a,b)=>a.model===b.model&&near(a.center_mm,b.center_mm)&&stable(a.r)===stable(b.r);
export function forwardModes(extraProof){
 const catalog=renderedCatalog(),channels=[];
 for(const p of catalog.proof.models)for(const c of p.channels)if(!c.terminal)channels.push({model:catalog.modelMap.get(p.modelId).name,input:c.inputPortId,output:c.outputPortId,points:c.path.points,kind:c.path.kind,provenance:'registered'});
 channels.push({model:'11',input:'x+:1',output:'z+:1',points:extraProof.points,kind:'centre-to-top-elbow',provenance:'original11-certified-grid-corridor'});
 const modes=new Map();
 for(const c of channels)for(const reversed of [false,true])for(const r of cubeRotations()){
  const input=reversed?c.output:c.input,output=reversed?c.input:c.output,localPoints=reversed?[...c.points].reverse():c.points,points=localPoints.map(p=>applyR(r,p));
  if(points.some((p,i)=>i&&p[2]>points[i-1][2]+.000011))continue;
  const e={id:'mode',model:c.model,center_mm:[0,0,0],r},ip=worldPort(e,input),op=worldPort(e,output);
  if(ip.normal[2]<0||op.normal[2]>0)continue;
  const key=sha(stable([c.model,r,input,output]));
  if(!modes.has(key))modes.set(key,{id:key,model:c.model,r,quaternion_xyzw:quaternion(r),input,output,ip:ip.position_mm,op:op.position_mm,inormal:ip.normal,onormal:op.normal,localPoints,kind:c.kind,provenance:c.provenance});
 }
 return [...modes.values()].sort((a,b)=>a.id.localeCompare(b.id));
}
export function alignedModes(state,modes){
 const last=state.visits.at(-1);if(!last?.output)return[];
 const target=worldPort(state.entities.find(e=>e.id===last.id),last.output),out=[];
 for(const m of modes){if(!near(m.inormal,target.normal.map(x=>-x)))continue;
  const proposed=target.position_mm.map((x,i)=>x-m.ip[i]),centre=proposed.map(x=>24+48*Math.round((x-24)/48));
  if(!near(centre,proposed)||centre[2]<24||centre[2]>168)continue;
  const old=state.entities.find(e=>cell(e.center_mm)===cell(centre)),body={model:m.model,center_mm:centre,r:m.r,quaternion_xyzw:m.quaternion_xyzw};
  if(old&&!sameBody(old,body))continue;
  if(old&&state.visits.some(v=>v.id===old.id&&((v.input===m.input&&v.output===m.output)||(v.input===m.output&&v.output===m.input))))continue;
  if(!old&&state.entities.filter(e=>e.model===m.model).length>=state.inventory[m.model])continue;
  const e=old??{id:'action-'+sha(stable(body)).slice(0,14),...body};
  if(e.center_mm[2]>24&&!bearing(e,'bottom').passed)continue;
  const visit={id:e.id,input:m.input,output:m.output,kind:m.kind,provenance:m.provenance,witness:m.localPoints,
   closedVertical:m.kind==='straight'&&['2','3','4','5','6'].includes(m.model)&&near(m.ip,[0,0,24])&&near(m.op,[0,0,-24])&&m.inormal[2]===1&&m.onormal[2]===-1};
  out.push({modeId:m.id,entity:e,visit,alreadyPlaced:Boolean(old)});
 }
 return out;
}
let supportPoses;
function poses(){if(!supportPoses){supportPoses=[];for(const m of renderedCatalog().catalog.models)for(const r of cubeRotations()){
 if(m.name==='MK'&&stable(r)!=='[[1,0,0],[0,1,0],[0,0,1]]')continue;
 const e={model:m.name,r,quaternion_xyzw:quaternion(r)};if(bearing(e,'top').passed&&bearing(e,'bottom').passed)supportPoses.push(e);}
 const rank=m=>m==='1'?-2:m==='MK'?-1:Number(m);
 supportPoses.sort((a,b)=>rank(a.model)-rank(b.model)||stable(a.r).localeCompare(stable(b.r)));}return supportPoses;}
export function appendForward(state,proposal,{maximumSupportPops=128}={}){
 const entities=proposal.alreadyPlaced?[...state.entities]:[...state.entities,proposal.entity],visits=[...state.visits,proposal.visit];
 const first=visits[0],port=worldPort(entities.find(e=>e.id===first.id),first.input),path=[port.position_mm.map((x,i)=>x+port.normal[i]*(port.normal[2]>.5?9:-12.8))];
 for(const v of visits)path.push(...v.witness.map(p=>pointWorld(entities.find(e=>e.id===v.id),p)));
 if(!certifyLayoutPath(entities,path,{step:.2}).passed)return{passed:false,reason:'partial-path-clearance'};
 const missing=new Map();for(const e of entities){if(e.center_mm[2]>24&&!bearing(e,'bottom').passed)return{passed:false,reason:'bottom-bearing'};
  for(let z=24;z<e.center_mm[2];z+=48){const p=[e.center_mm[0],e.center_mm[1],z],below=entities.find(b=>cell(b.center_mm)===cell(p));if(below){if(!bearing(below,'top').passed)return{passed:false,reason:'placed-bearing-top'};}else missing.set(cell(p),p);}}
 if(entities.length+missing.size>16)return{passed:false,reason:'support-total'};
 const remaining={...state.inventory};for(const e of entities)remaining[e.model]--;
 if(Object.values(remaining).some(n=>n<0))return{passed:false,reason:'stock'};
 const finishPort=worldPort(proposal.entity,proposal.visit.output);
 const centres=[...missing.values()].sort((a,b)=>a[2]-b[2]||a[0]-b[0]||a[1]-b[1]),added=[];let found=null,pops=0;
 function dfs(i){if(found||pops++>=maximumSupportPops)return;
  if(i===centres.length){const all=[...entities,...added],proof=certifyLayoutPath(all,path,{step:.2});if(proof.passed)found={entities:all,proof};return;}
  for(const pose of poses()){if(!remaining[pose.model]||pose.model==='MK'&&!(finishPort.normal[2]===-1&&near(finishPort.position_mm,[centres[i][0],centres[i][1],48])))continue;const e={id:pose.model==='MK'?'finish':'bearing-'+sha(stable([centres[i],pose.model,pose.r])).slice(0,14),...pose,center_mm:centres[i]};
   if(!certifyLayoutPath([e],path,{step:.2}).passed)continue;
   remaining[e.model]--;added.push(e);dfs(i+1);added.pop();remaining[e.model]++;if(found)return;}}
 dfs(0);if(!found)return{passed:false,reason:pops>=maximumSupportPops?'support-budget':'support-clearance-stock',supportPops:pops};
 const newEntities=found.entities.filter(e=>!state.entities.some(b=>b.id===e.id));
 return{passed:true,state:{...state,entities:found.entities,visits},action:{kind:proposal.alreadyPlaced?'visit-preplaced-entity':'place-with-bearing-prerequisites',newEntities,visit:proposal.visit},modeId:proposal.modeId,
  evidence:{source:'only-current-state-and-one-proposed-mode',supportPops:pops,partialPathLowerBound_mm:found.proof.continuousLowerBound_mm,parts:found.entities.length}};
}
// A predetermined suffix is a development completion witness, not part of action generation.
export function attachFixedSuffix(child,teacher,index){
 const entities=[...child.entities],suffix=teacher.visits.slice(index+1),remap=new Map();
 for(const v of suffix){const e=teacher.entities.find(e=>e.id===v.id),old=entities.find(b=>cell(b.center_mm)===cell(e.center_mm));
  if(old&&!sameBody(old,e))return{passed:false,reason:'fixed-suffix-occupied'};
  if(old)remap.set(e.id,old.id);else{entities.push(e);remap.set(e.id,e.id);}}
 const visits=[...child.visits,...suffix.map(v=>({...v,id:remap.get(v.id)}))];
 if(visits.at(-1).id!=='finish')return{passed:false,reason:'fixed-MK-id'};
 const used={};for(const e of entities)used[e.model]=(used[e.model]??0)+1;if(Object.entries(used).some(([m,n])=>n>child.inventory[m]))return{passed:false,reason:'fixed-suffix-stock'};
 for(let i=1;i<visits.length;i++){const a=visits[i-1],b=visits[i],pa=worldPort(entities.find(e=>e.id===a.id),a.output),pb=worldPort(entities.find(e=>e.id===b.id),b.input);if(!near(pa.position_mm,pb.position_mm)||!near(pa.normal,pb.normal.map(x=>-x)))return{passed:false,reason:'fixed-suffix-port-mismatch'};}
 return{passed:true,raw:{entities,visits,maxLayer:Math.max(...entities.map(e=>e.center_mm[2]))/48+.5,curves:visits.filter(v=>v.output&&v.kind!=='straight').length}};
}
