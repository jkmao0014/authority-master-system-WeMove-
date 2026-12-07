import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {applyR,modelQuery} from './rendered-two-layer-plans-v1.mjs';
import {certifyPath} from './rendered-mesh-query-v1.mjs';
import {stable} from './platform-simulation.mjs';

export const VERSION='channel-kind-diverse-guidance-priority-v1';
const cache=new Map();
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0);

// This is a search priority. A straight escape is evidence of an unforced
// horizontal turn, not a proof that the requested turn can never succeed.
export function guidancePriority(mode){
 if(cache.has(mode.id))return cache.get(mode.id);
 const points=mode.localPoints.map(p=>applyR(mode.r,p));
 const heightRange=Math.max(...points.map(p=>p[2]))-Math.min(...points.map(p=>p[2]));
 const travel=mode.inormal.map(x=>-x);
 let escapePort=null;
 if(heightRange<=.02&&Math.abs(dot(travel,mode.onormal))<.5){
  const model=renderedCatalog().modelMap.get('rendered/'+mode.model);
  for(const port of model.ports){
   if(port.id===mode.input||port.id===mode.output)continue;
   const normal=applyR(mode.r,port.normal);
   if(dot(normal,travel)<1-1e-8)continue;
   const position=applyR(mode.r,port.position_m.map(x=>x*1000));
   const delta=position.map((x,i)=>x-mode.ip[i]);
   const along=dot(delta,travel);
   if(along<=0||Math.hypot(...delta.map((x,i)=>x-along*travel[i]))>.02)continue;
   const input=model.ports.find(p=>p.id===mode.input).position_m.map(x=>x*1000);
   if(certifyPath(modelQuery(mode.model).query,[input,port.position_m.map(x=>x*1000)],{radius:8,step:.4}).passed){
    escapePort=port.id;
    break;
   }
  }
 }
 const priority=escapePort?2:mode.kind==='mesh-grid-witness'?1:0;
 const result={priority,escapePort,kind:mode.kind,
  reason:escapePort?'clear-straight-escape-through-horizontal-junction':priority?'free-space-grid-path-needs-dynamic-confirmation':'original-guided-or-straight-channel'};
 cache.set(mode.id,result);
 return result;
}

export function guidedModePortfolio(proposals,limit,modes){
 const modeMap=new Map(modes.map(mode=>[mode.id,mode]));
 const buckets=new Map();
 for(const proposal of [...proposals].sort((a,b)=>Number(b.alreadyPlaced)-Number(a.alreadyPlaced)||a.modeId.localeCompare(b.modeId))){
  const key=(proposal.alreadyPlaced?'0:':'1:')+proposal.entity.model;
  if(!buckets.has(key))buckets.set(key,[]);
  buckets.get(key).push(proposal);
 }
 const groups=[...buckets.values()].map(rows=>{
  const ordered=[...rows].sort((a,b)=>guidancePriority(modeMap.get(a.modeId)).priority-guidancePriority(modeMap.get(b.modeId)).priority||a.modeId.localeCompare(b.modeId));
  const kinds=new Map();
  for(const proposal of ordered){
   const mode=modeMap.get(proposal.modeId);
   const key=stable([guidancePriority(mode).priority,mode.kind]);
   if(!kinds.has(key))kinds.set(key,[]);
   kinds.get(key).push(proposal);
  }
  const families=[...kinds.values()],result=[];
  for(let roll=0;families.some(family=>family[roll]);roll++){
   for(const family of families)if(family[roll])result.push(family[roll]);
  }
  return result;
 });
 const result=[];
 for(let rank=0;result.length<limit&&groups.some(group=>group[rank]);rank++){
  for(const group of groups)if(group[rank]&&result.length<limit)result.push(group[rank]);
 }
 return result;
}
