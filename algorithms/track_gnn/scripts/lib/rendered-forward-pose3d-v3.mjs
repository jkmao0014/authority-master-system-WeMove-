// Bounded portfolios of real bearing poses, ranked only by current static ports and stock.
// Historical v1/v2 and their frozen physical records remain unchanged.
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {cubeRotations,quaternion,worldPort,pointWorld,certifyLayoutPath} from './rendered-two-layer-plans-v1.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {appendForward as greedy,forwardModes,alignedModes} from './rendered-forward-pose3d-v2.mjs';
import {sha,stable} from './platform-simulation.mjs';
export {forwardModes,alignedModes};
export const VERSION='rendered-forward-pose3d-bearing-portfolio-v3';
const near=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<.00002;
const poseKey=e=>e.model+stable(e.r),cell=p=>p.join(',');
let poses;
function supportPoses(){if(!poses){poses=[];for(const model of renderedCatalog().catalog.models)for(const r of cubeRotations()){
 if(model.name==='MK'&&stable(r)!=='[[1,0,0],[0,1,0],[0,0,1]]')continue;
 const e={model:model.name,r,quaternion_xyzw:quaternion(r)};if(bearing(e,'top').passed&&bearing(e,'bottom').passed)poses.push(e);
}poses.sort((a,b)=>poseKey(a).localeCompare(poseKey(b)));}return poses;}
export function appendForwardVariants(state,proposal,modes,{maximumVariants=6,maximumSupportPops=96}={}){
 const output=[],seen=new Set();
 const emit=(entities,proof,method,pops)=>{
  const key=sha(stable(entities.map(e=>[e.model,e.center_mm,e.r]).sort((a,b)=>stable(a).localeCompare(stable(b)))));if(seen.has(key)||output.length>=maximumVariants)return;seen.add(key);
  const alreadyVisited=state.visits.some(v=>v.id===proposal.entity.id),kind=alreadyVisited?'reuse-visited-entity':proposal.alreadyPlaced?'visit-preplaced-entity':'place-with-bearing-prerequisites';
  output.push({passed:true,state:{...state,entities,visits:[...state.visits,proposal.visit]},action:{kind,newEntities:entities.filter(e=>!state.entities.some(b=>b.id===e.id)),visit:proposal.visit},modeId:proposal.modeId,
   evidence:{source:'current-static-state-ports-and-one-proposed-mode-only',method,supportPops:pops,parts:entities.length,partialPathLowerBound_mm:proof.continuousLowerBound_mm}});
 };
 const base=greedy(state,proposal,{maximumSupportPops});
 if(base.passed){seen.add(sha(stable(base.state.entities.map(e=>[e.model,e.center_mm,e.r]).sort((a,b)=>stable(a).localeCompare(stable(b))))));
  if(state.visits.some(v=>v.id===proposal.entity.id))base.action.kind='reuse-visited-entity';base.evidence.method='historical-greedy-bearing';output.push(base);}
 if(proposal.alreadyPlaced)return output;
 const active=[...state.entities,proposal.entity],visits=[...state.visits,proposal.visit],first=visits[0],start=worldPort(active.find(e=>e.id===first.id),first.input),path=[start.position_mm.map((x,i)=>x+start.normal[i]*(start.normal[2]>.5?9:-12.8))];
 for(const v of visits)path.push(...v.witness.map(p=>pointWorld(active.find(e=>e.id===v.id),p)));
 if(!certifyLayoutPath(active,path,{step:.2}).passed)return output;
 const remaining={...state.inventory};for(const e of active)remaining[e.model]--;if(Object.values(remaining).some(v=>v<0))return output;
 const missing=new Map();for(const e of active){if(e.center_mm[2]>24&&!bearing(e,'bottom').passed)return output;
  for(let z=24;z<e.center_mm[2];z+=48){const p=[e.center_mm[0],e.center_mm[1],z],old=active.find(e=>near(e.center_mm,p));if(old){if(!bearing(old,'top').passed)return output;}else missing.set(cell(p),p);}}
 const centres=[...missing.values()].sort((a,b)=>b[2]-a[2]||a[0]-b[0]||a[1]-b[1]);if(!centres.length||active.length+centres.length>16)return output;
 const modeMap=new Map();for(const m of modes){const k=m.model+stable(m.r);if(!modeMap.has(k))modeMap.set(k,[]);modeMap.get(k).push(m);}
 const used=(e,m)=>visits.some(v=>v.id===e.id&&((v.input===m.input&&v.output===m.output)||(v.input===m.output&&v.output===m.input)));
 const channels=e=>(modeMap.get(poseKey(e))??[]).filter(m=>!used(e,m));
 let pops=0;
 function options(i,selected){const position=centres[i],all=[...active,...selected],above=all.find(e=>near(e.center_mm,position.map((x,k)=>x+(k===2?48:0))));
  const incoming=[],outgoing=[worldPort(proposal.entity,proposal.visit.output)],queue=[outgoing[0]],seenChannels=new Set();
  for(const e of all)for(const m of channels(e))incoming.push(worldPort(e,m.input));
  // Trace only statically reachable unused channels; unrelated side holes must not
  // outscore the channel that the current partial route can actually enter.
  while(queue.length){const from=queue.shift();for(const e of all)for(const m of channels(e)){
   const key=e.id+':'+m.id;if(seenChannels.has(key))continue;const ip=worldPort(e,m.input);
   if(near(from.position_mm,ip.position_mm)&&near(from.normal,ip.normal.map(x=>-x))){seenChannels.add(key);const op=worldPort(e,m.output);outgoing.push(op);queue.push(op);}
  }}
  const choices=[];
  for(const pose of supportPoses()){if(!remaining[pose.model])continue;
   const e={id:pose.model==='MK'?'finish':'bearing-'+sha(stable([position,pose.model,pose.r])).slice(0,14),...pose,center_mm:position};
   let score=pose.model==='1'?5:0,witness=null;
   if(pose.model==='MK'){
    if(position[2]!==24)continue;const ip=worldPort(e,'z+:1');
    if(!outgoing.some(p=>near(p.position_mm,ip.position_mm)&&near(p.normal,ip.normal.map(x=>-x))))continue;score=100;
   }else for(const m of channels(e)){
    const ip=worldPort(e,m.input),op=worldPort(e,m.output);let s=0;
    if(outgoing.some(p=>near(p.position_mm,ip.position_mm)&&near(p.normal,ip.normal.map(x=>-x))))s+=30;
    if(incoming.some(p=>near(p.position_mm,op.position_mm)&&near(p.normal,op.normal.map(x=>-x))))s+=10;
    if(above){const outs=above.id===proposal.entity.id?[worldPort(above,proposal.visit.output)]:channels(above).map(m=>worldPort(above,m.output));
     if(outs.some(p=>near(p.position_mm,ip.position_mm)&&near(p.normal,ip.normal.map(x=>-x))))s+=30;}
    if(op.normal[2]===-1&&Math.abs(op.position_mm[2]-48)<.00002)s+=4;
    if(m.kind==='quarter-arc'||m.kind==='centre-to-top-elbow')s+=2;
    if(s>score){score=s;witness=m.id;}
   }
   choices.push({entity:e,score,witness});
  }
  choices.sort((a,b)=>b.score-a.score||poseKey(a.entity).localeCompare(poseKey(b.entity)));
  // Preserve model diversity within each score tier before taking a second roll of one model.
  const result=[];for(const score of [...new Set(choices.map(x=>x.score))]){const bucket=new Map();for(const c of choices.filter(c=>c.score===score)){if(!bucket.has(c.entity.model))bucket.set(c.entity.model,[]);bucket.get(c.entity.model).push(c);}
   const xs=[...bucket.values()];for(let rank=0;xs.some(a=>a[rank]);rank++)for(const a of xs)if(a[rank])result.push(a[rank]);}
  return result;
 }
 const top=options(0,[]).slice(0,Math.max(8,maximumVariants*2));
 // Each top support pose gets one chance; lower-roll multiplicity cannot exhaust the portfolio.
 for(const firstChoice of top){if(output.length>=maximumVariants||pops>=maximumSupportPops)break;let found=false;
  function dfs(i,selected){if(found||pops++>=maximumSupportPops)return;
   if(i===centres.length){const all=[...active,...selected],proof=certifyLayoutPath(all,path,{step:.2});if(proof.passed){emit(all,proof,'current-port-ranked-bearing-portfolio',pops);found=true;}return;}
   const choices=i===0?[firstChoice]:options(i,selected);
   for(const c of choices){const e=c.entity;if(!remaining[e.model])continue;if(!certifyLayoutPath([e],path,{step:.2}).passed)continue;
    remaining[e.model]--;selected.push(e);dfs(i+1,selected);selected.pop();remaining[e.model]++;if(found)return;}
  }dfs(0,[]);
 }
 return output;
}
