import {worldPort,I} from './rendered-two-layer-plans-v1.mjs';
import {qualifyReverseStatic} from './rendered-reverse-descent-v3.mjs';
import {alignedModes,appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {sha,stable} from './platform-simulation.mjs';
const near=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<.00002;
export function finishCandidate(state,kit){
 const last=state.visits.at(-1);if(!last?.output)return null;
 const out=worldPort(state.entities.find(e=>e.id===last.id),last.output);
 if(out.normal[2]!==-1||Math.abs(out.position_mm[2]-48)>.00002||out.position_mm.slice(0,2).some(x=>Math.abs((x-24)/48-Math.round((x-24)/48))>1e-6))return null;
 const centre=[...out.position_mm.slice(0,2),24],old=state.entities.find(e=>near(e.center_mm,centre));
 if(old&&(old.model!=='MK'||old.id!=='finish'||stable(old.r)!==stable(I)))return null;
 if(!old&&state.entities.some(e=>e.model==='MK'))return null;
 const mk=old??{id:'finish',model:'MK',center_mm:centre,r:I,quaternion_xyzw:[0,0,0,1]},entities=old?state.entities:[...state.entities,mk],visits=[...state.visits,{id:'finish',input:'z+:1',output:null}];
 const raw={id:'earlymid-'+sha(stable({entities,visits})).slice(0,18),entities,visits,maxLayer:Math.max(...entities.map(e=>e.center_mm[2]))/48+.5,curves:visits.filter(v=>v.output&&v.kind!=='straight').length};
 const r=qualifyReverseStatic(raw,[kit]);return r.passed?r.candidate:null;
}
export function boundedContinuation(start,kit,modes,budget){
 const queue=[start],seen=new Set();let pops=0,proposals=0,legal=0,pruned=0;
 while(queue.length&&pops<budget.completionPops){const state=queue.shift(),key=sha(stable(state));if(seen.has(key))continue;seen.add(key);pops++;
  const complete=finishCandidate(state,kit);if(complete)return{candidate:complete,pops,proposals,legal,pruned,status:'complete-static-witness'};
  if(state.visits.length>=budget.maximumVisits-1)continue;
  const xs=alignedModes(state,modes).filter(x=>x.entity.center_mm[0]>=24&&x.entity.center_mm[0]<=840&&x.entity.center_mm[1]>=-840&&x.entity.center_mm[1]<=-24);
  xs.sort((a,b)=>Number(b.alreadyPlaced)-Number(a.alreadyPlaced)||worldPort(a.entity,a.visit.output).position_mm[2]-worldPort(b.entity,b.visit.output).position_mm[2]||a.modeId.localeCompare(b.modeId));
  proposals+=xs.length;const children=[],models=new Set();
  for(const x of xs){if(!x.alreadyPlaced&&models.has(x.entity.model))continue;models.add(x.entity.model);
   const variants=appendForwardVariants(state,x,modes,{maximumVariants:x.alreadyPlaced?1:2,maximumSupportPops:budget.supportPops});
   for(const v of variants){children.push(v.state);legal++;}if(children.length>=budget.childrenPerExpansion)break;
  }
  const kept=children.slice(0,budget.childrenPerExpansion);pruned+=Math.max(0,xs.length-kept.length);queue.push(...kept);
 }
 return{candidate:null,pops,proposals,legal,pruned,status:'search-budget-no-witness'};
}
