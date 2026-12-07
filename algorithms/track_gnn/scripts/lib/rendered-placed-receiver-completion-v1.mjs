import {webForwardModes,finishWebCandidate,LIMITS} from './rendered-pose3d-web-search-v2.mjs';
import {alignedModes} from './rendered-forward-pose3d-v3.mjs';
import {splitForwardModes,VERSION as SPLIT_VERSION} from './rendered-straight-channel-splits-v1.mjs';
import {inspectGravityMode} from './rendered-gravity-channel-policy-v1.mjs';
import {stable} from './platform-simulation.mjs';

export const VERSION='placed-receiver-explicit-route-completion-v1';
let availableModes;
export function completionModes(){
 if(!availableModes){
  const unique=new Map([...splitForwardModes(),...webForwardModes()].map(m=>[m.id,m]));
  availableModes=[...unique.values()].filter(m=>inspectGravityMode(m).allowed);
 }
 return availableModes;
}

export function completeWithPlacedReceivers(start,kit,area,policy,{maximumPops=LIMITS.placedCompletionPops}={}){
 const modes=completionModes(),last=start.visits.at(-1),entity=start.entities.find(e=>e.id===last.id);
 const queue=[start];
 // Reconsider the final input-to-output choice inside the already placed body.
 // Its input, all preceding visits, stock and every physical pose stay fixed.
 if(last.kind==='mesh-grid-witness'){
  for(const mode of modes.filter(m=>m.model===entity.model&&stable(m.r)===stable(entity.r)&&m.input===last.input&&m.output!==last.output)){
   const used=start.visits.slice(0,-1).some(v=>v.id===entity.id&&((v.input===mode.input&&v.output===mode.output)||(v.input===mode.output&&v.output===mode.input)));
   if(used)continue;
   queue.push({...start,visits:[...start.visits.slice(0,-1),{...last,output:mode.output,kind:mode.kind,provenance:mode.provenance,witness:mode.localPoints,closedVertical:false}]});
  }
 }
 const seen=new Set();
 let pops=0,best=null,bestActive=-1;
 while(queue.length&&pops<maximumPops){
  const state=queue.shift(),key=stable(state.visits.map(v=>[v.id,v.input,v.output]));
  if(seen.has(key))continue;
  seen.add(key);
  pops++;
  const candidate=finishWebCandidate(state,kit,area,policy);
  if(candidate){
   const active=new Set(candidate.plan.visits.map(v=>v.id)).size;
   if(active>bestActive){best=candidate;bestActive=active;}
  }
  if(state.visits.length>=LIMITS.maximumVisits-1)continue;
  const next=alignedModes(state,modes).filter(p=>p.alreadyPlaced).sort((a,b)=>a.modeId.localeCompare(b.modeId));
  for(const proposal of next){
   if(!policy.joint(state.entities,state.visits.at(-1),proposal.visit).passed)continue;
   queue.push({...state,visits:[...state.visits,proposal.visit]});
  }
 }
 if(best)best={...best,evidence:{...best.evidence,placedReceiverCompletion:{version:VERSION,pops,
  channelSplits:SPLIT_VERSION,declaredBodies:bestActive,physicalValidationRequired:true}}};
 return{candidate:best,pops};
}
