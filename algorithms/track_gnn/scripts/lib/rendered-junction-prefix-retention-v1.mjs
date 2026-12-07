import {guidancePriority} from './rendered-guidance-portfolio-v1.mjs';
import {completionModes} from './rendered-placed-receiver-completion-v1.mjs';
import {finishWebCandidate,nativeKit,candidateStock} from './rendered-pose3d-web-search-v5.mjs';
import {nativeKey,pathLength} from './rendered-pose3d-search-v2.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const VERSION='long-route-and-pre-junction-prefix-retention-v1';
let modeMap;

export function closeBeforeUnguidedJunction(candidate,input,layer,policy){
 if(!modeMap)modeMap=new Map(completionModes().map(mode=>[mode.id,mode]));
 const plan=candidate.candidate.plan;
 const byId=new Map(plan.entities.map(entity=>[entity.id,entity]));
 const cutIndex=plan.visits.slice(0,-1).findIndex(visit=>{
  const entity=byId.get(visit.id);
  const mode=modeMap.get(sha(stable([entity.model,entity.r,visit.input,visit.output])));
  return mode&&guidancePriority(mode).priority===2;
 });
 if(cutIndex<1)return null;
 const visits=plan.visits.slice(0,cutIndex),active=visits.map(visit=>byId.get(visit.id));
 // Keep every real load-bearing prerequisite of the retained prefix. Bodies
 // belonging solely to its removed suffix are released back to this kit.
 const entities=plan.entities.filter(entity=>active.some(body=>body.id===entity.id||
  body.center_mm[0]===entity.center_mm[0]&&body.center_mm[1]===entity.center_mm[1]&&body.center_mm[2]>=entity.center_mm[2]));
 const inventory=Object.fromEntries(Object.entries(input.inventory).map(([model,n])=>[model.slice(0,-4),n]));
 const closed=finishWebCandidate({inventory,entities,visits},nativeKit(input),{cols:input.cols,rows:input.rows,maxLayers:layer},policy);
 if(!closed)return null;
 return{key:nativeKey(closed.plan),candidate:closed,staticLength_mm:pathLength(closed.plan),layers:layer,...candidateStock(closed),
  prefixRetention:{version:VERSION,parentKey:candidate.key,cutIndex,criterion:'first horizontal turn with an original clear straight escape',physicalValidationRequired:true}};
}

export async function retainContinuedLayer(baseline,candidates,{input,layer,policy,score}){
 const chosen=[...baseline];
 const additional=candidates.filter(candidate=>candidate.layers===layer&&!chosen.some(row=>row.key===candidate.key));
 const longest=[...additional].sort((a,b)=>b.staticLength_mm-a.staticLength_mm||b.prediction.score-a.prediction.score||a.key.localeCompare(b.key))[0];
 if(!longest)return chosen;
 chosen.push(longest);
 const prefix=closeBeforeUnguidedJunction(longest,input,layer,policy);
 if(prefix&&!chosen.some(candidate=>candidate.key===prefix.key)){
  const existing=candidates.find(candidate=>candidate.key===prefix.key);
  if(existing){chosen.push({...existing,prefixRetention:prefix.prefixRetention});return chosen;}
  const inventory=Object.fromEntries(Object.entries(input.inventory).map(([model,n])=>[model.slice(0,-4),n]));
  const [prediction]=await score([{kind:'route',input:staticRoute(prefix.candidate,inventory)}]);
  chosen.push({...prefix,prediction});
  return chosen;
 }
 const largest=[...additional].filter(candidate=>!chosen.some(row=>row.key===candidate.key))
  .sort((a,b)=>b.functionalEntities-a.functionalEntities||b.totalEntities-a.totalEntities||b.staticLength_mm-a.staticLength_mm||a.key.localeCompare(b.key))[0];
 if(largest)chosen.push(largest);
 return chosen;
}
