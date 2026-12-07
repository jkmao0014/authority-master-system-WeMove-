// Same checkpoint and finite search budgets asv1, with a static gravity/aperture prior.
import {validatePose3dInput,webForwardModes as originalModes,seedPortfolio as originalSeeds,nativeKit,candidateStock,LIMITS,finishWebCandidate as originalFinish} from './rendered-pose3d-web-search-v1.mjs';
import {alignedModes,appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {boundedSearch} from './rendered-pose3d-search-v2.mjs';
import {createGravityPolicy,inspectGravityMode,POLICY_VERSION,POLICY} from './rendered-gravity-channel-policy-v1.mjs';
import {stable} from './platform-simulation.mjs';
import {completeWithPlacedReceivers,completionModes,VERSION as RECEIVER_VERSION} from './rendered-placed-receiver-completion-v1.mjs';
export {completionModes};
export {validatePose3dInput,nativeKit,candidateStock,LIMITS};
export const VERSION='rendered-pose3d-empty-scene-receiver-search-v5';
let allowedModes,coverage;
export function webForwardModes(){if(!allowedModes){const all=originalModes(),decisions=all.map(m=>({m,result:inspectGravityMode(m)}));
 allowedModes=decisions.filter(x=>x.result.allowed).map(x=>x.m);coverage={original:all.length,allowed:allowedModes.length,
 rejected:decisions.filter(x=>!x.result.allowed).map(x=>({modeId:x.m.id,model:x.m.model,reason:x.result.reason,openings:x.result.openings.map(o=>o.worldNormal)}))};}return allowedModes;}
export function modeCoverage(){webForwardModes();return coverage;}
export function seedPortfolio(input,layers,modes=webForwardModes()){return originalSeeds(input,layers,modes);}
export function finishWebCandidate(state,kit,area,policy=createGravityPolicy()){
 const candidate=originalFinish(state,kit,area);if(!candidate)return null;
 const check=policy.plan(candidate.plan);if(!check.passed)return null;
 return{...candidate,evidence:{...candidate.evidence,generatorPolicy:{version:POLICY_VERSION,passed:true,joins:check.joints.length,notPhysicsValidated:true}}};
}
export function finishViaPlacedChannels(start,kit,modes,area,policy,{maximumPops=LIMITS.placedCompletionPops}={}){
 const queue=[start],seen=new Set();let pops=0;
 while(queue.length&&pops<maximumPops){const state=queue.shift(),key=stable(state.visits.map(v=>[v.id,v.input,v.output]));if(seen.has(key))continue;seen.add(key);pops++;
  const candidate=finishWebCandidate(state,kit,area,policy);if(candidate)return{candidate,pops};
  if(state.visits.length>=LIMITS.maximumVisits-1)continue;
  for(const x of alignedModes(state,modes).filter(x=>x.alreadyPlaced).sort((a,b)=>a.modeId.localeCompare(b.modeId))){
   if(!policy.joint(state.entities,state.visits.at(-1),x.visit).passed)continue;
   queue.push({...state,visits:[...state.visits,x.visit]});}
 }return{candidate:null,pops};
}
export async function searchPose3dWeb(raw,{score,progress=()=>{}}){
 const p=validatePose3dInput(raw),allModes=webForwardModes(),kit=nativeKit(raw),policy=createGravityPolicy(),seeds=[],trials=[];
 for(let layer=p.minimumLayers;layer<=p.maxLayers;layer++){
  const portfolio=seedPortfolio(raw,layer,allModes);trials.push({...portfolio,roots:portfolio.roots.map(({state,...r})=>({...r,bodies:state.entities.length,models:state.entities.map(e=>e.model)}))});
  for(const[index,s]of portfolio.roots.entries())seeds.push({...s,index,layers:layer});progress({phase:'initial-layouts',layers:layer,roots:portfolio.roots.length});}
 const candidates=new Map(),searches=[];let remainingBudget=p.budget;
 for(const[index,s]of seeds.entries()){
  const budget={expansions:Math.floor(remainingBudget/(seeds.length-index)),beam:p.beamWidth,...LIMITS,candidateLimit:LIMITS.candidatesPerSeed},
   area={cols:p.cols,rows:p.rows,maxLayers:s.layers};let placedCompletionPops=0;
  const dependencies={
   align:(state,ms)=>alignedModes(state,ms).filter(x=>x.entity.center_mm[0]>=24&&x.entity.center_mm[0]<=p.cols*48-24&&x.entity.center_mm[1]<=-24&&x.entity.center_mm[1]>=-p.rows*48+24&&x.entity.center_mm[2]<=48*s.layers-24),
   append:(state,proposal,ms,budget)=>appendForwardVariants(state,proposal,ms,budget).filter(child=>policy.joint(child.state.entities,state.visits.at(-1),proposal.visit).passed),
   finish:(state,k)=>{const result=completeWithPlacedReceivers(state,k,area,policy);placedCompletionPops+=result.pops;return result.candidate;}};
  const started=performance.now(),result=await boundedSearch(s.state,kit,allModes,{arm:'gnn',score,budget,dependencies});remainingBudget-=result.counts.expanded;
  searches.push({layers:s.layers,rootIndex:s.index,rootKey:s.key,elapsed_s:(performance.now()-started)/1000,placedCompletionPops,...result});
  for(const c of result.candidates)if(!candidates.has(c.key))candidates.set(c.key,{...c,layers:s.layers,...candidateStock(c.candidate)});
  progress({phase:'search-root',layers:s.layers,root:s.index,candidates:result.candidates.length,expanded:result.counts.expanded});
 }
 const entries=[],retention=[];
 for(let layer=p.minimumLayers;layer<=p.maxLayers;layer++){
  const rows=[...candidates.values()].filter(c=>c.layers===layer).sort((a,b)=>b.prediction.score-a.prediction.score||a.key.localeCompare(b.key)),chosen=[];
  if(rows.length){chosen.push(rows[0]);const largest=[...rows].sort((a,b)=>b.totalEntities-a.totalEntities||b.prediction.score-a.prediction.score||a.key.localeCompare(b.key))[0];if(largest.key!==rows[0].key)chosen.push(largest);}
  for(const distinct of [true,false])for(const c of rows){if(chosen.length>=LIMITS.candidatesPerLayer)break;if(chosen.some(x=>x.key===c.key)||distinct&&chosen.some(x=>x.totalEntities===c.totalEntities))continue;chosen.push(c);}
  entries.push(...chosen);retention.push({layers:layer,found:rows.length,retained:chosen.map(c=>c.key)});
 }
 return{version:VERSION,entries,searches,trials,retention,diagnostics:{version:VERSION,fromEmptyScene:true,teacherSeedsUsed:false,trainingExamplesUsedForPlanning:false,
  budget:p.budget,expanded:searches.reduce((n,s)=>n+s.counts.expanded,0),rootLayouts:seeds.length,rootSearches:searches.length,
  layerCounts:Object.fromEntries([1,2,3,4].map(l=>[l,entries.filter(e=>e.layers===l).length])),limits:LIMITS,
  placedCompletionPops:searches.reduce((n,s)=>n+s.placedCompletionPops,0),allRoutesEnumerated:false,physicsRuns:0,stockTotal:16,oneSolidSupportInStock:true,functionalBodiesMayBear:true,
  placedReceiverCompletion:RECEIVER_VERSION,generatorPolicy:{version:POLICY_VERSION,settings:POLICY,originalModes:coverage.original,allowedModes:coverage.allowed,rejectedModes:coverage.rejected.length,checks:policy.stats},
  qualification:'Samev1 finite root/bearing/beam/node/closure/retention budgets and checkpoints. Horizontal exposed grooves must face upward; interior bores and descending channels retain original geometric tests. Every added/reused/terminal joint has a finite sampled0.25mm sphere-centre aperture check. Conservative generator pruning may exclude feasible designs; not continuous robustness, dynamic stability, exhaustive coverage or global optimality. Physics remains mandatory.'}};
}
