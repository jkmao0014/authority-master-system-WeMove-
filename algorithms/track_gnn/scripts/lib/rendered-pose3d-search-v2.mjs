// Archive COMPLETE legal children before beam pruning. No changes to model or physics.
import assert from 'node:assert/strict';
import {alignedModes,appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {finishCandidate} from './rendered-pose3d-continuation-v2.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from './rendered-pose3d-physical-key-v1.mjs';
import {decisionInput,stateKey,pathLength,modePortfolio,BUDGET} from './rendered-pose3d-search-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';
export {decisionInput,stateKey,pathLength,modePortfolio,BUDGET};
export const VERSION='rendered-pose3d-bounded-action-search-v2';
export function nativeKey(plan){return sha(stable({entities:plan.entities.map(e=>[e.model,e.center_mm,e.r]).sort((a,b)=>stable(a).localeCompare(stable(b))),
 visits:plan.visits.map(v=>{const e=plan.entities.find(e=>e.id===v.id);return[e.model,e.center_mm,e.r,v.input,v.output];})}));}
export function generatorCache(){
 const alignCache=new Map(),appendCache=new Map(),finishCache=new Map();
 const counts={alignHits:0,alignMisses:0,appendHits:0,appendMisses:0,finishHits:0,finishMisses:0};
 const sk=s=>sha(stable(s));
 return{counts,
  align(state,modes){const k=sk(state);if(alignCache.has(k)){counts.alignHits++;return alignCache.get(k);}counts.alignMisses++;const v=alignedModes(state,modes);alignCache.set(k,v);return v;},
  append(state,p,modes,budget){const k=sk(state)+p.modeId+stable(budget);if(appendCache.has(k)){counts.appendHits++;return appendCache.get(k);}counts.appendMisses++;const v=appendForwardVariants(state,p,modes,budget);appendCache.set(k,v);return v;},
  finish(state,kit){const k=sk(state)+kit.id;if(finishCache.has(k)){counts.finishHits++;return finishCache.get(k);}counts.finishMisses++;const v=finishCandidate(state,kit);finishCache.set(k,v);return v;}};
}
export async function boundedSearch(start,kit,modes,{arm,score,budget=BUDGET,dependencies={}}){
 assert(['rule','gnn'].includes(arm));assert(arm!=='gnn'||typeof score==='function');
 const align=dependencies.align??alignedModes,append=dependencies.append??appendForwardVariants,finish=dependencies.finish??finishCandidate,
  key=dependencies.key??stateKey,decision=dependencies.decision??decisionInput,
  route=dependencies.route??(c=>staticRoute(c,start.inventory)),candidateKey=dependencies.candidateKey??(c=>nativeKey(c.plan)),
  geometryKey=dependencies.physicalKey??(c=>physicalKey(route(c))),length=dependencies.length??pathLength;
 const counts={expanded:0,aligned:0,modePruned:0,appendAttempts:0,legalChildren:0,duplicateChildren:0,
  beamPruned:0,visitLimitPruned:0,scoredActions:0,completeCandidates:0,scoredRoutes:0,terminalChecksBeforePruning:0};
 const seen=new Set([key(start)]),completed=new Map(),events=[];
 function archive(state){counts.terminalChecksBeforePruning++;const candidate=finish(state,kit);if(!candidate)return;
  const k=candidateKey(candidate);if(!completed.has(k))completed.set(k,{key:k,candidate,staticLength_mm:length(candidate.plan),physicalKey:geometryKey(candidate)});
 }
 let frontier=[{state:start,priority:0,key:key(start)}];archive(start);
 while(frontier.length&&counts.expanded<budget.expansions){
  const node=frontier.shift(),state=node.state;counts.expanded++;
  if(state.visits.length>=budget.maximumVisits-1){counts.visitLimitPruned++;continue;}
  const all=align(state,modes).filter(x=>x.entity.center_mm[0]>=24&&x.entity.center_mm[0]<=840&&x.entity.center_mm[1]>=-840&&x.entity.center_mm[1]<=-24),selected=modePortfolio(all,budget.modesPerExpansion);
  counts.aligned+=all.length;counts.modePruned+=all.length-selected.length;
  const children=[];
  for(const proposal of selected){counts.appendAttempts++;
   for(const v of append(state,proposal,modes,{maximumVariants:budget.bearingVariants,maximumSupportPops:budget.supportPops})){
    counts.legalChildren++;const k=key(v.state);if(seen.has(k)){counts.duplicateChildren++;continue;}seen.add(k);
    // This check MUST precede action scoring and beam pruning, in both arms.
    archive(v.state);children.push({...v,key:k});
   }
  }
  const scores=arm==='gnn'&&children.length?await score(children.map(c=>({kind:'action',input:decision(state,c.action)}))):null;
  if(scores){assert.equal(scores.length,children.length);counts.scoredActions+=scores.length;}
  for(const [i,c]of children.entries()){const priority=scores?scores[i].score:length(c.state);assert(Number.isFinite(priority));frontier.push({...c,priority});}
  frontier.sort((a,b)=>b.priority-a.priority||a.key.localeCompare(b.key));counts.beamPruned+=Math.max(0,frontier.length-budget.beam);frontier=frontier.slice(0,budget.beam);
  events.push({expansion:counts.expanded,stateKey:node.key,visits:state.visits.length,bodies:state.entities.length,
   aligned:all.length,selectedModes:selected.map(x=>x.modeId),children:children.map((c,i)=>({key:c.key,modeId:c.modeId,bodies:c.state.entities.length,
    visits:c.state.visits.length,score:scores?.[i]??null,staticLength_mm:length(c.state)})),keptKeys:frontier.map(c=>c.key),completeSoFar:completed.size});
 }
 counts.completeCandidates=completed.size;const candidates=[...completed.values()];
 if(arm==='gnn'&&candidates.length){const scores=await score(candidates.map(c=>({kind:'route',input:route(c.candidate)})));counts.scoredRoutes=scores.length;for(const [i,c]of candidates.entries())c.prediction=scores[i];}
 candidates.sort((a,b)=>(arm==='gnn'?b.prediction.score-a.prediction.score:b.staticLength_mm-a.staticLength_mm)||a.key.localeCompare(b.key));
 return{arm,budget,counts,events,candidates:candidates.slice(0,budget.candidateLimit),unselectedCandidateKeys:candidates.slice(budget.candidateLimit).map(c=>c.key),
  stoppedBy:frontier.length?'expansion-budget':'frontier-empty',exhaustive:false,status:candidates.length?'complete-static-candidates':'search-budget-no-witness'};
}
