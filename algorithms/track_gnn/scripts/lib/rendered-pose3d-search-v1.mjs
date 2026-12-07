// New offline planner. Frozen old planners and deployed adapters are not edited.
import assert from 'node:assert/strict';
import {alignedModes,appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {finishCandidate} from './rendered-pose3d-continuation-v2.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from './rendered-pose3d-physical-key-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';
export const VERSION='rendered-pose3d-bounded-action-search-v1';
export const BUDGET=Object.freeze({expansions:24,beam:4,modesPerExpansion:12,bearingVariants:3,
 supportPops:48,maximumVisits:12,candidateLimit:2});
export function decisionInput(state,action){
 const before=staticRoute({plan:state},state.inventory),after=staticRoute({plan:{entities:[...state.entities,...action.newEntities],visits:[...state.visits,action.visit]}},state.inventory);
 assert.deepEqual(after.visits.slice(0,-1),before.visits);
 const ids=new Set(before.entities.map(e=>e.id));
 const input={state:before,action:{kind:action.kind,newEntities:after.entities.filter(e=>!ids.has(e.id)),visit:after.visits.at(-1)}};
 assert.equal(input.action.newEntities.length,action.newEntities.length);
 return input;
}
export function stateKey(state){return sha(stable(staticRoute({plan:state},state.inventory)));}
export function pathLength(state){let n=0;for(const v of state.visits)if(v.witness)for(let i=1;i<v.witness.length;i++)n+=Math.hypot(...v.witness[i].map((x,k)=>x-v.witness[i-1][k]));return n;}
export function modePortfolio(proposals,limit){
 // Same finite, model-diverse legal-mode prefilter in both arms; no physical labels.
 const buckets=new Map();
 for(const p of [...proposals].sort((a,b)=>Number(b.alreadyPlaced)-Number(a.alreadyPlaced)||a.modeId.localeCompare(b.modeId))){
  const k=(p.alreadyPlaced?'0:':'1:')+p.entity.model;if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(p);
 }
 const groups=[...buckets.values()],out=[];
 for(let i=0;out.length<limit&&groups.some(xs=>xs[i]);i++)for(const xs of groups)if(xs[i]&&out.length<limit)out.push(xs[i]);
 return out;
}
export async function boundedSearch(start,kit,modes,{arm,score,budget=BUDGET,dependencies={}}){
 assert(['rule','gnn'].includes(arm));assert(arm!=='gnn'||typeof score==='function');
 const align=dependencies.align??alignedModes,append=dependencies.append??appendForwardVariants,
  finish=dependencies.finish??finishCandidate,key=dependencies.key??stateKey,
  decision=dependencies.decision??decisionInput,route=dependencies.route??(c=>staticRoute(c,start.inventory)),
  candidateKey=dependencies.candidateKey??(c=>physicalKey(route(c))),length=dependencies.length??pathLength;
 const counts={expanded:0,aligned:0,modePruned:0,appendAttempts:0,legalChildren:0,duplicateChildren:0,
  beamPruned:0,visitLimitPruned:0,scoredActions:0,completeCandidates:0,scoredRoutes:0};
 const seen=new Set([key(start)]),completed=new Map(),events=[];
 let frontier=[{state:start,priority:0,key:key(start)}];
 while(frontier.length&&counts.expanded<budget.expansions){
  const node=frontier.shift(),state=node.state;counts.expanded++;
  const candidate=finish(state,kit);
  if(candidate){const k=candidateKey(candidate);if(!completed.has(k))completed.set(k,{key:k,candidate,staticLength_mm:length(candidate.plan)});}
  if(state.visits.length>=budget.maximumVisits-1){counts.visitLimitPruned++;continue;}
  const all=align(state,modes).filter(x=>x.entity.center_mm[0]>=24&&x.entity.center_mm[0]<=840&&x.entity.center_mm[1]>=-840&&x.entity.center_mm[1]<=-24);
  const selected=modePortfolio(all,budget.modesPerExpansion);counts.aligned+=all.length;counts.modePruned+=all.length-selected.length;
  const children=[];
  for(const proposal of selected){counts.appendAttempts++;
   const variants=append(state,proposal,modes,{maximumVariants:budget.bearingVariants,maximumSupportPops:budget.supportPops});
   for(const v of variants){counts.legalChildren++;const k=key(v.state);if(seen.has(k)){counts.duplicateChildren++;continue;}seen.add(k);children.push({...v,key:k});}
  }
  const scores=arm==='gnn'&&children.length?await score(children.map(c=>({kind:'action',input:decision(state,c.action)}))):null;
  if(scores){assert.equal(scores.length,children.length);counts.scoredActions+=scores.length;}
  for(const [i,c]of children.entries()){const priority=scores?scores[i].score:length(c.state);assert(Number.isFinite(priority));
   frontier.push({...c,priority});
  }
  frontier.sort((a,b)=>b.priority-a.priority||a.key.localeCompare(b.key));
  counts.beamPruned+=Math.max(0,frontier.length-budget.beam);frontier=frontier.slice(0,budget.beam);
  events.push({expansion:counts.expanded,stateKey:node.key,visits:state.visits.length,bodies:state.entities.length,
   aligned:all.length,selectedModes:selected.map(x=>x.modeId),children:children.map((c,i)=>({key:c.key,modeId:c.modeId,
    bodies:c.state.entities.length,visits:c.state.visits.length,score:scores?.[i]??null,staticLength_mm:length(c.state)})),
   keptKeys:frontier.map(c=>c.key),completeSoFar:completed.size});
 }
 counts.completeCandidates=completed.size;
 const candidates=[...completed.values()];
 if(arm==='gnn'&&candidates.length){const scores=await score(candidates.map(c=>({kind:'route',input:route(c.candidate)})));counts.scoredRoutes=scores.length;
  for(const [i,c]of candidates.entries())c.prediction=scores[i];
 }
 candidates.sort((a,b)=>(arm==='gnn'?b.prediction.score-a.prediction.score:b.staticLength_mm-a.staticLength_mm)||a.key.localeCompare(b.key));
 return{arm,budget,counts,events,candidates:candidates.slice(0,budget.candidateLimit),
  unselectedCandidateKeys:candidates.slice(budget.candidateLimit).map(c=>c.key),
  stoppedBy:frontier.length?'expansion-budget':'frontier-empty',exhaustive:false,
  status:candidates.length?'complete-static-candidates':'search-budget-no-witness'};
}
