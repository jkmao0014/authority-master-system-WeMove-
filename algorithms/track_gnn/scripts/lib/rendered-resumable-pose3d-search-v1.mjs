import assert from 'node:assert/strict';
import {alignedModes,appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {finishCandidate} from './rendered-pose3d-continuation-v2.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from './rendered-pose3d-physical-key-v1.mjs';
import {decisionInput,stateKey,pathLength,modePortfolio,BUDGET,nativeKey} from './rendered-pose3d-search-v2.mjs';

export const VERSION='resumable-original-pose3d-search-v1';

export function createSearchSession(start,kit,modes,{arm,score,budget=BUDGET,dependencies={}}){
 assert(['rule','gnn'].includes(arm));
 assert(arm!=='gnn'||typeof score==='function');
 const align=dependencies.align??alignedModes;
 const selectModes=dependencies.selectModes??modePortfolio;
 const append=dependencies.append??appendForwardVariants;
 const finish=dependencies.finish??finishCandidate;
 const key=dependencies.key??stateKey;
 const decision=dependencies.decision??decisionInput;
 const route=dependencies.route??(candidate=>staticRoute(candidate,start.inventory));
 const candidateKey=dependencies.candidateKey??(candidate=>nativeKey(candidate.plan));
 const geometryKey=dependencies.physicalKey??(candidate=>physicalKey(route(candidate)));
 const length=dependencies.length??pathLength;
 let frontierPolicy=dependencies.frontierPolicy;
 const counts={expanded:0,aligned:0,modePruned:0,appendAttempts:0,legalChildren:0,duplicateChildren:0,
  beamPruned:0,visitLimitPruned:0,scoredActions:0,completeCandidates:0,scoredRoutes:0,terminalChecksBeforePruning:0};
 const seen=new Set([key(start)]),completed=new Map(),events=[];
 let frontier=[{state:start,priority:0,key:key(start)}];

 function archive(state){
  counts.terminalChecksBeforePruning++;
  const candidate=finish(state,kit);
  if(!candidate)return;
  const candidateId=candidateKey(candidate);
  if(!completed.has(candidateId))completed.set(candidateId,{key:candidateId,candidate,
   staticLength_mm:length(candidate.plan),physicalKey:geometryKey(candidate)});
 }
 archive(start);

 async function advance(maximumExpansions=1){
  assert(Number.isInteger(maximumExpansions)&&maximumExpansions>=0);
  const limit=counts.expanded+maximumExpansions;
  while(frontier.length&&counts.expanded<limit){
   const node=frontierPolicy?frontierPolicy.take(frontier):frontier.shift(),state=node.state;
   counts.expanded++;
   if(state.visits.length>=budget.maximumVisits-1){counts.visitLimitPruned++;continue;}
   const all=align(state,modes).filter(proposal=>proposal.entity.center_mm[0]>=24&&proposal.entity.center_mm[0]<=840&&proposal.entity.center_mm[1]>=-840&&proposal.entity.center_mm[1]<=-24);
   const selected=selectModes(all,budget.modesPerExpansion);
   counts.aligned+=all.length;
   counts.modePruned+=all.length-selected.length;
   const children=[];
   for(const proposal of selected){
    counts.appendAttempts++;
    const variants=append(state,proposal,modes,{maximumVariants:budget.bearingVariants,maximumSupportPops:budget.supportPops});
    for(const child of variants){
     counts.legalChildren++;
     const childKey=key(child.state);
     if(seen.has(childKey)){counts.duplicateChildren++;continue;}
     seen.add(childKey);
     archive(child.state);
     children.push({...child,key:childKey});
    }
   }
   const scores=arm==='gnn'&&children.length?await score(children.map(child=>({kind:'action',input:decision(state,child.action)}))):null;
   if(scores){assert.equal(scores.length,children.length);counts.scoredActions+=scores.length;}
   for(const[index,child]of children.entries()){
    const priority=scores?scores[index].score:length(child.state);
    assert(Number.isFinite(priority));
    frontier.push({...child,priority});
   }
   const beforePruning=frontier.length;
   if(frontierPolicy)frontier=frontierPolicy.retain(frontier);
   else{
    frontier.sort((a,b)=>b.priority-a.priority||a.key.localeCompare(b.key));
    frontier=frontier.slice(0,budget.beam);
   }
   counts.beamPruned+=beforePruning-frontier.length;
   events.push({expansion:counts.expanded,stateKey:node.key,visits:state.visits.length,bodies:state.entities.length,
    aligned:all.length,selectedModes:selected.map(proposal=>proposal.modeId),
    children:children.map((child,index)=>({key:child.key,modeId:child.modeId,bodies:child.state.entities.length,
     visits:child.state.visits.length,score:scores?.[index]??null,staticLength_mm:length(child.state)})),
    keptKeys:frontier.map(child=>child.key),completeSoFar:completed.size});
  }
  return{expanded:counts.expanded,hasFrontier:frontier.length>0};
 }

 async function result(){
  const candidates=[...completed.values()];
  counts.completeCandidates=candidates.length;
  const pending=candidates.filter(candidate=>!Object.hasOwn(candidate,'prediction'));
  if(arm==='gnn'&&pending.length){
   const scores=await score(pending.map(candidate=>({kind:'route',input:route(candidate.candidate)})));
   assert.equal(scores.length,pending.length);
   counts.scoredRoutes+=scores.length;
   for(const[index,candidate]of pending.entries())candidate.prediction=scores[index];
  }
  candidates.sort((a,b)=>(arm==='gnn'?b.prediction.score-a.prediction.score:b.staticLength_mm-a.staticLength_mm)||a.key.localeCompare(b.key));
  return{arm,budget,counts:{...counts},events,candidates,frontier:frontierPolicy?.summary(frontier),stoppedBy:frontier.length?'expansion-budget':'frontier-empty',
   exhaustive:false,status:candidates.length?'complete-static-candidates':'search-budget-no-witness'};
 }
 return{advance,result,hasFrontier:()=>frontier.length>0,expanded:()=>counts.expanded,
  candidateKeys:()=>[...completed.keys()],frontierSummary:()=>frontierPolicy?.summary(frontier),
  setFrontierPolicy(policy){frontierPolicy=policy;frontier=policy.retain(frontier);}};
}

export async function continueSharedFrontiers(sessions,budget){
 assert(Number.isInteger(budget)&&budget>=0);
 let expanded=0,rounds=0;
 while(expanded<budget&&sessions.some(session=>session.hasFrontier())){
  rounds++;
  for(const session of sessions){
   if(expanded>=budget)break;
   if(!session.hasFrontier())continue;
   const before=session.expanded();
   await session.advance(1);
   expanded+=session.expanded()-before;
  }
 }
 return{expanded,rounds,remaining:budget-expanded,activeFrontiers:sessions.filter(session=>session.hasFrontier()).length};
}
