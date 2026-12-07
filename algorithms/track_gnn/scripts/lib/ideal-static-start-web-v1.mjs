import {searchStaticStartCandidates} from '../ideal-static-start-candidates-v1.mjs';
import {prefixHash} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
export async function searchStaticStartWeb(task,{budget,budgetPolicy='equal'},signal){
 const lengths=Array.from({length:task.maxRouteLength-task.minRouteLength+1},(_,i)=>task.maxRouteLength-i),details=[],routes=new Map();
 for(const [i,routeLength] of lengths.entries()){
  if(signal?.aborted)throw Error('search-cancelled');
  const remaining=budget-details.reduce((sum,r)=>sum+r.charged,0);
  const quota=budgetPolicy==='adaptive'?(i===lengths.length-1?remaining:Math.ceil(remaining/2)):Math.floor(budget/lengths.length)+(i<budget%lengths.length?1:0);
  const result=await searchStaticStartCandidates({...task,routeLength},'rule3',quota);
  for(const r of result.routes){const candidateId=prefixHash(r.nodes);routes.set(candidateId,{...r,candidateId,geometryStatus:'geometry-verified',rapierStatus:'not-run',gnnStatus:'not-used'});}
  const {routes:omitted,...detail}=result;details.push({...detail,routeLength});
  await new Promise(resolve=>setTimeout(resolve,0));
 }
 if(signal?.aborted)throw Error('search-cancelled');
 const sorted=[...routes.values()].sort((a,b)=>b.centerlineLength-a.centerlineLength||b.nodes.length-a.nodes.length||a.candidateId.localeCompare(b.candidateId));
 return {taskId:task.taskId,method:'diverse-rule3',attempts:details.reduce((s,r)=>s+r.charged,0),budgetStatus:details.some(r=>r.mainBudgetHit)?'budget-exhausted':sorted.length?'complete-found':'no-completion-found',routes:sorted,bestCandidate:sorted[0]??null,bestLength:sorted[0]?.centerlineLength??null,executionError:null,formalTrainingEligible:false,searchDetails:details,budgetAllocation:budgetPolicy==='adaptive'?'half-remaining-longest-first-v1':'fixed-equal-quotas-longest-first',totalBudget:budget};
}
