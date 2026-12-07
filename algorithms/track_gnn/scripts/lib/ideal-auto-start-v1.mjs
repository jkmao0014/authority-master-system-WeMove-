import {prefixModes,prefixHash} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {searchStaticStartWeb} from './ideal-static-start-web-v1.mjs';
export function selectStartPortfolio(inventory){
 return ['2.glb','5.glb','6.glb','3.glb','4.glb','7.glb','8.glb','9.glb','10.glb'].filter(m=>inventory[m]>0).slice(0,3).map(model=>({startModelName:model,startModeId:prefixModes[model].find(m=>m.outputDir===0).id,startOutputDirection:0}));
}
export async function searchAutoStart(task,{budget,budgetPolicy='adaptive'},signal){
 if(!Number.isInteger(budget)||budget<1)throw Error('invalid-total-budget');
 const portfolio=selectStartPortfolio(task.inventory);if(!portfolio.length)throw Error('no-static-start-stock');
 const details=[],routes=new Map();
 for(const [i,start]of portfolio.entries()){
  if(signal?.aborted)throw Error('search-cancelled');
  const quota=Math.floor(budget/portfolio.length)+(i<budget%portfolio.length?1:0);
  const startTask={...task,...start,taskId:task.taskId+'-'+prefixHash(start).slice(0,8)};
  const result=await searchStaticStartWeb(startTask,{budget:quota,budgetPolicy},signal);
  for(const r of result.routes)routes.set(r.candidateId,r);
  details.push({...start,quota,attempts:result.attempts,budgetStatus:result.budgetStatus,searchDetails:result.searchDetails});
 }
 const sorted=[...routes.values()].sort((a,b)=>b.centerlineLength-a.centerlineLength||b.nodes.length-a.nodes.length||a.candidateId.localeCompare(b.candidateId));
 return {taskId:task.taskId,portfolio,attempts:details.reduce((s,d)=>s+d.attempts,0),totalBudget:budget,startDetails:details,routes:sorted,bestCandidate:sorted[0]??null,bestLength:sorted[0]?.centerlineLength??null,budgetStatus:details.some(d=>d.budgetStatus==='budget-exhausted')?'budget-exhausted':sorted.length?'complete-found':'no-completion-found',formalTrainingEligible:false,limits:['At most three deterministic stocked models; one right-output mode each','Fixed start cell; not all possible starts','Not a GNN or physical result']};
}
