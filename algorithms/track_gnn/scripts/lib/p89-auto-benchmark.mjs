import {createHash} from 'node:crypto';
import {validateInventoryAuto,searchInventoryAuto} from './p88-inventory-auto.mjs';
import {prefixModes,validateMultiPrefix} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';

export const digest=value=>createHash('sha256').update(typeof value==='string'?value:JSON.stringify(value)).digest('hex');
export const SOURCES=['scripts/lib/p89-auto-benchmark.mjs','scripts/benchmark-p89-inventory-auto.mjs','scripts/lib/p88-inventory-auto.mjs',
 'assets/vendor/motion-design/IdealMultiModelPrefix.js','assets/vendor/motion-design/FreeDurationPlanner.js',
 'assets/vendor/motion-design/IdealTrackPath.js','assets/vendor/motion-design/IdealConstantSpeedObjective.js',
 'assets/vendor/motion-design/ModuleCatalog.js','assets/vendor/motion-design/GeometryCalibration.js',
 'assets/vendor/StandardPieceCapabilities.js','assets/vendor/motion-design/Math.js','assets/vendor/motion-design/Scenario.js'];

// Fixed allocations, not rejection-sampled successful tasks. Include MK in total stock.
export function benchmarkTasks(){
 const profiles={
  'straight-heavy':{'2.glb':7,'5.glb':1,'6.glb':1},
  balanced:{'2.glb':4,'5.glb':3,'6.glb':3},
  'turn-heavy':{'2.glb':2,'5.glb':4,'6.glb':4},
  'multi-model':Object.fromEntries(Array.from({length:9},(_,i)=>[(i+2)+'.glb',1]))
 };
 const tasks=[];
 for(const total of [20,30,50])for(const [profile,weights] of Object.entries(profiles)){
  const names=Object.keys(weights),sum=Object.values(weights).reduce((a,b)=>a+b,0);
  const inventory=Object.fromEntries(names.map(m=>[m,Math.floor((total-1)*weights[m]/sum)]));
  let remainder=total-1-Object.values(inventory).reduce((a,b)=>a+b,0);
  // Largest remainder allocation; deterministic name tie break.
  const order=[...names].sort((a,b)=>((total-1)*weights[b]/sum-inventory[b])-((total-1)*weights[a]/sum-inventory[a])||a.localeCompare(b));
  for(let i=0;i<remainder;i++)inventory[order[i]]++;
  inventory['MK.glb']=1;
  const input={inventory,startModelName:'2.glb',cols:14,rows:14,minLength:2,maxLength:50,beamWidth:16,idealSpeed:1,searchMethod:'plain',rankingMode:'ideal-duration'};
  tasks.push({taskId:`p89-${total}-${profile}`,profile,inventoryTotal:total,input,sha256:digest(input)});
 }
 return tasks;
}

export function checkResult(input,result){
 const config=validateInventoryAuto(input);
 if(result.charged>input.budget||result.inferenceCount!==0||result.formalTrainingEligible!==false)throw Error('budget-or-provenance-invalid');
 if((result.routes.length===0)!==(result.completeCount===0)||result.completeCount<result.routes.length)throw Error('candidate-count-invalid');
 const seen=new Set();
 for(const route of result.routes){
  if(seen.has(route.candidateId))throw Error('duplicate-candidate');seen.add(route.candidateId);
  if(route.routeTask.routeLength!==route.nodes.length||route.nodes.length<config.minLength||route.nodes.length>config.maxLength)throw Error('length-invalid');
  if(JSON.stringify(route.routeTask.inventory)!==JSON.stringify(config.task.inventory))throw Error('inventory-context-invalid');
  const nodes=route.nodes.map((n,i)=>createFreeDurationPlacement(n.modelName,prefixModes[n.modelName]?.find(m=>m.id===n.modeId),n,i));
  validateMultiPrefix(route.routeTask,nodes);
  if(nodes.filter(n=>n.modelName==='MK.glb').length!==1||nodes.at(-1).modelName!=='MK.glb')throw Error('terminal-invalid');
  const path=buildIdealTrackPath({functionalSequence:nodes});
  if(path.status!=='available'||Math.abs(path.totalLengthCells-route.centerlineLength)>1e-9||Math.abs(route.idealDurationSeconds-route.centerlineLength/config.idealSpeed)>1e-9)throw Error('centerline-invalid');
  for(const [model,count] of Object.entries(config.task.inventory)){
   const used=nodes.filter(n=>n.modelName===model).length;
   if(used>count||route.usedInventory[model]!==used||route.remainingInventory[model]!==count-used)throw Error('inventory-invalid');
  }
  if(route.rapierStatus!=='not-run'||route.idealPathStatus!=='not-run'||route.realityStatus!=='not-tested'||route.formalTrainingEligible!==false||route.prefixProbability!==null)throw Error('status-contamination');
 }
 if(result.bestUsedBlocks!==(result.routes[0]?.nodes.length??null))throw Error('best-count-invalid');
 for(let i=1;i<result.routes.length;i++)if(result.routes[i].idealDurationSeconds>result.routes[i-1].idealDurationSeconds+1e-9)throw Error('ranking-invalid');
 const walk=value=>{if(typeof value==='number'&&!Number.isFinite(value))throw Error('non-finite');if(value&&typeof value==='object')Object.values(value).forEach(walk);};walk(result);
 return true;
}

export function runOnce(task,budget){
 const input={...task.input,budget},config=validateInventoryAuto(input);
 const start=performance.now(),result=searchInventoryAuto(config),milliseconds=performance.now()-start;
 checkResult(input,result);
 return {input,result,milliseconds,resultHash:digest(result)};
}
const median=values=>{const a=[...values].sort((a,b)=>a-b);return a.length%2?a[(a.length-1)/2]:(a[a.length/2-1]+a[a.length/2])/2;};
export function summarize(records,budgets){
 const rows=records.map(r=>({taskId:r.taskId,profile:r.profile,inventoryTotal:r.inventoryTotal,budget:r.budget,
  found:r.result.completeCount>0,completeCount:r.result.completeCount,retainedCandidateCount:r.result.routes.length,
  bestUsedBlocks:r.result.bestUsedBlocks,bestIdealSeconds:r.result.routes[0]?.idealDurationSeconds??null,
  bestCenterlineLength:r.result.routes[0]?.centerlineLength??null,charged:r.result.charged,budgetStatus:r.result.budgetStatus,
  millisecondsMedian:median(r.timings),millisecondsMin:Math.min(...r.timings),millisecondsMax:Math.max(...r.timings),resultHash:r.resultHash}));
 const byBudget=budgets.map(budget=>{const group=rows.filter(r=>r.budget===budget),found=group.filter(r=>r.found);return {budget,tasks:group.length,found:found.length,
  budgetExceeded:group.filter(r=>r.budgetStatus==='search-budget-exceeded').length,
  meanBestIdealSecondsAmongFound:found.length?found.reduce((s,r)=>s+r.bestIdealSeconds,0)/found.length:null,
  medianMilliseconds:group.length?median(group.map(r=>r.millisecondsMedian)):null};});
 const paired=[];
 for(const taskId of new Set(rows.map(r=>r.taskId))){
  const taskRows=rows.filter(r=>r.taskId===taskId).sort((a,b)=>a.budget-b.budget);
  for(let i=1;i<taskRows.length;i++){
   const a=taskRows[i-1],b=taskRows[i];
   paired.push({taskId,fromBudget:a.budget,toBudget:b.budget,comparison:!a.found&&!b.found?'neither-found':!a.found?'only-higher-found':!b.found?'only-lower-found':Math.abs(b.bestIdealSeconds-a.bestIdealSeconds)<1e-9?'tie':b.bestIdealSeconds>a.bestIdealSeconds?'higher-better':'higher-worse'});
  }
 }
 return {version:'p89-auto-benchmark-v1',logicalRuns:records.length,actualSearchExecutions:records.reduce((s,r)=>s+r.timings.length,0),rows,byBudget,paired,
  quality:{returnedRoutesGeometryVerified:true,repeatedResultsIdentical:true,rapierRuns:0,gnnCalls:0,formalTrainingEligible:false},
  limitations:['Only 12 fixed development tasks, one allocation per size/profile; not independent statistical evidence.',
   'Every task uses the same 14x14 single-layer workspace, fixed start and speed 1 cell/s.',
   'Only returned Top-12 route details are retained; completeCount includes all discovered completions, not all possible completions.',
   'Budget-aware width may change pruning: larger budget need not produce a better route.',
   'Centerline length divided by constant speed is ideal duration, not physical motion time; no global optimum proof.']};
}
