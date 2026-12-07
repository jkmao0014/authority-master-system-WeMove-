import assert from 'node:assert/strict';
import {validateInventoryAuto,searchInventoryAuto} from './p88-inventory-auto.mjs';
import {compact,spatialKey,selectFrontier} from './p90-multimodel-diagnosis.mjs';
import {prefixModes,PREFIX_MODELS,prefixHash,expandMultiPrefix,validateMultiPrefix} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';
import {digest} from './p89-auto-benchmark.mjs';

export const VERSION='p92-protected-spatial-diversity-v1';
export const RULE={smallWidthMax:3,protectedFraction:0.5,scope:'Single beam and one shared expansion budget; small width keeps ordinary order; otherwise reserve half ordinary slots before spatial exploration.'};
export function protectedFrontier(sorted,width){
 if(!Number.isInteger(width)||width<1)throw Error('invalid-protected-width');
 if(width<=RULE.smallWidthMax)return sorted.slice(0,width);
 const chosen=sorted.slice(0,Math.ceil(width*RULE.protectedFraction)),ids=new Set(chosen),shapes=new Set(chosen.map(n=>spatialKey(n.nodes)));
 if(chosen.length>=width)return chosen;
 for(const node of sorted){if(ids.has(node))continue;const key=spatialKey(node.nodes);if(!shapes.has(key)){chosen.push(node);ids.add(node);shapes.add(key);if(chosen.length===width)return chosen;}}
 for(const node of sorted)if(!ids.has(node)){chosen.push(node);ids.add(node);if(chosen.length===width)break;}
 return chosen;
}
const lengths=new Map();
for(const model of PREFIX_MODELS)for(const mode of prefixModes[model]){
 const p=buildIdealTrackPath({functionalSequence:[createFreeDurationPlacement(model,mode,{col:0,row:0,layer:0},0)]});
 if(p.segments.length!==1||p.failures.some(f=>f.reason!=='unique-terminal-mk-required'))throw Error('missing-static-centerline');
 lengths.set(mode.id,p.segments[0].lengthCells);
}
const maxCost=Math.max(...[0,1,2,3].map(d=>PREFIX_MODELS.reduce((s,m)=>s+prefixModes[m].filter(x=>x.inputTravelDir===d).length,0)));
const project=r=>({charged:r.charged,completeCount:r.completeCount,layers:r.layers,testedLengths:r.testedLengths,routes:r.routes.map(x=>({candidateId:x.candidateId,nodes:x.nodes,centerlineLength:x.centerlineLength,idealDurationSeconds:x.idealDurationSeconds}))});
export function protectedSearch(input,policy='protected-diversity',signal){
 if(!['baseline','spatial-diversity','protected-diversity'].includes(policy))throw Error('unknown-protected-policy');
 const c=validateInventoryAuto(input),{task,startMode,minLength,maxLength,budget,beamWidth,idealSpeed}=c;
 let charged=0,budgetHit=false;const charge=()=>{if(signal?.aborted)throw Error('cancelled');if(charged>=budget){budgetHit=true;return false;}charged++;return true;};
 let frontier=[{nodes:[createFreeDurationPlacement(task.startModelName,startMode,task.startCell,0)],length:lengths.get(startMode.id)}];
 const routes=new Map(),layers=[],trace=[];
 for(let depth=1;depth<maxLength&&frontier.length;depth++){
  if(signal?.aborted)throw Error('cancelled');const next=[];let completed=0;
  for(const parent of frontier){
   if(depth+1>=minLength){
    const routeTask={...task,routeLength:depth+1,taskId:task.taskId+'-n'+(depth+1)};
    for(const nodes of expandMultiPrefix(routeTask,parent.nodes,charge)){
     validateMultiPrefix(routeTask,nodes);const path=buildIdealTrackPath({functionalSequence:nodes});assert.equal(path.status,'available');
     const plain=compact(nodes),candidateId='p88-route-'+prefixHash({taskId:task.taskId,nodes:plain}).slice(0,24);
     if(!routes.has(candidateId)){completed++;routes.set(candidateId,{candidateId,routeTask,nodes:plain,centerlineLength:path.totalLengthCells,idealDurationSeconds:path.totalLengthCells/idealSpeed});}
    }
   }
   if(budgetHit)break;
   if(depth+1<maxLength)for(const nodes of expandMultiPrefix(task,parent.nodes,charge))next.push({nodes,length:parent.length+lengths.get(nodes.at(-1).mode.id)});
   if(budgetHit)break;
  }
  for(const node of next)node.key=prefixHash(node.nodes);
  next.sort((a,b)=>b.length-a.length||a.key.localeCompare(b.key));
  const remaining=maxLength-depth-1,widthCap=remaining?Math.max(1,Math.min(beamWidth,Math.floor((budget-charged)/(remaining*maxCost)))):beamWidth;
  const selected=policy==='protected-diversity'?protectedFrontier(next,widthCap):selectFrontier(next,widthCap,policy);
  layers.push({depth:depth+1,generated:next.length,kept:selected.length,completed,charged,widthCap});
  trace.push({depth:depth+1,widthCap,generated:next.length,kept:selected.length,charged,
   generatedShapes:new Set(next.map(n=>spatialKey(n.nodes))).size,keptShapes:new Set(selected.map(n=>spatialKey(n.nodes))).size,
   ordinaryPrefixPreserved:selected.slice(0,widthCap<=RULE.smallWidthMax?widthCap:Math.ceil(widthCap/2)).every((n,i)=>n===next[i]),
   selectedHash:digest(selected.map(n=>compact(n.nodes)))});
  frontier=selected;if(budgetHit)break;
 }
 const ranked=[...routes.values()].sort((a,b)=>b.idealDurationSeconds-a.idealDurationSeconds||a.candidateId.localeCompare(b.candidateId));
 const result={routes:ranked.slice(0,12),charged,completeCount:routes.size,layers,testedLengths:[...new Set(ranked.map(r=>r.nodes.length))].sort((a,b)=>a-b),budgetStatus:budgetHit?'search-budget-exceeded':ranked.length?'complete-candidates-found':'beam-exhausted-no-route'};
 if(policy==='baseline')assert.deepEqual(project(result),project(searchInventoryAuto(c)));
 return {version:VERSION,policy,input,result,trace,formalTrainingEligible:false,gnnUsed:false,rapierUsed:false};
}
