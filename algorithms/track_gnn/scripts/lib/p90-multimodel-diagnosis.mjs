import assert from 'node:assert/strict';
import {validateInventoryAuto,searchInventoryAuto} from './p88-inventory-auto.mjs';
import {prefixModes,PREFIX_MODELS,prefixHash,expandMultiPrefix,validateMultiPrefix} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';

export const compact=nodes=>nodes.map(n=>({modelName:n.modelName,modeId:n.mode.id,col:n.col,row:n.row,layer:n.layer,rotation:n.rotation}));
export const restore=nodes=>nodes.map((n,i)=>createFreeDurationPlacement(n.modelName,prefixModes[n.modelName].find(m=>m.id===n.modeId),n,i));
// Absolute geometry including orientation: no translation/rotation equivalence in a bounded workspace.
export const spatialKey=nodes=>JSON.stringify(nodes.map(n=>[n.col,n.row,n.layer,n.mode.inputTravelDir,n.mode.outputDir]));
export function selectFrontier(sorted,width,policy){
 if(policy==='baseline')return sorted.slice(0,width);
 if(policy!=='spatial-diversity')throw Error('unknown-diagnostic-policy');
 const keys=new Set(),chosen=[];
 for(const n of sorted){const key=spatialKey(n.nodes);if(!keys.has(key)){keys.add(key);chosen.push(n);if(chosen.length===width)return chosen;}}
 // Resource variants are not equivalent and are not deleted globally. Fill remaining beam slots.
 for(const n of sorted)if(!chosen.includes(n)){chosen.push(n);if(chosen.length===width)break;}
 return chosen;
}
const lengths=new Map();
for(const model of PREFIX_MODELS)for(const mode of prefixModes[model]){
 const path=buildIdealTrackPath({functionalSequence:[createFreeDurationPlacement(model,mode,{col:0,row:0,layer:0},0)]});
 if(path.segments.length!==1||path.failures.some(f=>f.reason!=='unique-terminal-mk-required'))throw Error('unavailable-segment');
 lengths.set(mode.id,path.segments[0].lengthCells);
}
const cost=Math.max(...[0,1,2,3].map(d=>PREFIX_MODELS.reduce((s,m)=>s+prefixModes[m].filter(x=>x.inputTravelDir===d).length,0)));
const turns=nodes=>nodes.filter(n=>n.mode.ability==='curve').length;
function projection(result){return {charged:result.charged,completeCount:result.completeCount,layers:result.layers,testedLengths:result.testedLengths,
 routes:result.routes.map(r=>({candidateId:r.candidateId,nodes:r.nodes,centerlineLength:r.centerlineLength,idealDurationSeconds:r.idealDurationSeconds}))};}

export function traceAuto(input,policy='baseline'){
 const config=validateInventoryAuto(input),{task,startMode,minLength,maxLength,budget,beamWidth,idealSpeed}=config;
 let charged=0,budgetHit=false;const charge=()=>{if(charged>=budget){budgetHit=true;return false;}charged++;return true;};
 let frontier=[{nodes:[createFreeDurationPlacement(task.startModelName,startMode,task.startCell,0)],length:lengths.get(startMode.id)}];
 const routes=new Map(),layers=[],trace=[];
 for(let depth=1;depth<maxLength&&frontier.length;depth++){
  const next=[];let completed=0,blockedByBoundary=0,blockedByOccupancy=0;
  for(const parent of frontier){
   const last=parent.nodes.at(-1),dir=last.mode.outputDir;
   const [dc,dr]=[[1,0],[0,1],[-1,0],[0,-1]][dir];
   const col=last.col+dc,row=last.row+dr;
   if(col<0||row<0||col>=task.workspace.gridCols||row>=task.workspace.gridRows)blockedByBoundary++;
   else if(parent.nodes.some(n=>n.col===col&&n.row===row&&n.layer===last.layer))blockedByOccupancy++;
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
  for(const child of next)child.key=prefixHash(child.nodes);
  next.sort((a,b)=>b.length-a.length||a.key.localeCompare(b.key));
  const remaining=maxLength-depth-1,widthCap=remaining?Math.max(1,Math.min(beamWidth,Math.floor((budget-charged)/(remaining*cost)))):beamWidth;
  const kept=selectFrontier(next,widthCap,policy);
  layers.push({depth:depth+1,generated:next.length,kept:kept.length,completed,charged,widthCap});
  trace.push({depth:depth+1,parents:frontier.length,blockedByBoundary,blockedByOccupancy,generated:next.length,
   generatedSpatialShapes:new Set(next.map(n=>spatialKey(n.nodes))).size,keptCount:kept.length,keptSpatialShapes:new Set(kept.map(n=>spatialKey(n.nodes))).size,
   keptTurnCounts:[...new Set(kept.map(n=>turns(n.nodes)))].sort((a,b)=>a-b),
   kept:kept.map(n=>compact(n.nodes)),generatedPrefixHashes:next.map(n=>prefixHash(compact(n.nodes)))});
  frontier=kept;if(budgetHit)break;
 }
 const ranked=[...routes.values()].sort((a,b)=>b.idealDurationSeconds-a.idealDurationSeconds||a.candidateId.localeCompare(b.candidateId));
 const result={routes:ranked.slice(0,12),charged,completeCount:routes.size,layers,testedLengths:[...new Set(ranked.map(r=>r.nodes.length))].sort((a,b)=>a-b),
  budgetStatus:budgetHit?'search-budget-exceeded':ranked.length?'complete-candidates-found':'beam-exhausted-no-route'};
 if(policy==='baseline')assert.deepEqual(projection(result),projection(searchInventoryAuto(config)),'instrumented baseline must reproduce original P88');
 return {policy,input,result,trace,formalTrainingEligible:false,gnnUsed:false,rapierUsed:false};
}

export function firstWitnessLoss(baseline,witness,geometryOnly=false){
 const nodes=restore(witness.nodes),fullTask=witness.routeTask;validateMultiPrefix(fullTask,nodes);
 for(let depth=2;depth<nodes.length;depth++){
  const layer=baseline.trace.find(l=>l.depth===depth),prefix=nodes.slice(0,depth),hash=prefixHash(compact(prefix)),key=spatialKey(prefix);
  if(!layer)return {depth,reason:'search-ended-before-prefix'};
  const exactRetained=layer.kept.some(p=>prefixHash(p)===hash),shapeRetained=layer.kept.some(p=>spatialKey(restore(p))===key);
  if(geometryOnly?!shapeRetained:!exactRetained)return {depth,reason:layer.generatedPrefixHashes.includes(hash)?'legal-prefix-pruned':'prefix-not-generated',
   sameGeometryRetained:shapeRetained,witnessPrefix:compact(prefix),keptSpatialShapes:layer.keptSpatialShapes,generatedSpatialShapes:layer.generatedSpatialShapes,
   prefixTurnCount:turns(prefix),keptTurnCounts:layer.keptTurnCounts};
 }
 return null;
}
