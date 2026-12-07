import {prefixModes,expandMultiPrefix,validateMultiPrefix,prefixHash,PREFIX_MODELS} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';

export {PREFIX_MODELS};
export async function searchMultiWeb(task,{budget,beamWidth},signal){
 const start=prefixModes['2.glb'].find(m=>m.outputDir===0);
 let frontier=[[createFreeDurationPlacement('2.glb',start,task.startCell,0)]],attempts=0,hit=false;
 const routes=new Map();
 while(frontier.length&&!hit){
  if(signal?.aborted)throw Error('search-cancelled');
  const pool=new Map();
  for(const sequence of frontier){
   for(let length=Math.max(sequence.length+1,task.minRouteLength);length<=task.maxRouteLength;length++){
    // Non-terminal extensions are generated once; each eligible terminal length is checked separately.
    if(length!==sequence.length+1&&length!==task.maxRouteLength)continue;
    const t={...task,routeLength:length};
    const children=expandMultiPrefix(t,sequence,()=>{if(attempts>=budget){hit=true;return false;}attempts++;return true;});
    for(const child of children){
     validateMultiPrefix(t,child);
     const path=buildIdealTrackPath({functionalSequence:child});
     if(path.failures.some(f=>f.reason!=='unique-terminal-mk-required'))continue;
     const nodes=child.map((n,i)=>({modelName:n.modelName,modeId:n.mode.id,col:n.col,row:n.row,layer:n.layer,rotation:n.rotation,sequenceIndex:i}));
     const id=prefixHash(nodes);
     if(child.at(-1).modelName==='MK.glb')routes.set(id,{candidateId:id,nodes,centerlineLength:path.totalLengthCells,geometryStatus:'geometry-verified',rapierStatus:'not-run',gnnStatus:'unsupported-multimodel'});
     else pool.set(id,{child,id,length:path.totalLengthCells});
    }
    if(hit)break;
   }
   if(hit)break;
  }
  frontier=[...pool.values()].sort((a,b)=>b.length-a.length||a.id.localeCompare(b.id)).slice(0,beamWidth).map(v=>v.child);
  await new Promise(resolve=>setTimeout(resolve,0));
 }
 const sorted=[...routes.values()].sort((a,b)=>b.centerlineLength-a.centerlineLength||a.candidateId.localeCompare(b.candidateId));
 return {taskId:task.taskId,method:'multimodel-geometry',attempts,budgetStatus:hit?'budget-exhausted':'frontier-exhausted',routes:sorted,bestCandidate:sorted[0]??null,bestLength:sorted[0]?.centerlineLength??null,executionError:null,formalTrainingEligible:false};
}
