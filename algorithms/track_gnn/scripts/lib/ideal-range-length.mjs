import {expandPrefix,serializePrefixNode} from '../../assets/vendor/motion-design/IdealPrefixFeasibility.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';

export function expandRange(task,sequence,charge=()=>true){
 if(sequence.at(-1).modelName==='MK.glb'||sequence.length>=task.maxRouteLength)return [];
 const children=[];
 if(sequence.length+1>=task.minRouteLength)children.push(...expandPrefix({...task,targetRouteLength:sequence.length+1},sequence,charge));
 // At max length only MK is permitted; otherwise expand functional modules.
 if(sequence.length+1<task.maxRouteLength)children.push(...expandPrefix({...task,targetRouteLength:task.maxRouteLength},sequence,charge));
 return children;
}
export function sampleRange(task){
 const stack=[task.initial],buckets=new Map();let charged=0,hit=false;
 while(stack.length){const seq=stack.pop();if(seq.at(-1).modelName==='MK.glb')continue;
  if(seq.length>=2){if(!buckets.has(seq.length))buckets.set(seq.length,[]);buckets.get(seq.length).push(seq);}
  const children=expandRange(task,seq,()=>{if(charged>=10000){hit=true;return false;}charged++;return true;});if(hit)break;stack.push(...children.reverse());
 }
 const chosen=[];let index=0;while(chosen.length<100){let added=false;for(const depth of [...buckets.keys()].sort((a,b)=>a-b)){if(buckets.get(depth)[index]){chosen.push(buckets.get(depth)[index]);added=true;if(chosen.length===100)break;}}if(!added)break;index++;}
 return {chosen,charged,hit};
}
export function proveRange(task,prefix,budget=2000){
 const stack=[prefix];let charged=0,hit=false,best=null,witness=null,count=0;const observedLengths=new Set(),routeCounts=new Set();
 while(stack.length){const seq=stack.pop();if(seq.at(-1).modelName==='MK.glb'){
   if(seq.length<task.minRouteLength||seq.length>task.maxRouteLength)throw new Error('range-terminal-invalid');
   const p=buildIdealTrackPath({functionalSequence:seq});if(p.status!=='available'||p.failures.length)throw new Error('range-witness-invalid');count++;observedLengths.add(p.totalLengthCells.toFixed(9));routeCounts.add(seq.length);
   if(best===null||p.totalLengthCells>best){best=p.totalLengthCells;witness=seq.map(serializePrefixNode);}continue;
  }
  const children=expandRange(task,seq,()=>{if(charged>=budget){hit=true;return false;}charged++;return true;});if(hit)break;stack.push(...children.reverse());
 }
 const prefixPath=buildIdealTrackPath({functionalSequence:prefix});if(prefixPath.failures.some(f=>f.reason!=='unique-terminal-mk-required'))throw new Error('range-prefix-invalid');
 return {completionLabel:best!==null?1:hit?null:0,completionMask:best!==null||!hit,lengthLabelMask:best!==null&&!hit,bestObservedTotalLengthCells:best,bestObservedRemainingLengthCells:best===null?null:best-prefixPath.totalLengthCells,prefixLengthCells:prefixPath.totalLengthCells,exhausted:!hit,labelStatus:hit?'observed-lower-bound-or-unknown':best===null?'infeasible-exhaustive':'exact-range-conditional-subtree',nodesExpanded:charged,completionCount:count,observedCompletionLengthValues:[...observedLengths].map(Number).sort((a,b)=>a-b),observedCompletionBlockCounts:[...routeCounts].sort((a,b)=>a-b),witness};
}
