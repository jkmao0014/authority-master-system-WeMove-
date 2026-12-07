import {readFile,writeFile,mkdir,access,realpath} from 'node:fs/promises';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {initialPrefix,expandPrefix,serializePrefixNode} from '../assets/vendor/motion-design/IdealPrefixFeasibility.js';
import {buildIdealTrackPath} from '../assets/vendor/motion-design/IdealTrackPath.js';
const sha=v=>createHash('sha256').update(v).digest('hex');
export function prefixLineage(nodes){
 const o=nodes[0],transforms=[(x,z)=>[x,z],(x,z)=>[-z,x],(x,z)=>[-x,-z],(x,z)=>[z,-x],(x,z)=>[-x,z],(x,z)=>[x,-z],(x,z)=>[z,x],(x,z)=>[-z,-x]];
 return sha(transforms.map(f=>JSON.stringify(nodes.map(n=>[n.ability,...f(n.col-o.col,n.row-o.row),n.layer-o.layer]))).sort()[0]);
}
export function quarantine(rows){
 const owners=new Map();for(const r of rows){if(!owners.has(r.prefixLineageId))owners.set(r.prefixLineageId,new Set());owners.get(r.prefixLineageId).add(r.split);}
 return rows.map(r=>({...r,supervisedEligible:owners.get(r.prefixLineageId).size===1,quarantineReason:owners.get(r.prefixLineageId).size>1?'cross-split-prefix-lineage':null}));
}
export function labelSubtree(task,prefix,budget){
 let charged=0,hit=false,best=null,witness=null,count=0;const stack=[prefix];
 while(stack.length){const seq=stack.pop();if(seq.length===task.targetRouteLength&&seq.at(-1).modelName==='MK.glb'){
  const path=buildIdealTrackPath({functionalSequence:seq});if(path.status!=='available'||path.failures.length)throw new Error('invalid-witness');
  count++;if(best===null||path.totalLengthCells>best){best=path.totalLengthCells;witness=seq.map(serializePrefixNode);}continue;
 }
 const children=expandPrefix(task,seq,()=>{if(charged>=budget){hit=true;return false;}charged++;return true;});if(hit)break;stack.push(...children.reverse());}
 const length=buildIdealTrackPath({functionalSequence:prefix});if(length.failures.some(f=>f.reason!=='unique-terminal-mk-required'))throw new Error('invalid-prefix');
 return {completionLabel:best!==null?1:hit?null:0,completionMask:best!==null||!hit,lengthLabelMask:!hit&&best!==null,bestObservedTotalLengthCells:best,bestObservedRemainingLengthCells:best===null?null:Math.max(0,best-length.totalLengthCells),prefixLengthCells:length.totalLengthCells,labelStatus:hit?'observed-lower-bound-or-unknown':best===null?'infeasible-exhaustive':'exact-conditional-subtree',exhausted:!hit,nodesExpanded:charged,completionCount:count,witness};
}
export function sampleTaskPrefixes(task){
 const stack=[initialPrefix(task)],buckets=new Map();let charged=0,hit=false;
 while(stack.length){const seq=stack.pop();if(seq.length>=2&&seq.at(-1).modelName!=='MK.glb'){if(!buckets.has(seq.length))buckets.set(seq.length,[]);buckets.get(seq.length).push(seq);}
 const children=expandPrefix(task,seq,()=>{if(charged>=10000){hit=true;return false;}charged++;return true;});if(hit)break;stack.push(...children.reverse());}
 const chosen=[];let k=0;while(chosen.length<100){let added=false;for(const depth of [...buckets.keys()].sort((a,b)=>a-b)){const seq=buckets.get(depth)[k];if(seq){chosen.push(seq);added=true;if(chosen.length===100)break;}}if(!added)break;k++;}
 return {chosen,charged,hit};
}
async function main(){
 const root=resolve(import.meta.dirname,'..'),src=resolve(root,'ml/data/phase6-ideal-length-tasks/v2'),out=resolve(root,'ml/data/phase6-ideal-length-pilot/v1');
 try{await access(resolve(out,'manifest.json'));throw new Error('pilot-output-exists');}catch(e){if(e.code!=='ENOENT')throw e;}
 const manifest=JSON.parse(await readFile(resolve(src,'manifest.json'),'utf8'));for(const [f,h] of Object.entries(manifest.files))if(sha(await readFile(resolve(src,f)))!==h)throw new Error('task-hash-mismatch');
 const p=JSON.parse(await readFile(resolve(src,'protocol.json'),'utf8'));
 const selected=[p.tasks.find(t=>t.split==='train'&&t.targetRouteLength===10),p.tasks.find(t=>t.split==='train'&&t.targetRouteLength===12),p.tasks.find(t=>t.split==='validation'&&t.targetRouteLength===11)];
 const rows=[],sampling=[];
 for(const task of selected){
  const stack=[initialPrefix(task)],buckets=new Map();let charged=0,hit=false;
  while(stack.length){const seq=stack.pop();if(seq.length>=2&&seq.at(-1).modelName!=='MK.glb'){if(!buckets.has(seq.length))buckets.set(seq.length,[]);buckets.get(seq.length).push(seq);}
   const children=expandPrefix(task,seq,()=>{if(charged>=10000){hit=true;return false;}charged++;return true;});if(hit)break;stack.push(...children.reverse());
  }
  const chosen=[];let k=0;while(chosen.length<100){let added=false;for(const depth of [...buckets.keys()].sort((a,b)=>a-b)){const seq=buckets.get(depth)[k];if(seq){chosen.push(seq);added=true;if(chosen.length===100)break;}}if(!added)break;k++;}
  sampling.push({taskId:task.taskId,chargedNodes:charged,budgetHit:hit,prefixCount:chosen.length});
  for(const seq of chosen){const nodes=seq.map(serializePrefixNode);rows.push({sampleId:sha(JSON.stringify({taskId:task.taskId,nodes})),taskId:task.taskId,taskFamilyId:task.taskFamilyId,split:task.split,nodes,prefixLineageId:prefixLineage(nodes),inventory:task.inventory,workspace:task.workspace,targetRouteLength:task.targetRouteLength,...labelSubtree(task,seq,2000),labelSource:'verified-static-port-DFS',formalTrainingEligible:false});}
  console.log(`completed ${task.taskId}: ${chosen.length} prefixes`);
 }
 const audited=quarantine(rows),report={tasks:selected.length,samples:rows.length,exactLengthLabels:rows.filter(r=>r.lengthLabelMask).length,provenInfeasible:rows.filter(r=>r.completionLabel===0).length,budgetLimited:rows.filter(r=>!r.exhausted).length,quarantined:audited.filter(r=>!r.supervisedEligible).length,qualifiedBySplit:Object.fromEntries(['train','validation'].map(s=>[s,{samples:audited.filter(r=>r.split===s&&r.supervisedEligible).length,exact:audited.filter(r=>r.split===s&&r.supervisedEligible&&r.lengthLabelMask).length}])),testLabelsGenerated:0,trainingReady:false,formalTrainingEligible:false};
 await mkdir(out,{recursive:true});const files={'protocol.json':{sourceManifestSha256:sha(await readFile(resolve(src,'manifest.json'))),selectedTasks:selected,samplingPolicy:'DFS-pool-10000-charged-nodes-depth-round-robin-before-labels',sampling,maxPrefixesPerTask:100,maxProofNodesPerPrefix:2000,testOpened:false},'samples.jsonl':audited.map(r=>JSON.stringify(r)).join('\n')+'\n','quality-report.json':report};
 for(const [f,v] of Object.entries(files))await writeFile(resolve(out,f),typeof v==='string'?v:JSON.stringify(v,null,2)+'\n');
 const hashes=Object.fromEntries(await Promise.all(Object.keys(files).map(async f=>[f,sha(await readFile(resolve(out,f)))])));
 await writeFile(resolve(out,'manifest.json'),JSON.stringify({scriptSha256:sha(await readFile(new URL(import.meta.url))),files:hashes},null,2)+'\n');console.log(JSON.stringify(report,null,2));
}
if(process.argv[1]&&await realpath(process.argv[1])===await realpath(import.meta.filename))await main();
