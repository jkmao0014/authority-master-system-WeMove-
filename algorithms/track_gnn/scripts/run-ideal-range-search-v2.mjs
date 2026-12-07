import {readFile,writeFile,mkdir,access,realpath} from 'node:fs/promises';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {sha} from './register-ideal-range-tasks-v2.mjs';
import {initialPrefix,serializePrefixNode} from '../assets/vendor/motion-design/IdealPrefixFeasibility.js';
import {prefixLineage} from './pilot-ideal-length-labels.mjs';
import {expandRange} from './lib/ideal-range-length.mjs';
import {buildIdealTrackPath} from '../assets/vendor/motion-design/IdealTrackPath.js';
const root=resolve(import.meta.dirname,'..'),src=resolve(root,'ml/data/phase6-ideal-range-search-protocol/v2'),out=resolve(root,'ml/data/phase6-ideal-range-search-results/v2');
const json=async p=>JSON.parse(await readFile(p,'utf8'));
export function inferenceRecord(task,sequence){const nodes=sequence.map(serializePrefixNode);return {...task,nodes,sampleId:sha(JSON.stringify({taskId:task.taskId,nodes})),prefixLineageId:prefixLineage(nodes),supervisedEligible:false,quarantineReason:null,completionLabel:null,completionMask:false,lengthLabelMask:false,bestObservedTotalLengthCells:null,bestObservedRemainingLengthCells:null,labelStatus:'inference-unlabeled'};}
export async function search(task,method,p,score){
 const started=performance.now();let frontier=[initialPrefix(task)],attemptedNodes=0,budgetHit=false,modelCalls=0,scoredPrefixes=0,inferenceWallTime=0;const completed=new Map(),layers=[];
 while(frontier.length&&!budgetHit){const candidates=new Map();
  for(const sequence of frontier){const children=expandRange(task,sequence,()=>{if(attemptedNodes>=p.chargedNodeBudget){budgetHit=true;return false;}attemptedNodes++;return true;});
   for(const child of children){const record=inferenceRecord(task,child);
    if(child.at(-1).modelName==='MK.glb'){const path=buildIdealTrackPath({functionalSequence:child});if(path.status!=='available'||path.failures.length)throw new Error('illegal-terminal-path');completed.set(record.sampleId,{candidateId:record.sampleId,nodes:record.nodes,centerlineLength:path.totalLengthCells,geometryStatus:'geometry-verified',rapierStatus:'not-run',formalTrainingEligible:false});}
    else candidates.set(record.sampleId,{sequence:child,record});
   }
   if(budgetHit)break;
  }
  const pool=[...candidates.values()];let predicted=new Map();
  if(method!=='geometry-prefix-length'&&pool.length){
   for(let i=0;i<pool.length;i+=p.inferenceBatchLimit){const records=pool.slice(i,i+p.inferenceBatchLimit).map(x=>x.record);const t=performance.now();const reply=await score(records);inferenceWallTime+=performance.now()-t;modelCalls++;scoredPrefixes+=records.length;
    if(reply.error)throw new Error(reply.error);if(reply.predictions.length!==records.length)throw new Error('inference-count-mismatch');
    reply.predictions.forEach((r,j)=>{if(r.sampleId!==records[j].sampleId||!Number.isFinite(r.predictedTotalLength)||!Number.isFinite(r.completionProbability))throw new Error('invalid-inference-response');predicted.set(r.sampleId,r);});
   }
  }
  for(const item of pool){if(method==='geometry-prefix-length'){const path=buildIdealTrackPath({functionalSequence:item.sequence});if(path.failures.some(f=>f.reason!=='unique-terminal-mk-required'))throw new Error('illegal-prefix');item.score=path.totalLengthCells;}
   else{const r=predicted.get(item.record.sampleId);item.score=method==='gnn-total-length'?r.predictedTotalLength:r.completionProbability*Math.max(0,r.predictedTotalLength);}}
  pool.sort((a,b)=>b.score-a.score||a.record.sampleId.localeCompare(b.record.sampleId));frontier=pool.slice(0,p.beamWidth).map(x=>x.sequence);layers.push({depth:frontier[0]?.length??null,legalNonterminalCandidates:pool.length,kept:frontier.length,attemptedNodes});
 }
 const routes=[...completed.values()].sort((a,b)=>b.centerlineLength-a.centerlineLength||a.candidateId.localeCompare(b.candidateId));
 return {taskId:task.taskId,taskFamilyId:task.taskFamilyId,method,attemptedNodes,budgetStatus:budgetHit?'budget-exhausted':'frontier-exhausted',legalCompleteRouteCount:routes.length,bestDiscoveredCompleteCenterlineLength:routes[0]?.centerlineLength??null,bestCandidate:routes[0]??null,modelCalls,scoredPrefixes,inferenceWallTime,totalWallTime:performance.now()-started,layers,routes,executionError:null,testUsed:false,formalTrainingEligible:false};
}
function worker(){const child=spawn('py',['-u','ml/ideal_range_search_worker.py'],{cwd:root,stdio:['pipe','pipe','pipe']});const waiting=[],buffer=[];let error=null;
 const reader=createInterface({input:child.stdout});reader.on('line',line=>{let value;try{value=JSON.parse(line);}catch(e){error=e;return;}if(waiting.length)waiting.shift().resolve(value);else buffer.push(value);});
 child.stderr.on('data',data=>process.stderr.write(data));child.on('error',e=>{error=e;for(const w of waiting.splice(0))w.reject(e);});child.on('exit',code=>{error=new Error('worker-exited:'+code);for(const w of waiting.splice(0))w.reject(error);});
 const next=()=>buffer.length?Promise.resolve(buffer.shift()):error?Promise.reject(error):new Promise((resolve,reject)=>waiting.push({resolve,reject}));
 return {ready:next(),async score(records){child.stdin.write(JSON.stringify({records})+'\n');return next();},close(){child.stdin.end();}};
}
export async function run(){
 try{await access(out);throw new Error('output-exists');}catch(e){if(e.code!=='ENOENT')throw e;}
 const p=await json(resolve(src,'protocol.json'));for(const [f,h]of Object.entries(p.codeHashes))if(sha(await readFile(resolve(root,f)))!==h)throw new Error('protocol-source-mismatch');
 const models=resolve(root,'ml/data/phase6-ideal-range-gnn/v2');if(sha(await readFile(resolve(models,'manifest.json')))!==p.modelManifestHash||sha(await readFile(resolve(models,p.checkpoint)))!==p.modelHash)throw new Error('model-hash-mismatch');
 await mkdir(out,{recursive:true});const files=['scripts/run-ideal-range-search-v2.mjs','ml/ideal_range_search_worker.py'];
 await writeFile(resolve(out,'execution-registration.json'),JSON.stringify({protocolHash:sha(await readFile(resolve(src,'protocol.json'))),codeHashes:Object.fromEntries(await Promise.all(files.map(async f=>[f,sha(await readFile(resolve(root,f)))]))),time:new Date().toISOString(),testUsed:false},null,2)+'\n');
 const t=performance.now(),w=worker(),ready=await w.ready;const workerStartupWallTime=performance.now()-t;
 if(ready.modelHash!==p.modelHash||ready.normalizationHash!==p.normalizationHash){w.close();throw new Error('worker-context-mismatch');}
 const runs=[];
 try{for(const task of p.tasks)for(const method of p.methods){let result;try{result=await search(task,method,p,r=>w.score(r));}catch(e){result={taskId:task.taskId,taskFamilyId:task.taskFamilyId,method,executionError:String(e),bestDiscoveredCompleteCenterlineLength:null,formalTrainingEligible:false};}
  runs.push(result);await writeFile(resolve(out,`${task.taskId}-${method}.json`),JSON.stringify(result,null,2)+'\n');await writeFile(resolve(out,'progress.json'),JSON.stringify({completedRuns:runs.length,expectedRuns:24})+'\n');console.log(`${runs.length}/24 ${method} length=${result.bestDiscoveredCompleteCenterlineLength} error=${result.executionError}`);
 }}finally{w.close();}
 const summary=Object.fromEntries(p.methods.map(method=>{const a=runs.filter(r=>r.method===method),ok=a.filter(r=>!r.executionError);return [method,{runs:a.length,executionErrors:a.length-ok.length,completeRoutesFound:ok.filter(r=>r.legalCompleteRouteCount>0).length,meanBestLength:ok.filter(r=>r.bestCandidate).reduce((s,r)=>s+r.bestDiscoveredCompleteCenterlineLength,0)/Math.max(1,ok.filter(r=>r.bestCandidate).length),totalAttemptedNodes:ok.reduce((s,r)=>s+r.attemptedNodes,0),totalModelCalls:ok.reduce((s,r)=>s+r.modelCalls,0),inferenceWallTime:ok.reduce((s,r)=>s+r.inferenceWallTime,0),totalWallTime:ok.reduce((s,r)=>s+r.totalWallTime,0)}];}));
 await writeFile(resolve(out,'comparison-report.json'),JSON.stringify({runs:runs.map(({routes,...r})=>r),summary,workerStartupWallTime,scope:'reused-validation-development-search',testUsed:false,trainingPerformed:false,rapierTrials:0,deployed:false,formalTrainingEligible:false},null,2)+'\n');
 const names=['execution-registration.json','progress.json','comparison-report.json',...runs.map(r=>`${r.taskId}-${r.method}.json`)];await writeFile(resolve(out,'manifest.json'),JSON.stringify({files:Object.fromEntries(await Promise.all(names.map(async f=>[f,sha(await readFile(resolve(out,f)))])))},null,2)+'\n');console.log(JSON.stringify(summary,null,2));
}
if(process.argv[1]&&await realpath(process.argv[1])===await realpath(import.meta.filename))await run();
