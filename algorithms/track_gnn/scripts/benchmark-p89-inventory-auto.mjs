import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {benchmarkTasks,runOnce,checkResult,summarize,SOURCES,digest} from './lib/p89-auto-benchmark.mjs';
const DIR='output/p89-inventory-auto-benchmark-v1/',budgets=[1000,5000,20000],repetitions=3;
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const exists=async name=>{try{return await readFile(DIR+name,'utf8');}catch(e){if(e.code==='ENOENT')return null;throw e;}};
const save=async(name,value)=>writeFile(DIR+name,JSON.stringify(value,null,2)+'\n',{flag:'wx'});
const sources=Object.fromEntries(await Promise.all(SOURCES.map(async path=>[path,sha(await readFile(path))])));
const tasks=benchmarkTasks(),protocol={version:'p89-auto-benchmark-v1',tasks,budgets,repetitions,sources,
 order:'task order then ascending budget then three consecutive timed repeats; no warmup; timing descriptive only',
 formalTrainingEligible:false,gnnUsed:false,rapierUsed:false};
if(process.argv.includes('--verify')){
 const manifest=JSON.parse(await readFile(DIR+'manifest.json','utf8'));
 for(const [name,hash] of Object.entries(manifest.files))if(sha(await readFile(DIR+name))!==hash)throw Error('output-hash-mismatch:'+name);
 if(JSON.stringify(JSON.parse(await readFile(DIR+'protocol.json','utf8')))!==JSON.stringify(protocol))throw Error('protocol-or-source-mismatch');
 const report=JSON.parse(await readFile(DIR+'report.json','utf8'));
 for(const row of report.rows){const r=JSON.parse(await readFile(DIR+`checkpoints/${row.taskId}-b${row.budget}.json`,'utf8'));checkResult({...tasks.find(t=>t.taskId===r.taskId).input,budget:r.budget},r.result);if(digest(r.result)!==r.resultHash)throw Error('checkpoint-result-hash');}
 console.log(JSON.stringify({verified:true,logicalRuns:report.logicalRuns,executions:report.actualSearchExecutions}));
}else if(process.argv.includes('--run')){
 await mkdir(DIR+'checkpoints',{recursive:true});
 const old=await exists('protocol.json');if(old){if(JSON.stringify(JSON.parse(old))!==JSON.stringify(protocol))throw Error('resume-context-mismatch');}else await save('protocol.json',protocol);
 if(await exists('manifest.json'))throw Error('Completed batch exists; use --verify, never overwrite');
 const records=[];
 for(const task of tasks)for(const budget of budgets){
  const name=`checkpoints/${task.taskId}-b${budget}.json`,prior=await exists(name);let record;
  if(prior){record=JSON.parse(prior);if(record.contextHash!==digest({protocol,task,budget})||record.timings.length!==repetitions||record.resultHash!==digest(record.result)||record.timings.some(n=>!Number.isFinite(n)||n<0))throw Error('checkpoint-context-or-result-mismatch');checkResult({...task.input,budget},record.result);}
  else{
   const runs=[];for(let i=0;i<repetitions;i++)runs.push(runOnce(task,budget));
   if(runs.some(r=>r.resultHash!==runs[0].resultHash))throw Error('nondeterministic-result:'+task.taskId);
   record={taskId:task.taskId,profile:task.profile,inventoryTotal:task.inventoryTotal,budget,contextHash:digest({protocol,task,budget}),resultHash:runs[0].resultHash,result:runs[0].result,timings:runs.map(r=>r.milliseconds),formalTrainingEligible:false};await save(name,record);
  }
  records.push(record);console.log(`${records.length}/36 ${task.taskId} budget=${budget} blocks=${record.result.bestUsedBlocks??'none'} seconds=${record.result.routes[0]?.idealDurationSeconds??'none'}${prior?' reused':''}`);
 }
 const report=summarize(records,budgets);await save('report.json',report);
 const files={};for(const name of ['protocol.json','report.json',...records.map(r=>`checkpoints/${r.taskId}-b${r.budget}.json`)])files[name]=sha(await readFile(DIR+name));
 await save('manifest.json',{version:protocol.version,files,formalTrainingEligible:false});
 console.log(JSON.stringify(report.byBudget,null,2));
}else console.log('node scripts/benchmark-p89-inventory-auto.mjs --run | --verify');
