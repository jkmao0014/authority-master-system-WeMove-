import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,existsSync,copyFileSync} from 'node:fs';
import {resolve,basename} from 'node:path';
import {Worker} from 'node:worker_threads';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory=resolve('output/single-layer-actions/v1'),file=resolve(directory,'failure-clock-report.json');
const read=path=>JSON.parse(readFileSync(path));
let report=existsSync(file)?read(file):{completed:false,jobs:[]};
for(const source of ['scripts/check_action_failure_clocks.mjs','scripts/lib/single-layer-action-failure-clock-worker.mjs'])copyFileSync(source,resolve(directory,'source',basename(source)));
const processed=new Set(report.jobs.map(job=>job.id)),assigned=new Set();
function current(){try{return read(resolve(directory,'report.json'));}catch(error){if(error instanceof SyntaxError)return null;throw error;}}
const workerCount=Number(process.env.ACTION_FAILURE_CLOCK_WORKERS??3);assert(Number.isInteger(workerCount)&&workerCount>=1&&workerCount<=6);
report.executionSessions??=[];report.executionSessions.push({started:new Date().toISOString(),workers:workerCount,
    previouslyCompleted:report.jobs.length,runnerSHA256:sha(readFileSync('scripts/check_action_failure_clocks.mjs'))});
const workers=Array.from({length:workerCount},()=>new Worker(new URL('./lib/single-layer-action-failure-clock-worker.mjs',import.meta.url)));
try{
    await Promise.all(workers.map(worker=>new Promise((done,reject)=>{
        async function dispatch(){
            while(true){
                const main=current();
                if(main){
                    report.configKey??=main.configKey;assert.equal(report.configKey,main.configKey);
                    const job=main.jobs.find(job=>job.status==='checked'&&job.label.status==='failure'&&!processed.has(job.id)&&!assigned.has(job.id));
                    if(job){assigned.add(job.id);worker.postMessage({id:job.id,file:job.file});return;}
                    if(main.completed){done();return;}
                }
                await new Promise(resolve=>setTimeout(resolve,750));
            }
        }
        worker.on('error',reject);worker.on('message',response=>{
            if(response.error){reject(Error(response.error));return;}
            processed.add(response.id);report.jobs.push(response);report.updated=new Date().toISOString();
            writeFileSync(file,JSON.stringify(report,null,2)+'\n');
            console.log(JSON.stringify({checkedFailures:report.jobs.length,stableFailures:report.jobs.filter(job=>job.failureQualification.passed).length}));
            dispatch().catch(reject);
        });dispatch().catch(reject);
    })));
    const main=current();assert(main.completed);assert(main.jobs.filter(job=>job.label.status==='failure').every(job=>processed.has(job.id)));
    for(const [path,hash] of Object.entries(main.config.physicsPins))assert.equal(sha(readFileSync(path)),hash);
    report.completed=true;report.finished=new Date().toISOString();writeFileSync(file,JSON.stringify(report,null,2)+'\n');
    console.log(JSON.stringify({completed:true,checkedFailures:report.jobs.length,stableFailures:report.jobs.filter(job=>job.failureQualification.passed).length}));
}finally{for(const worker of workers)await worker.terminate();}
