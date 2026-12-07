import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {Worker} from 'node:worker_threads';
import {groundSearchContext,searchGroundGuided,VERSION} from './lib/single-layer-guided-search.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {installBoundedPlanningCache} from './lib/bounded-planning-cache.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file)),root=resolve('output/single-layer-retrain/v1'),directory=resolve(root,'planning-v2');
mkdirSync(resolve(directory,'records'),{recursive:true});
const training=read(resolve(root,'model/protocol.json')),baseline=read('output/gnn-all-actions/v1/report.json');
const models={old:training.oldModelDirectory,new:resolve(root,'model')};
const inputs=baseline.kits.map(row=>({...row.input,minimumLayers:1,maxLayers:1,budget:256,beamWidth:4}));
const protocol={version:VERSION,arms:['old','new'],modelDirectories:models,modelManifestPins:Object.fromEntries(Object.entries(models)
    .map(([arm,folder])=>[arm,sha(readFileSync(resolve(folder,'review-manifest.json')))])),
    perKitInputs:inputs,expansionBudget:256,beamPerFunctionalCount:4,candidatesPerArmAndKit:6,physicsWorkers:3,
    independentSearchProcesses:6,exactGeometryMemoLimitPerModel:50000,armOrder:'Odd kits old/new, even kits new/old; common exact static caches within a kit.',
    sourcePins:Object.fromEntries(['scripts/evaluate_single_layer_retraining.mjs','scripts/lib/single-layer-guided-search.mjs','scripts/lib/bounded-planning-cache.mjs']
        .map(file=>[file,sha(readFileSync(file))])),physicsPins:training.spec.physicsPins,runtimePin:training.spec.runtimePin,
    fromEmptyScene:true,teacherSeedsUsed:false,trainingExamplesUsedForPlanning:false,
    scope:'Matched offline single-layer surface search. Same root portfolio, all legal surface actions, hard geometry/stock checks, depth frontier, total expansions and six-candidate retention for BOTH frozen checkpoints. No extra budget or reference prefix is supplied.',
    inventorySetSeenDuringDevelopment:true,independentTest:false,selection:'Choose longest qualified successful candidate after at most six physical candidates per arm/kit.',
    timing:'Descriptive only; static caches and arm ordering are counterbalanced, not a latency benchmark.'};
const protocolKey=sha(stable(protocol)),workerArg=process.argv.find(arg=>arg.startsWith('--kit='));
for(const [file,hash] of Object.entries(protocol.physicsPins))assert.equal(sha(readFileSync(file)),hash);
if(workerArg){
    const kit=Number(workerArg.slice(6));assert(kit>=1&&kit<=12);const folder=resolve(directory,'kit-'+String(kit).padStart(2,'0'));mkdirSync(folder,{recursive:true});
    installBoundedPlanningCache();const input=inputs[kit-1],context=groundSearchContext(input),arms={};
    for(const arm of kit%2?['old','new']:['new','old']){
        const started=performance.now(),scorer=await offlineScorer(models[arm],()=>{},text=>process.stderr.write(text));
        let result;
        try{result=await searchGroundGuided(input,{context,score:scorer.score,progress:event=>{
            if(event.rounds%16===0)console.log(JSON.stringify({kit,arm,phase:'search',expanded:event.expanded}));
        }});}finally{scorer.close();}
        arms[arm]={diagnostics:result.diagnostics,searchTime_s:(performance.now()-started)/1000,
            candidates:result.entries.map(candidate=>({key:candidate.key,counts:{totalEntities:candidate.totalEntities,functionalEntities:candidate.functionalEntities,
                supportEntities:candidate.supportEntities,routeVisits:candidate.routeVisits,used:candidate.used},prediction:candidate.prediction,
                static:{geometryFamily:'rendered-pose3d',plan:candidate.candidate.plan,scheme:candidate.candidate.scheme}}))};
        console.log(JSON.stringify({kit,arm,phase:'search-complete',candidates:arms[arm].candidates.length,
            counts:arms[arm].candidates.map(row=>row.counts.functionalEntities),elapsed_s:arms[arm].searchTime_s}));
    }
    assert.deepEqual(arms.old.diagnostics.rootModes,arms.new.diagnostics.rootModes);
    writeFileSync(resolve(folder,'design.json'),JSON.stringify({kit,input,protocolKey,arms},null,2)+'\n');
}else{
    let report=existsSync(resolve(directory,'report.json'))?read(resolve(directory,'report.json')):
        {protocol,protocolKey,completed:false,started:new Date().toISOString(),cases:[],jobs:[]};
    assert.equal(report.protocolKey,protocolKey);
    const jobsByKey=new Map(report.jobs.map(job=>[job.simulationKey,job.id])),queue=report.jobs.filter(job=>job.status==='pending').map(job=>job.id);
    const physicsWorkers=Array.from({length:protocol.physicsWorkers},()=>({worker:new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)),busy:false}));
    let searchesDone=false,settle,rejectAll;
    const finished=new Promise((yes,no)=>{settle=yes;rejectAll=no;});
    function summary(){
        const result={};
        for(const arm of protocol.arms){const cases=report.cases.filter(c=>c.arms[arm].candidates.every(row=>report.jobs[row.jobId].status==='checked'));
            const measured=cases.map(c=>{
                const candidates=c.arms[arm].candidates.map(row=>({...row,job:report.jobs[row.jobId]}));
                const passed=candidates.filter(row=>row.job.qualification?.passed);
                const best=passed.toSorted((a,b)=>b.job.label.successfulEffectiveMotionTime_s-a.job.label.successfulEffectiveMotionTime_s)[0]??null;
                return {kit:c.kit,candidates:candidates.length,qualifiedSuccesses:passed.length,longSuccesses:passed.filter(row=>row.counts.functionalEntities>=10).length,
                    bestTime_s:best?.job.label.successfulEffectiveMotionTime_s??null,bestBodies:best?.counts.functionalEntities??null,bestJobId:best?.job.id??null,
                    topPredictedQualified:!!candidates[0]?.job.qualification?.passed};
            });
            result[arm]={kits:measured.length,successfulKits:measured.filter(c=>c.qualifiedSuccesses>0).length,longKits:measured.filter(c=>c.longSuccesses>0).length,
                meanBestTime_s:measured.length?measured.reduce((sum,c)=>sum+(c.bestTime_s??0),0)/measured.length:null,
                maximumSuccessfulBodies:Math.max(0,...measured.map(c=>c.bestBodies??0)),cases:measured};
        }return result;
    }
    function snapshot(){report.updated=new Date().toISOString();report.summary=summary();writeFileSync(resolve(directory,'report.json'),JSON.stringify(report,null,2)+'\n');}
    function dispatch(){
        for(const slot of physicsWorkers)if(!slot.busy&&queue.length){const job=report.jobs[queue.shift()];slot.busy=true;
            slot.worker.postMessage({id:job.id,entry:job.entry,file:job.file,physicsPins:protocol.physicsPins,existingFile:existsSync(job.file)?job.file:undefined});}
        if(searchesDone&&!queue.length&&physicsWorkers.every(slot=>!slot.busy))settle();
    }
    for(const slot of physicsWorkers){slot.worker.on('error',rejectAll);slot.worker.on('message',response=>{
        if(response.error){rejectAll(Error(response.error));return;}
        Object.assign(report.jobs[response.id],response,{status:'checked'});slot.busy=false;snapshot();
        console.log(JSON.stringify({phase:'physics',checked:report.jobs.filter(job=>job.status==='checked').length,total:report.jobs.length,
            success:response.qualification?.passed??false,time_s:response.label.successfulEffectiveMotionTime_s}));dispatch();
    });}
    function register(design){
        assert.equal(design.protocolKey,protocolKey);
        if(report.cases.some(c=>c.kit===design.kit))return;
        for(const arm of protocol.arms)for(const candidate of design.arms[arm].candidates){
            assert(candidate.static.plan.entities.every(e=>e.center_mm[2]===24));
            const simulationKey=sha(stable(candidate.static));let id=jobsByKey.get(simulationKey);
            if(id==null){id=report.jobs.length;jobsByKey.set(simulationKey,id);report.jobs.push({id,simulationKey,
                entry:{candidateId:'planning-probe-'+simulationKey.slice(0,24),static:candidate.static},status:'pending',
                file:resolve(directory,'records',simulationKey+'.json.gz')});queue.push(id);}
            candidate.jobId=id;
        }
        report.cases.push(design);report.cases.sort((a,b)=>a.kit-b.kit);snapshot();dispatch();
    }
    let nextKit=1;
    async function searchLoop(){
        while(nextKit<=12){
            const kit=nextKit++,folder=resolve(directory,'kit-'+String(kit).padStart(2,'0')),file=resolve(folder,'design.json');
            if(existsSync(file)){register(read(file));continue;}
            mkdirSync(folder,{recursive:true});const child=spawn(process.execPath,['scripts/evaluate_single_layer_retraining.mjs','--kit='+kit],
                {windowsHide:true,stdio:['ignore','pipe','pipe']});
            const errors=[];child.stdout.on('data',data=>process.stdout.write(data));child.stderr.on('data',data=>errors.push(data));
            const code=await new Promise((yes,no)=>{child.once('error',no);child.once('close',yes);});
            writeFileSync(resolve(folder,'stderr.log'),Buffer.concat(errors));assert.equal(code,0,Buffer.concat(errors).toString());register(read(file));
        }
    }
    try{
        dispatch();await Promise.all(Array.from({length:protocol.independentSearchProcesses},()=>searchLoop()));searchesDone=true;dispatch();await finished;
        assert.equal(report.cases.length,12);report.completed=true;report.finished=new Date().toISOString();snapshot();
        for(const [file,hash] of Object.entries(protocol.physicsPins))assert.equal(sha(readFileSync(file)),hash);
        assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),protocol.runtimePin);
        console.log(JSON.stringify({completed:true,summary:report.summary}));
    }finally{for(const slot of physicsWorkers)await slot.worker.terminate();}
}
