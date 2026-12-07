// Frozen matched development comparison. No model training or platform promotion.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,existsSync,renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {fork} from 'node:child_process';
import {Worker} from 'node:worker_threads';
import {searchGroundGuided} from './lib/single-layer-guided-search.mjs';
import {openingRootContext,searchOpeningAware} from './lib/single-layer-opening-search-v2.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {installBoundedPlanningCache} from './lib/bounded-planning-cache.mjs';
import {summarizePaired,ARMS} from './lib/paired-search-metrics.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {validatePose3dInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory=resolve('output/search-rule-comparison/v1'),protocolFile=resolve(directory,'protocol.json');
const read=file=>JSON.parse(readFileSync(file));
function write(file,value){const temp=file+'.tmp';writeFileSync(temp,JSON.stringify(value,null,2)+'\n');renameSync(temp,file);}
function caseFolder(kit,seed){return resolve(directory,'kit-'+String(kit).padStart(2,'0'),'seed-'+seed);}
function designPath(kit,seed,arm){return resolve(caseFolder(kit,seed),arm+'.json');}
function checkPins(entries){for(const [file,expected] of Object.entries(entries))assert.equal(sha(readFileSync(file)),expected,'Changed file: '+file);}
const childArg=process.argv.find(arg=>arg.startsWith('--case='));
if(childArg){
    const [kit,seed]=childArg.slice(7).split(':').map(Number),protocol=read(protocolFile),protocolKey=sha(stable(protocol));
    const spec=protocol.cases.find(row=>row.kit===kit&&row.seed===seed);assert(spec);checkPins(protocol.sourcePins);
    installBoundedPlanningCache();const context=openingRootContext(spec.input);let sequence=0;
    const pending=new Map();process.on('message',message=>{
        if(message.kind!=='scores')return;const request=pending.get(message.id);assert(request);pending.delete(message.id);
        clearTimeout(request.timer);if(message.error)request.reject(Error(message.error));else request.resolve(message.results);
    });
    const score=items=>new Promise((yes,no)=>{const id=++sequence;
        const timer=setTimeout(()=>{pending.delete(id);no(Error('Shared frozen scorer response timed out'));},180000);
        pending.set(id,{resolve:yes,reject:no,timer});process.send({kind:'score',id,items});});
    const order=(kit+protocol.seeds.indexOf(seed))%2?ARMS:[...ARMS].reverse();
    for(const arm of order){const file=designPath(kit,seed,arm);if(existsSync(file))continue;
        let last=0;const begin=performance.now();
        const options={context,score,progress:event=>{if(event.expanded-last>=64){last=event.expanded;
            console.log(JSON.stringify({phase:'search',kit,seed,arm,expanded:event.expanded}));}}};
        const result=arm==='oldRules'?await searchGroundGuided(spec.input,options):await searchOpeningAware(spec.input,options);
        const value={protocolKey,kit,seed,arm,input:spec.input,diagnostics:result.diagnostics,
            wallTime_s:(performance.now()-begin)/1000,reused:false,candidates:result.entries.map(row=>({key:row.key,
                bodies:row.functionalEntities,prediction:row.prediction,
                static:{geometryFamily:'rendered-pose3d',plan:row.candidate.plan,scheme:row.candidate.scheme}}))};
        write(file,value);process.send({kind:'arm-complete',file});
        console.log(JSON.stringify({phase:'search-complete',kit,seed,arm,candidates:value.candidates.length}));
    }
    assert.equal(pending.size,0);process.disconnect();
}else{
    mkdirSync(resolve(directory,'records'),{recursive:true});
    const base=resolve('output/single-layer-retrain/v1'),model=resolve(base,'model');
    const oldFile=resolve(base,'planning-v2/report.json'),newFile=resolve('output/opening-search-v2/v1/report.json');
    const previousOld=read(oldFile),previousNew=read(newFile),training=read(resolve(model,'protocol.json'));
    assert(previousOld.completed&&previousNew.completed);
    const modelManifestPin=sha(readFileSync(resolve(model,'review-manifest.json')));
    assert.equal(previousOld.protocol.modelManifestPins.new,modelManifestPin);assert.equal(previousNew.protocol.modelManifestPin,modelManifestPin);
    checkPins(previousOld.protocol.sourcePins);checkPins(previousNew.protocol.sourcePins);
    checkPins(training.sourcePins);checkPins(training.dataPins);checkPins(training.spec.physicsPins);
    const modelFiles=read(resolve(model,'review-manifest.json')).files;
    checkPins(Object.fromEntries(Object.entries(modelFiles).map(([file,pin])=>[resolve(model,file),pin])));
    assert.deepEqual(previousOld.protocol.physicsPins,previousNew.protocol.physicsPins);
    const seeds=[20261110,2026112001,2026112002],cases=[];
    for(let kit=1;kit<=12;kit++)for(const seed of seeds)cases.push({kit,seed,input:{...previousOld.protocol.perKitInputs[kit-1],seed}});
    const sourceFiles=['scripts/compare_search_rules_12kits.mjs','scripts/lib/paired-search-metrics.mjs',
        'scripts/lib/single-layer-guided-search.mjs','scripts/lib/single-layer-opening-search-v2.mjs',
        'scripts/lib/opening-exploration-frontier.mjs','scripts/lib/single-layer-long-sampler.mjs',
        'scripts/lib/bounded-planning-cache.mjs','scripts/lib/gnn-offline-scorer.mjs','scripts/lib/single-layer-physics-worker.mjs',
        'scripts/lib/single-layer-clock-check.mjs','algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs',
        'algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs',
        'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v1.mjs'];
    const protocol={version:'matched-search-rules-12kits-3seeds-v1',arms:ARMS,model,modelManifestPin,seeds,cases,
        layers:1,expansionBudgetPerArm:256,laterBeamPerCount:4,physicalCandidatesPerArm:6,
        searchProcesses:6,physicsWorkers:2,sharedScorer:true,sourcePins:Object.fromEntries(sourceFiles.map(file=>[file,sha(readFileSync(file))])),
        modelFiles,physicsPins:training.spec.physicsPins,runtimePin:training.spec.runtimePin,
        reusedSources:{[oldFile]:sha(readFileSync(oldFile)),[newFile]:sha(readFileSync(newFile))},
        qualification:{clocks:[1920,3840,7680],maximumRelativeSpread:.05,robustTimeMargin_s:.02},
        fromEmptyScene:true,teacherRoutesUsed:false,modelRetrained:false,platformChanged:false,independentTest:false,
        ordering:'Within a pair: odd kit+seed-index old/new, even new/old. Exact static caches may be shared.',
        comparisons:'Same frozen three-member GNN ensemble and inventory/seed/physics. Only the previously frozen search-rule package differs.',
        timing:'Descriptive only. Shared scorer, cache reuse and parallel scheduling prevent a controlled latency comparison.',
        limits:'Known development inventories and three predeclared seeds. No global optimum, exhaustive coverage or new-inventory generalization claim.'};
    if(existsSync(protocolFile))assert.deepEqual(read(protocolFile),protocol);else write(protocolFile,protocol);
    const protocolKey=sha(stable(protocol));
    // Import only complete, exact-condition arm results. Never use old-checkpoint arms.
    let reused=0;
    function importArm(spec,arm,value,sourceJobs,sourceFile,sourceArm){
        const file=designPath(spec.kit,spec.seed,arm);if(existsSync(file))return;
        assert.deepEqual(value.input,spec.input);mkdirSync(caseFolder(spec.kit,spec.seed),{recursive:true});
        const candidates=value.candidates.map(candidate=>{
            const job=sourceJobs[candidate.jobId];assert.equal(job.status,'checked');assert(existsSync(job.file));
            assert.equal(sha(stable(candidate.static)),job.simulationKey);assert(job.productionParity.passed);
            if(job.qualification?.passed)for(const hz of [1920,7680])assert(existsSync(job.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
            return {key:candidate.key,bodies:candidate.bodies??candidate.counts.functionalEntities,prediction:candidate.prediction,
                static:candidate.static,cachedPhysics:{simulationKey:job.simulationKey,file:job.file,label:job.label,
                    quality:job.quality,productionParity:job.productionParity,qualification:job.qualification??null,status:'checked'}};
        });
        write(file,{protocolKey,kit:spec.kit,seed:spec.seed,arm,input:spec.input,diagnostics:value.diagnostics,
            reused:true,cacheOrigin:{sourceFile,sourceArm,sourceSHA256:protocol.reusedSources[sourceFile]},candidates});reused++;
    }
    for(const spec of cases){
        if(spec.seed===20261110){const source=previousOld.cases.find(row=>row.kit===spec.kit);assert(source);
            importArm(spec,'oldRules',{...source.arms.new,input:source.input},previousOld.jobs,oldFile,'new-model/old-search-rules');}
        if(spec.kit===1){const source=previousNew.cases.find(row=>row.seed===spec.seed);assert(source);
            importArm(spec,'newRules',source,previousNew.jobs,newFile,'same-model/new-search-rules');}
    }
    const reportFile=resolve(directory,'report.json');
    const report=existsSync(reportFile)?read(reportFile):{protocolKey,completed:false,started:new Date().toISOString(),
        cases:cases.map(spec=>({...spec,arms:{}})),jobs:[]};assert.equal(report.protocolKey,protocolKey);
    const byKey=new Map(report.jobs.map(job=>[job.simulationKey,job.id])),queue=report.jobs.filter(job=>job.status==='pending').map(job=>job.id);
    function snapshot(){report.updated=new Date().toISOString();report.completedArms=report.cases.reduce((n,row)=>n+Object.keys(row.arms).length,0);
        report.checkedPhysics=report.jobs.filter(job=>job.status==='checked').length;
        report.summary=summarizePaired(report.cases,report.jobs);write(reportFile,report);}
    function adopt(file){
        const value=read(file);assert.equal(value.protocolKey,protocolKey);const row=report.cases.find(row=>row.kit===value.kit&&row.seed===value.seed);assert(row);
        if(row.arms[value.arm])return;assert.deepEqual(row.input,value.input);
        assert.equal(value.diagnostics.expanded,256);assert.equal(value.candidates.length,6);
        for(const candidate of value.candidates){const key=sha(stable(candidate.static));let id=byKey.get(key);
            if(id==null){id=report.jobs.length;byKey.set(key,id);
                const job={id,simulationKey:key,entry:{candidateId:'paired-rules-'+key.slice(0,24),static:candidate.static},
                    status:'pending',file:resolve(directory,'records',key+'.json.gz')};
                if(candidate.cachedPhysics)Object.assign(job,candidate.cachedPhysics,{id,cached:true});else queue.push(id);
                report.jobs.push(job);
            }
            candidate.jobId=id;delete candidate.cachedPhysics;
        }
        row.arms[value.arm]=value;snapshot();
    }
    for(const spec of cases)for(const arm of ARMS){const file=designPath(spec.kit,spec.seed,arm);if(existsSync(file))adopt(file);}
    snapshot();console.log(JSON.stringify({phase:'initialized',totalArms:72,existingArms:report.completedArms,newlyImported:reused,remainingSearches:72-report.completedArms}));
    const stderr=[],scorer=await offlineScorer(model,undefined,text=>stderr.push(text));
    const example=previousOld.cases[0],inventory=validatePose3dInput(example.input).nativeInventory;
    const replay=await scorer.score(example.arms.new.candidates.map(c=>({kind:'route',input:staticRoute(c.static,inventory)})));
    let maxReplayError=0;for(let i=0;i<replay.length;i++)for(const key of ['probability','movingTime_s','score']){
        const expected=example.arms.new.candidates[i].prediction[key],difference=Math.abs(replay[i][key]-expected);
        maxReplayError=Math.max(maxReplayError,difference);assert(difference<=1e-5*Math.max(1,Math.abs(expected)),key+' scorer replay mismatch');}
    report.sharedScorerVerification={passed:true,routeExamples:replay.length,maximumAbsoluteDifference:maxReplayError};snapshot();
    let rejectFatal;const fatal=new Promise((_,reject)=>{rejectFatal=reject;});fatal.catch(()=>{});
    const children=new Set(),slots=Array.from({length:protocol.physicsWorkers},()=>({worker:new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)),busy:false}));
    let searchesDone=false,resolvePhysics;const physicsDone=new Promise(resolve=>{resolvePhysics=resolve;});
    function dispatch(){
        for(const slot of slots)if(!slot.busy){let job;while(queue.length&&!job){const next=report.jobs[queue.shift()];if(next.status==='pending')job=next;}
            if(job){slot.busy=true;slot.worker.postMessage({...job,physicsPins:protocol.physicsPins,existingFile:existsSync(job.file)?job.file:undefined});}}
        if(searchesDone&&!queue.length&&slots.every(slot=>!slot.busy))resolvePhysics();
    }
    for(const slot of slots){slot.worker.on('error',rejectFatal);slot.worker.on('message',value=>{try{
        if(value.error)throw Error(value.error);Object.assign(report.jobs[value.id],value,{status:'checked'});slot.busy=false;snapshot();
        if(report.checkedPhysics%8===0)console.log(JSON.stringify({phase:'physics',checked:report.checkedPhysics,total:report.jobs.length,paired:report.summary.pairedRuns}));dispatch();
    }catch(error){rejectFatal(error);}});}
    const pendingCases=cases.filter(spec=>!ARMS.every(arm=>report.cases.find(row=>row.kit===spec.kit&&row.seed===spec.seed).arms[arm]));
    pendingCases.sort((a,b)=>{
        const n=spec=>ARMS.filter(arm=>!report.cases.find(row=>row.kit===spec.kit&&row.seed===spec.seed).arms[arm]).length;
        return n(a)-n(b)||seeds.indexOf(a.seed)-seeds.indexOf(b.seed)||a.kit-b.kit;});
    let nextCase=0;
    async function runLoop(){while(nextCase<pendingCases.length){const spec=pendingCases[nextCase++];
        const child=fork('scripts/compare_search_rules_12kits.mjs',['--case='+spec.kit+':'+spec.seed],
            {windowsHide:true,stdio:['ignore','pipe','pipe','ipc'],serialization:'advanced'});children.add(child);
        const errors=[];child.stdout.on('data',data=>process.stdout.write(data));child.stderr.on('data',data=>errors.push(data));
        child.on('message',async message=>{
            try{if(message.kind==='score'){
                const results=await scorer.score(message.items);if(child.connected)child.send({kind:'scores',id:message.id,results});
            }else if(message.kind==='arm-complete'){adopt(message.file);dispatch();}}
            catch(error){if(child.connected&&message.kind==='score')child.send({kind:'scores',id:message.id,error:error.stack});rejectFatal(error);}
        });
        const code=await new Promise((yes,no)=>{child.once('error',no);child.once('close',yes);});children.delete(child);
        writeFileSync(resolve(caseFolder(spec.kit,spec.seed),'stderr.log'),Buffer.concat(errors));assert.equal(code,0,Buffer.concat(errors).toString());
        for(const arm of ARMS)adopt(designPath(spec.kit,spec.seed,arm));dispatch();
    }}
    try{
        dispatch();await Promise.race([Promise.all(Array.from({length:protocol.searchProcesses},()=>runLoop())),fatal]);
        searchesDone=true;dispatch();await Promise.race([physicsDone,fatal]);
        snapshot();assert.equal(report.completedArms,72);assert.equal(report.summary.pairedRuns,36);
        checkPins({...protocol.sourcePins,...protocol.physicsPins,...protocol.reusedSources});
        assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),protocol.runtimePin);
        checkPins(Object.fromEntries(Object.entries(modelFiles).map(([file,pin])=>[resolve(model,file),pin])));
        report.completed=true;report.finished=new Date().toISOString();snapshot();console.log(JSON.stringify({completed:true,arms:report.summary.arms,outcomes:report.summary.outcomes}));
    }finally{
        for(const child of children)if(child.exitCode==null)child.kill();
        for(const slot of slots)await slot.worker.terminate();scorer.close();writeFileSync(resolve(directory,'scorer.log'),stderr.join(''));
    }
}
