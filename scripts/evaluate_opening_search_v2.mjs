import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {spawn} from 'node:child_process';
import {Worker} from 'node:worker_threads';
import {searchOpeningAware,VERSION} from './lib/single-layer-opening-search-v2.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {installBoundedPlanningCache} from './lib/bounded-planning-cache.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file)),base=resolve('output/single-layer-retrain/v1');
const directory=resolve('output/opening-search-v2/v1');mkdirSync(resolve(directory,'records'),{recursive:true});
const training=read(resolve(base,'model/protocol.json')),old=read(resolve(base,'planning-v2/report.json'));
const model=resolve(base,'model'),seeds=[20261110,2026112001,2026112002];
const protocol={version:VERSION,kit:1,seeds,expansions:256,beamForLaterCounts:4,candidateCap:6,
    inputs:seeds.map(seed=>({...old.protocol.perKitInputs[0],seed})),model,
    modelManifestPin:sha(readFileSync(resolve(model,'review-manifest.json'))),physicsPins:training.spec.physicsPins,
    runtimePin:training.spec.runtimePin,sourcePins:Object.fromEntries(['scripts/evaluate_opening_search_v2.mjs',
        'scripts/lib/single-layer-opening-search-v2.mjs','scripts/lib/opening-exploration-frontier.mjs',
        'scripts/lib/single-layer-guided-search.mjs','scripts/lib/single-layer-long-sampler.mjs',
        'scripts/lib/single-layer-physics-worker.mjs'].map(file=>[file,sha(readFileSync(file))])),
    fromEmptyScene:true,teacherSeedsUsed:false,trainingLayoutsReadBySearch:false,independentTest:false,
    modelRetrained:false,baselineSameSeed:20261110,baselineBest_s:old.summary.new.cases.find(row=>row.kit===1).bestTime_s,
    manualReference_s:read('output/single-layer-long/v3-coverage/reference-physics/report.json').label.successfulEffectiveMotionTime_s,
    comparison:'Frozen same model/physics. Same256 expansions, later beam4 and six physical candidates. Roots, opening retention and scheduling changed. Only first seed matches the previous seed.'};
const protocolKey=sha(stable(protocol));
for(const [file,hash] of Object.entries(protocol.physicsPins))assert.equal(sha(readFileSync(file)),hash);
const argument=process.argv.find(arg=>arg.startsWith('--seed='));
if(argument){
    const seed=Number(argument.slice(7)),input=protocol.inputs.find(row=>row.seed===seed);assert(input);
    installBoundedPlanningCache();const stderr=[],scorer=await offlineScorer(model,undefined,text=>stderr.push(text));
    try{
        const result=await searchOpeningAware(input,{score:scorer.score,progress:event=>console.log(JSON.stringify({seed,...event}))});
        const evidence=result.evidence.map(row=>({rootModeId:row.rootModeId,rootState:row.rootState,counts:row.counts,events:row.events,
            frontier:row.frontier,candidates:row.candidates.map(c=>({key:c.key,physicalKey:c.physicalKey,prediction:c.prediction}))}));
        writeFileSync(resolve(directory,'evidence-'+seed+'.json.gz'),gzipSync(JSON.stringify(evidence)));
        const value={seed,input,protocolKey,diagnostics:result.diagnostics,candidates:result.entries.map(c=>({key:c.key,
            bodies:c.functionalEntities,prediction:c.prediction,static:{geometryFamily:'rendered-pose3d',plan:c.candidate.plan,scheme:c.candidate.scheme}}))};
        writeFileSync(resolve(directory,'design-'+seed+'.json'),JSON.stringify(value,null,2)+'\n');
    }finally{scorer.close();writeFileSync(resolve(directory,'scorer-'+seed+'.log'),stderr.join(''));}
}else{
    const file=resolve(directory,'report.json'),report=existsSync(file)?read(file):{protocol,protocolKey,completed:false,cases:[],jobs:[]};
    assert.equal(report.protocolKey,protocolKey);
    const save=()=>writeFileSync(file,JSON.stringify(report,null,2)+'\n');save();
    const children=[];
    try{
        await Promise.all(seeds.map(async seed=>{
            const designFile=resolve(directory,'design-'+seed+'.json');
            if(!existsSync(designFile)){
                const child=spawn(process.execPath,['scripts/evaluate_opening_search_v2.mjs','--seed='+seed],{windowsHide:true,stdio:['ignore','pipe','pipe']});
                children.push(child);const errors=[];child.stdout.on('data',data=>process.stdout.write(data));child.stderr.on('data',data=>errors.push(data));
                const code=await new Promise((yes,no)=>{child.once('error',no);child.once('close',yes);});
                writeFileSync(resolve(directory,'search-'+seed+'.log'),Buffer.concat(errors));assert.equal(code,0,Buffer.concat(errors).toString());
            }
            const design=read(designFile);assert.equal(design.protocolKey,protocolKey);
            if(!report.cases.some(row=>row.seed===seed))report.cases.push(design);save();
        }));
    }catch(error){for(const child of children)if(child.exitCode==null)child.kill();throw error;}
    const byKey=new Map(report.jobs.map(job=>[job.simulationKey,job.id]));
    for(const row of report.cases)for(const candidate of row.candidates){
        const key=sha(stable(candidate.static));let id=byKey.get(key);
        if(id==null){id=report.jobs.length;byKey.set(key,id);report.jobs.push({id,simulationKey:key,
            entry:{candidateId:'opening-search-'+key.slice(0,24),static:candidate.static},status:'pending',file:resolve(directory,'records',key+'.json.gz')});}
        candidate.jobId=id;
    }save();
    const queue=report.jobs.filter(job=>job.status==='pending'),workers=Array.from({length:3},()=>new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)));
    try{await Promise.all(workers.map(worker=>new Promise((done,fail)=>{
        const dispatch=()=>{const job=queue.shift();if(!job){done();return;}worker.postMessage({...job,physicsPins:protocol.physicsPins,existingFile:existsSync(job.file)?job.file:undefined});};
        worker.on('error',fail);worker.on('message',value=>{if(value.error){fail(Error(value.error));return;}
            Object.assign(report.jobs[value.id],value,{status:'checked'});save();console.log(JSON.stringify({phase:'physics',id:value.id,qualified:value.qualification?.passed??false}));dispatch();});dispatch();
    })));}finally{for(const worker of workers)await worker.terminate();}
    report.results=report.cases.sort((a,b)=>a.seed-b.seed).map(row=>{
        const passed=row.candidates.filter(c=>report.jobs[c.jobId].qualification?.passed)
            .sort((a,b)=>report.jobs[b.jobId].label.successfulEffectiveMotionTime_s-report.jobs[a.jobId].label.successfulEffectiveMotionTime_s);
        const best=passed[0]??null;return {seed:row.seed,expanded:row.diagnostics.expanded,roots:row.diagnostics.rootCount,
            deepRoots:row.diagnostics.deepProbedRootCount,qualified:passed.length,
            bestTime_s:best?report.jobs[best.jobId].label.successfulEffectiveMotionTime_s:null,bestBodies:best?.bodies??null,
            bestJobId:best?.jobId??null,exceedsManual:!!best&&report.jobs[best.jobId].label.successfulEffectiveMotionTime_s>protocol.manualReference_s};});
    for(const [source,hash] of Object.entries({...protocol.sourcePins,...protocol.physicsPins}))assert.equal(sha(readFileSync(source)),hash);
    assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),protocol.runtimePin);
    report.completed=true;save();console.log(JSON.stringify({completed:true,results:report.results}));
}
