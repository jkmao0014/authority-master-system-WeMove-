import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,existsSync,copyFileSync} from 'node:fs';
import {resolve,basename} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {Worker} from 'node:worker_threads';
import {createSingleLayerSampler,pathFamily,VERSION,randomSource} from './lib/single-layer-long-sampler.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory=resolve('output/single-layer-long/v2-batch');
const read=file=>JSON.parse(readFileSync(file));
const baseline=read('output/gnn-all-actions/v1/report.json'),pilot=read('output/single-layer-long/v1-pilot/report.json');
const physicsPins=baseline.protocol.physicsPins;
for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
const runtimePin=sha(readFileSync('algorithms/track_gnn/runtime-manifest.json'));
const evidence={};
for(const row of pilot.rows){
    const value=JSON.parse(gunzipSync(readFileSync(row.file)));
    for(const [index,visit] of value.record.observation.visits.entries()){
        if(!visit.entry)continue;
        const declared=value.record.plan.visits[index],body=value.record.plan.entities.find(entity=>entity.id===declared.id);
        const key=body.model+':'+declared.kind+':'+(index<3?'early':'late');
        const item=evidence[key]??={entered:0,passed:0};item.entered++;item.passed+=Number(visit.passed);
    }
}
const samplingWeights=Object.fromEntries(Object.entries(evidence).map(([key,item])=>[key,item.entered<3?1:Math.max(.01,((item.passed+1)/(item.entered+2))**2)]));
const config={version:VERSION,targetQualified:120,maximumWalks:3600,maximumChecked:700,maximumAttemptsPerWalk:128,
    maximumQualifiedPerFamily:3,minimumDistinctVisitedBodies:10,maximumTotalBodies:16,workers:3,
    seedPrefix:'20261119:surface-long-v2',lengthTargets:[10,11,12,13,10,11,12,13,14,15],
    clockFrequencies:[1920,3840,7680],maximumRelativeTimeSpread:.05,samplingWeights,
    empiricalSource:'Frozen first 30 model-free walks; Beta(1,1) local passage rate squared if >=3 entries, lower bound .01; never hard action exclusion.',
    gnnCalls:0,trainingDataWritten:false,physicsPins,runtimePin};
const configKey=sha(stable(config));
mkdirSync(resolve(directory,'records'),{recursive:true});mkdirSync(resolve(directory,'source'),{recursive:true});
for(const file of ['scripts/collect_single_layer_long.mjs','scripts/lib/single-layer-long-sampler.mjs',
    'scripts/lib/single-layer-clock-check.mjs','scripts/lib/single-layer-physics-worker.mjs'])
    copyFileSync(file,resolve(directory,'source',basename(file)));
writeFileSync(resolve(directory,'sampling-evidence.json'),JSON.stringify({evidence,samplingWeights,source:config.empiricalSource},null,2)+'\n');
installExactQueryCache();
const samplers=baseline.kits.map(kit=>createSingleLayerSampler(kit.input,{samplingWeights}));
const manual=read('output/gnn-user-route-audit/v1/declared-plan.json');
const forbiddenFamilies=new Set([pathFamily(manual,samplers[0].inventory)]);
const reference=JSON.parse(gunzipSync(readFileSync('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz')));
const forbiddenPhysical=new Set([physicalKey(staticRoute({plan:manual},samplers[0].inventory)),
    physicalKey(staticRoute(reference.entry.static,samplers[0].inventory)),...pilot.rows.map(row=>row.physicalKey)]);
let report=existsSync(resolve(directory,'report.json'))?read(resolve(directory,'report.json')):
    {configKey,config,started:new Date().toISOString(),completed:false,nextWalk:0,rows:[],duplicates:0,referenceExcluded:0,familyLimited:0,noWitness:0};
assert.equal(report.configKey,configKey,'Resume configuration/source protocol differs');
const workerCount=Number(process.env.SINGLE_LAYER_WORKERS??config.workers);
assert(Number.isInteger(workerCount)&&workerCount>=1&&workerCount<=6);
const previousStats=report.stats??[];
report.executionSessions??=[];
report.executionSessions.push({started:new Date().toISOString(),workers:workerCount,runnerSHA256:sha(readFileSync('scripts/collect_single_layer_long.mjs'))});
const seen=new Set(report.rows.map(row=>row.physicalKey));
let pending=report.rows.filter(row=>row.status==='pending');
const qualified=()=>report.rows.filter(row=>row.qualification?.passed);
function snapshot(){
    report.checked=report.rows.filter(row=>row.status==='checked').length;
    report.defaultPassed=report.rows.filter(row=>row.label?.status==='success').length;
    report.qualified=qualified().length;report.stats=samplers.map((sampler,index)=>Object.fromEntries(
        Object.entries(sampler.stats).map(([key,value])=>[key,value+(previousStats[index]?.[key]??0)])));
    report.updated=new Date().toISOString();
    writeFileSync(resolve(directory,'report.json'),JSON.stringify(report,null,2)+'\n');
}
function nextJob(){
    if(pending.length)return pending.shift();
    while(report.nextWalk<config.maximumWalks && report.rows.length<config.maximumChecked && qualified().length<config.targetQualified){
        const index=report.nextWalk++,kitIndex=index%12,sampler=samplers[kitIndex];
        const random=randomSource(Number.parseInt(sha(config.seedPrefix+':root:'+index).slice(0,8),16));
        const guides=sampler.roots.map((root,i)=>({root,i})).filter(row=>['straight','quarter-arc'].includes(row.root.state.visits[0].kind));
        const pool=random()<.9?guides:sampler.roots.map((root,i)=>({root,i}));
        const grouped=new Map();for(const row of pool){const m=row.root.state.entities[0].model;grouped.set(m,(grouped.get(m)??0)+1);}
        const rootIndex=pool.map(row=>{
            const model=row.root.state.entities[0].model,kind=row.root.state.visits[0].kind;
            const weight=(samplingWeights[model+':'+kind+':early']??1)/grouped.get(model);
            return {...row,order:-Math.log(Math.max(Number.MIN_VALUE,random()))/weight};
        }).sort((a,b)=>a.order-b.order)[0].i;
        const targetBodies=config.lengthTargets[(Math.floor(index/12)+kitIndex)%config.lengthTargets.length];
        const seed=Number.parseInt(sha(config.seedPrefix+':'+index).slice(0,8),16);
        const result=sampler.walk({seed,rootIndex,targetBodies,maximumAttempts:config.maximumAttemptsPerWalk});
        if(!result.candidate){report.noWitness++;continue;}
        if(forbiddenFamilies.has(result.familyKey)||forbiddenPhysical.has(result.physicalKey)){report.referenceExcluded++;continue;}
        if(seen.has(result.physicalKey)){report.duplicates++;continue;}
        if(report.rows.filter(row=>row.familyKey===result.familyKey && (row.status==='pending'||row.qualification?.passed)).length>=config.maximumQualifiedPerFamily){report.familyLimited++;continue;}
        seen.add(result.physicalKey);
        const compatibleKits=samplers.map((s,i)=>Object.entries(result.counts.used).every(([m,n])=>n<=s.inventory[m])?i+1:null).filter(Boolean);
        const entry={candidateId:'surface-long-'+result.physicalKey.slice(0,24),static:{geometryFamily:'rendered-pose3d',plan:result.candidate.plan,scheme:result.candidate.scheme}};
        const row={id:report.rows.length,walk:index,seed,rootModeId:result.rootModeId,kit:kitIndex+1,compatibleKits,targetBodies,
            attempts:result.attempts,physicalKey:result.physicalKey,familyKey:result.familyKey,counts:result.counts,
            entry,status:'pending',file:resolve(directory,'records',result.physicalKey+'.json.gz')};
        report.rows.push(row);snapshot();return row;
    }
    return null;
}
const workers=Array.from({length:workerCount},()=>new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)));
try{
    await Promise.all(workers.map(worker=>new Promise((resolveWorker,reject)=>{
        const dispatch=()=>{
            let row;try{row=nextJob();}catch(error){reject(error);return;}
            if(!row){resolveWorker();return;}
            worker.postMessage({id:row.id,entry:row.entry,file:row.file,physicsPins,existingFile:existsSync(row.file)?row.file:undefined});
        };
        worker.on('error',reject);
        worker.on('message',response=>{
            if(response.error){reject(Error(response.error));return;}
            const row=report.rows[response.id];assert.equal(row.status,'pending');
            Object.assign(row,response,{status:'checked'});snapshot();
            console.log(JSON.stringify({checked:report.checked,qualified:report.qualified,defaultPassed:report.defaultPassed,
                kit:row.kit,bodies:row.counts.functionalEntities,status:row.label.status,stable:row.qualification?.passed??false,
                time_s:row.label.successfulEffectiveMotionTime_s,wall_s:row.wall_ms/1000}));
            dispatch();
        });dispatch();
    })));
    report.completed=true;report.finished=new Date().toISOString();snapshot();
    const rows=qualified();
    writeFileSync(resolve(directory,'qualified-dataset.json.gz'),gzipSync(JSON.stringify({config,
        dataUse:'New physically checked observed completions; not optimal-action labels. Family/prefix-aware split required before training. No independent-test claim.',
        samples:rows.map(row=>({physicalKey:row.physicalKey,familyKey:row.familyKey,kit:row.kit,compatibleKits:row.compatibleKits,
            input:{...staticRoute(row.entry.static,samplers[row.kit-1].inventory),task:{...staticRoute(row.entry.static,samplers[row.kit-1].inventory).task,maxLayers:1}},
            counts:row.counts,label:row.label,qualification:row.qualification,rawRecord:row.file,trainingEligible:false}))})));
    for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
    assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),runtimePin);
    console.log(JSON.stringify({completed:true,checked:report.checked,defaultPassed:report.defaultPassed,qualified:report.qualified}));
}finally{for(const worker of workers)await worker.terminate();}
