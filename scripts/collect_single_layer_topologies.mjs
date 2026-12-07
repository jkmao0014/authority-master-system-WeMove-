import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,copyFileSync,existsSync} from 'node:fs';
import {resolve,basename} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {Worker} from 'node:worker_threads';
import {createTopologySampler,enumeratePrograms,VERSION} from './lib/single-layer-topology-sampler.mjs';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory=resolve('output/single-layer-long/v3-batch'),read=file=>JSON.parse(readFileSync(file));
const baseline=read('output/gnn-all-actions/v1/report.json'),prior=read('output/single-layer-long/v2-batch/report.json'),pilot=read('output/single-layer-long/v1-pilot/report.json');
const physicsPins=prior.config.physicsPins,runtimePin=sha(readFileSync('algorithms/track_gnn/runtime-manifest.json'));
for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
const samplingWeights=prior.config.samplingWeights;
const config={version:VERSION,targetQualified:100,maximumWalks:2400,maximumChecked:650,maximumAssignmentNodes:256,
    minimumDistinctVisitedBodies:12,maximumTotalBodies:16,maximumQualifiedPerFamily:1,maximumStaticPerFamily:3,
    lengthTargets:[12,13,12,13,14,12,13,14,15],maximumQualifiedAt12Bodies:60,
    workers:6,seedPrefix:'20261119:topology-long-v1',samplingWeights,physicsPins,runtimePin,
    priorReportSHA256:sha(readFileSync('output/single-layer-long/v2-batch/report.json')),
    sampling:'Per-kit/per-length coprime-stride permutation of the entire enumerated shape list. New qualified path families must differ from all previous qualified families. One physical model allocation per selected shape, up to256 bounded allocation nodes; all original final static checks retained.',
    clockFrequencies:[1920,3840,7680],maximumRelativeTimeSpread:.05,gnnCalls:0,trainingDataWritten:false};
const configKey=sha(stable(config));
mkdirSync(resolve(directory,'records'),{recursive:true});mkdirSync(resolve(directory,'source'),{recursive:true});
for(const file of ['scripts/collect_single_layer_topologies.mjs','scripts/lib/single-layer-topology-sampler.mjs','scripts/lib/single-layer-long-sampler.mjs','scripts/lib/single-layer-clock-check.mjs','scripts/lib/single-layer-physics-worker.mjs'])
    copyFileSync(file,resolve(directory,'source',basename(file)));
installExactQueryCache();
const samplers=baseline.kits.map(kit=>createTopologySampler(kit.input,{samplingWeights}));
const spaces=new Map(),summaries=[];
for(const [i,sampler] of samplers.entries())for(const totalBodies of [12,13,14,15]){
    const space=enumeratePrograms({totalBodies,cols:sampler.base.input.cols,rows:sampler.base.input.rows,capacity:sampler.capacity});
    assert(space.programs.length>0);spaces.set(i+':'+totalBodies,space.programs);
    summaries.push({kit:i+1,totalBodies,count:space.programs.length,programsSHA256:sha(stable(space.programs)),scope:space.scope});
}
writeFileSync(resolve(directory,'shape-space-summary.json'),JSON.stringify(summaries,null,2)+'\n');
const manual=read('output/gnn-user-route-audit/v1/declared-plan.json');
const forbiddenFamilies=new Set([pathFamily(manual,samplers[0].base.inventory),...prior.rows.filter(row=>row.qualification?.passed).map(row=>row.familyKey),...pilot.rows.filter(row=>row.label.status==='success').map(row=>row.familyKey)]);
const oldPhysical=new Set([...prior.rows,...pilot.rows].map(row=>row.physicalKey));
let report=existsSync(resolve(directory,'report.json'))?read(resolve(directory,'report.json')):
    {config,configKey,started:new Date().toISOString(),completed:false,nextWalk:0,shapePositions:{},rows:[],duplicates:0,priorFamilyExcluded:0,noWitness:0,familyLimited:0};
assert.equal(report.configKey,configKey);const seen=new Set(report.rows.map(row=>row.physicalKey)),pending=report.rows.filter(row=>row.status==='pending');
const qualified=()=>report.rows.filter(row=>row.qualification?.passed);
function snapshot(){
    report.checked=report.rows.filter(row=>row.status==='checked').length;report.defaultPassed=report.rows.filter(row=>row.label?.status==='success').length;
    report.qualified=qualified().length;report.updated=new Date().toISOString();
    writeFileSync(resolve(directory,'report.json'),JSON.stringify(report,null,2)+'\n');
}
function gcd(a,b){while(b)[a,b]=[b,a%b];return a;}
function nextJob(){
    if(pending.length)return pending.shift();
    while(report.nextWalk<config.maximumWalks && report.rows.length<config.maximumChecked && qualified().length<config.targetQualified){
        const index=report.nextWalk++,kitIndex=index%12,epoch=Math.floor(index/12),sampler=samplers[kitIndex];
        const totalBodies=config.lengthTargets[(kitIndex+epoch)%config.lengthTargets.length];
        if(totalBodies===12&&qualified().filter(row=>row.counts.totalEntities===12).length>=config.maximumQualifiedAt12Bodies)continue;
        const bin=kitIndex+':'+totalBodies,programs=spaces.get(bin),position=report.shapePositions[bin]??0;
        if(position>=programs.length)continue;report.shapePositions[bin]=position+1;
        const offset=Number.parseInt(sha(config.seedPrefix+':offset:'+bin).slice(0,8),16)%programs.length;
        let stride=1+Number.parseInt(sha(config.seedPrefix+':stride:'+bin).slice(0,8),16)%programs.length;
        while(gcd(stride,programs.length)!==1)stride++;
        const programIndex=(offset+position*stride)%programs.length,program=programs[programIndex];
        const seed=Number.parseInt(sha(config.seedPrefix+':'+index).slice(0,8),16);
        const result=sampler.fill(program,{seed,maximumNodes:config.maximumAssignmentNodes});
        if(!result.candidate){report.noWitness++;continue;}
        if(forbiddenFamilies.has(result.familyKey)){report.priorFamilyExcluded++;continue;}
        if(seen.has(result.physicalKey)||oldPhysical.has(result.physicalKey)){report.duplicates++;continue;}
        const siblings=report.rows.filter(row=>row.familyKey===result.familyKey);
        if(siblings.length>=config.maximumStaticPerFamily || siblings.some(row=>row.status==='pending'||row.qualification?.passed)){report.familyLimited++;continue;}
        seen.add(result.physicalKey);
        const compatibleKits=samplers.map((s,i)=>Object.entries(result.counts.used).every(([m,n])=>n<=s.base.inventory[m])?i+1:null).filter(Boolean);
        const entry={candidateId:'topology-long-'+result.physicalKey.slice(0,24),static:{geometryFamily:'rendered-pose3d',plan:result.candidate.plan,scheme:result.candidate.scheme}};
        const row={id:report.rows.length,walk:index,kit:kitIndex+1,compatibleKits,program,programIndex,position,seed,modeIds:result.modeIds,
            physicalKey:result.physicalKey,familyKey:result.familyKey,counts:result.counts,nodes:result.nodes,finishChecks:result.finishChecks,
            entry,status:'pending',file:resolve(directory,'records',result.physicalKey+'.json.gz')};
        report.rows.push(row);snapshot();return row;
    }return null;
}
const workers=Array.from({length:config.workers},()=>new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)));
try{
    await Promise.all(workers.map(worker=>new Promise((done,reject)=>{
        function dispatch(){let row;try{row=nextJob();}catch(error){reject(error);return;}if(!row){done();return;}
            worker.postMessage({id:row.id,entry:row.entry,file:row.file,physicsPins,existingFile:existsSync(row.file)?row.file:undefined});}
        worker.on('error',reject);worker.on('message',response=>{
            if(response.error){reject(Error(response.error));return;}
            const row=report.rows[response.id];assert.equal(row.status,'pending');Object.assign(row,response,{status:'checked'});snapshot();
            console.log(JSON.stringify({checked:report.checked,qualified:report.qualified,defaultPassed:report.defaultPassed,
                kit:row.kit,bodies:row.counts.totalEntities,status:row.label.status,stable:row.qualification?.passed??false,
                time_s:row.label.successfulEffectiveMotionTime_s,wall_s:row.wall_ms/1000}));dispatch();
        });dispatch();
    })));
    report.completed=true;report.finished=new Date().toISOString();snapshot();
    writeFileSync(resolve(directory,'qualified-dataset.json.gz'),gzipSync(JSON.stringify({config,
        dataUse:'Novel single-layer path families; physically observed completions, not optimal-action labels. No automatic training admission or independent test claim.',
        samples:qualified().map(row=>{const input=staticRoute(row.entry.static,samplers[row.kit-1].base.inventory);input.task.maxLayers=1;
            return{physicalKey:row.physicalKey,familyKey:row.familyKey,program:row.program,kit:row.kit,compatibleKits:row.compatibleKits,
                input,counts:row.counts,label:row.label,qualification:row.qualification,rawRecord:row.file,trainingEligible:false};})})));
    for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
    assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),runtimePin);
    console.log(JSON.stringify({completed:true,checked:report.checked,defaultPassed:report.defaultPassed,qualified:report.qualified}));
}finally{for(const worker of workers)await worker.terminate();}
