// Held-out evaluator may stop a fixed generator stream, but cannot choose its next shape or model pose.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {Worker} from 'node:worker_threads';
import {createTopologySampler,enumeratePrograms,VERSION} from './lib/single-layer-topology-sampler.mjs';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file)),directory=resolve('output/single-layer-long/v3-coverage/blind-search');
mkdirSync(directory,{recursive:true});
const baseline=read('output/gnn-all-actions/v1/report.json'),prior=read('output/single-layer-long/v2-batch/report.json');
for(const [file,hash] of Object.entries(prior.config.physicsPins))assert.equal(sha(readFileSync(file)),hash);
installExactQueryCache();
const sampler=createTopologySampler(baseline.kits[0].input,{samplingWeights:prior.config.samplingWeights});
const space=enumeratePrograms({totalBodies:12,capacity:sampler.capacity,cols:sampler.base.input.cols,rows:sampler.base.input.rows});
const protocol={version:VERSION,input:baseline.kits[0].input,order:'lexicographic S,L,R DFS; no target dependent sorting',
    seedPrefix:'20261119:blind-topology-v1',maximumShapes:space.programs.length,modelAssignmentsPerShape:1,
    spaceSHA256:sha(stable(space.programs)),sourceSHA256:sha(readFileSync('scripts/lib/single-layer-topology-sampler.mjs')),
    physicsPins:prior.config.physicsPins,referenceUsedForNextChoice:false};
writeFileSync(resolve(directory,'protocol.json'),JSON.stringify(protocol,null,2)+'\n');
// Reference access begins after the generator protocol and complete shape stream are frozen.
const reference=JSON.parse(gunzipSync(readFileSync('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz'))).entry.static.plan;
const targetFamily=pathFamily(reference,sampler.base.inventory),targetPhysical=physicalKey(staticRoute({plan:reference},sampler.base.inventory));
let valid=0,found=null;const begin=Date.now();
for(const [index,program] of space.programs.entries()){
    const seed=Number.parseInt(sha(protocol.seedPrefix+':'+index).slice(0,8),16);
    const result=sampler.fill(program,{seed});
    if(result.candidate)valid++;
    if(index%100===0)console.log(JSON.stringify({shapes:index+1,staticCandidates:valid,wall_s:(Date.now()-begin)/1000}));
    if(!result.candidate||result.familyKey!==targetFamily)continue;
    const entry={candidateId:'heldout-shape-'+result.physicalKey.slice(0,24),static:{geometryFamily:'rendered-pose3d',plan:result.candidate.plan,scheme:result.candidate.scheme}};
    const file=resolve(directory,'autonomous-shape-match.json.gz');
    writeFileSync(resolve(directory,'autonomous-candidate.json.gz'),gzipSync(JSON.stringify({entry,result,protocol})));
    const worker=new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url));
    let physics;
    try{physics=await new Promise((resolveJob,reject)=>{
        worker.once('message',resolveJob);worker.once('error',reject);
        worker.postMessage({id:'heldout-shape',entry,file,physicsPins:protocol.physicsPins});
    });if(physics.error)throw Error(physics.error);}finally{await worker.terminate();}
    const sequence=plan=>plan.visits.map(v=>plan.entities.find(e=>e.id===v.id).model);
    found={programIndex:index,program,seed,staticCandidatesGenerated:valid,shapesExamined:index+1,
        samePathFamily:true,exactPhysicalModelPoseMatch:result.physicalKey===targetPhysical,
        modelSequence:sequence(entry.static.plan),referenceModelSequence:sequence(reference),physics,
        wall_s:(Date.now()-begin)/1000,schemeFile:resolve(directory,'自主搜索-相同路径结构-平台方案.json')};
    writeFileSync(found.schemeFile,JSON.stringify(entry.static.scheme,null,2)+'\n');break;
}
for(const [file,hash] of Object.entries(protocol.physicsPins))assert.equal(sha(readFileSync(file)),hash);
writeFileSync(resolve(directory,'report.json'),JSON.stringify({completed:true,protocol,found,
    interpretation:'Shape match compares the entire sequence of body centres, ports, directions and channel kinds modulo global yaw/translation. Exact model/pose equality is reported separately. This is a held-out generator benchmark, excluded from new training samples.',
    trainingDataWritten:false,gnnCalls:0},null,2)+'\n');
console.log(JSON.stringify({completed:true,found}));
