import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {designGravity,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {revision as physicsRevision} from '../../../packages/marble-physics/bullet.mjs';

const output=resolve(process.argv[2]??resolve(PROJECT_ROOT,'../../output/gravity-start-gcn-v1'));
const dataset=resolve(PROJECT_ROOT,'../../output/gravity-start-gnn-v1');
const json=file=>JSON.parse(readFileSync(file,'utf8'));
const config=json(resolve(dataset,'dataset-summary.json'));
const seenLayouts=new Set([...config.split.train.layouts,...config.split.validation.layouts]);
const trainingSeeds=[27,28,29],searchSeed=20261127,budget=72,beamWidth=4;
const architectures=['mpnn','gcn'];
const reuse=new Map();
let bulletRuns=0,totalEvaluations=0;
async function measure(geometry) {
    const {scheme,plan}=geometry;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,plan.visits]));
    totalEvaluations++;
    if(!reuse.has(key)){
        bulletRuns++;
        const pending=measureGravity(geometry).catch(error=>{reuse.delete(key);throw error;});
        reuse.set(key,pending);
    }
    return reuse.get(key);
}

const datasets=Object.fromEntries(['train','validation','test'].map(split=>
    [split,sha(readFileSync(resolve(dataset,split+'.jsonl')))]));
const outcome=await Promise.all(trainingSeeds.map(async trainingSeed=>{
    const members={};
    for(const arch of architectures){
        const folder=resolve(output,arch+'-'+trainingSeed);
        const result=json(resolve(folder,'training-result.json'));
        assert.equal(result.architecture,arch);
        assert.equal(result.trainingSeed,trainingSeed);
        const file=resolve(folder,'model.pt');
        members[arch]={file,sha256:sha(readFileSync(file)),result,ranker:await startGravityRanker(file)};
    }
    try{
        const trials=[];
        for(const kit of config.heldOutKits){
            const inputs={...config.inventories[kit],seed:searchSeed,budget,beamWidth};
            const models={};
            for(const arch of architectures){
                const model=members[arch];
                const round=await designGravity(inputs,new AbortController().signal,{ranker:model.ranker,measure});
                const report=json(resolve(PROJECT_ROOT,'output/platform-web/gravity',round.searchId,'search-evidence.json'));
                assert.deepEqual(report.input,inputs);
                assert(report.candidates.length<=budget);
                const candidates=report.candidates.map(row=>({...row,layout:geometryKey(row.plan)}));
                assert(candidates.every(row=>row.scheme.ball.initial_speed_mps===0&&row.scheme.instances.length<=16));
                const successes=candidates.filter(c=>c.observation.status==='success')
                    .sort((a,b)=>b.observation.time_s-a.observation.time_s);
                const best=successes[0],novel=successes.filter(c=>!seenLayouts.has(c.layout));
                models[arch]={searchId:round.searchId,checkpoint:model.sha256,tested:candidates.length,
                    passed:successes.length,time:best?.observation.time_s??null,
                    bestBlocks:best?.scheme.instances.length??null,bestId:best?.id??null,
                    maxBlocks:Math.max(0,...successes.map(c=>c.scheme.instances.length)),
                    novelThrough:novel.length,novelBest:novel[0]?.observation.time_s??null,
                    passingLayouts:successes.map(c=>c.layout),newPassingLayouts:novel.map(c=>c.layout)};
            }
            const row={kit,trainingSeed,models};
            trials.push(row);
            console.log(JSON.stringify({...row,models:Object.fromEntries(architectures.map(arch=>
                [arch,{...models[arch],passingLayouts:undefined,newPassingLayouts:undefined}]))}));
        }
        return {trainingSeed,checkpoints:Object.fromEntries(architectures.map(arch=>
            [arch,{digest:members[arch].sha256,parameters:members[arch].result.parameters,
                epoch:members[arch].result.bestEpoch,metrics:members[arch].result.metrics}])),trials};
    } finally {
        for(const member of Object.values(members))member.ranker.close();
    }
}));
assert.equal(outcome.flatMap(row=>row.trials).flatMap(row=>Object.values(row.models)).reduce((s,r)=>s+r.tested,0),totalEvaluations);
writeFileSync(resolve(output,'comparison.json'),JSON.stringify({datasets,physicsRevision,trainingSeeds,searchSeed,budget,beamWidth,
    kits:config.heldOutKits,bulletRuns,totalEvaluations,outcome},null,2)+'\n');

