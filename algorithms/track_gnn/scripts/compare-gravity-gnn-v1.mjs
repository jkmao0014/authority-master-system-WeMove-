import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {designGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha} from './lib/platform-simulation.mjs';

const out=resolve(process.argv[2]??resolve(PROJECT_ROOT,'../../output/gravity-start-gnn-v1'));
const json=file=>JSON.parse(readFileSync(file,'utf8'));
const data=json(resolve(out,'dataset-summary.json'));
const known=new Set([...data.split.train.layouts,...data.split.validation.layouts]);
const learned=resolve(out,'model.pt'),modelSHA256=sha(readFileSync(learned));
const seeds=[20261127,20261128],budget=72,beamWidth=4;
const task=process.argv[3]??'both';
assert(['both','rules','gnn'].includes(task));
const jobs=data.heldOutKits.flatMap(kit=>seeds.map(seed=>({kit,seed})));
const outcome=new Array(jobs.length);
let next=0;
const methods=task==='both'?['rules','gnn']:[task];
await Promise.all(Array.from({length:2},async()=>{
    const ranker=methods.includes('gnn')?await startGravityRanker(learned):null;
    try {
        while(next<jobs.length){
            const i=next++,spec=jobs[i];
            const input={...data.inventories[spec.kit],seed:spec.seed,budget,beamWidth};
            const signal=new AbortController().signal;
            const result={...spec,models:{}};
            for(const method of methods) {
                const round=await designGravity(input,signal,{ranker:method==='gnn'?ranker:null});
                const report=json(resolve(PROJECT_ROOT,'output/platform-web/gravity',round.searchId,'search-evidence.json'));
                assert.equal(report.candidates.length,round.diagnostics.physicsRuns);
                const candidates=report.candidates.map(row=>({...row,layout:geometryKey(row.plan)}));
                assert(candidates.length<=budget);
                assert(candidates.every(row=>row.scheme.ball.initial_speed_mps===0&&row.scheme.instances.length<=16));
                const successes=candidates.filter(c=>c.observation.status==='success')
                    .sort((a,b)=>b.observation.time_s-a.observation.time_s);
                const novel=candidates.filter(row=>!known.has(row.layout)),novelSuccess=successes.filter(row=>!known.has(row.layout));
                const best=successes[0];
                result.models[method]={searchId:round.searchId,total:candidates.length,successes:successes.length,
                    failures:candidates.filter(c=>c.observation.status==='failure').length,
                    censored:candidates.filter(c=>c.observation.status==='censored').length,
                    bestTime_s:best?.observation.time_s??null,bestTimeBlocks:best?.scheme.instances.length??null,
                    bestCandidateId:best?.id??null,maxBlocks:Math.max(0,...successes.map(row=>row.scheme.instances.length)),
                    novelTotal:novel.length,novelSuccesses:novelSuccess.length,
                    novelBestTime_s:novelSuccess[0]?.observation.time_s??null,
                    novelBestCandidateId:novelSuccess[0]?.id??null};
            }
            outcome[i]=result;
            console.log(JSON.stringify(result));
        }
    } finally {ranker?.close();}
}));
writeFileSync(resolve(out,'comparison-'+task+'.json'),JSON.stringify({seeds,budget,beamWidth,modelSHA256,outcome},null,2)+'\n');

