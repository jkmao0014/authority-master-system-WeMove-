import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravity,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const output=resolve(PROJECT_ROOT,'../../output');
const longTrackExperiment=process.argv.includes('--long-tracks');
const out=resolve(output,longTrackExperiment?'gravity-start-gcn-4714-v1':'gravity-start-gcn-4292-v1');
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const saved=read(resolve(out,'training-result.json'));
const protocol=read(resolve(out,'protocol.json'));
assert.equal(saved.architecture,'gcn');
assert.equal(saved.trainingSeed,protocol.seed);
assert.equal(protocol.trainActions,longTrackExperiment?4714:4292);
const held=read(resolve(output,'gravity-start-short-ablation-v1/search-protocol.json'));
assert.equal(held.physicsRevision,revision);
const checkpoints={old:resolve(PROJECT_ROOT,longTrackExperiment?'ml/models/gravity-gcn-full-4580.pt':'ml/models/gravity-gcn-full-2586.pt'),
    new:resolve(out,'model.pt')};
const names=Object.keys(checkpoints);
const inputs={stocks:held.stocks,seeds:held.seeds,area:held.area,beamWidth:held.beamWidth,
    budgetPerLayer:held.budget,landingPolicy:'fallback'};
const experiment={...inputs,physicsRevision:revision,searchVersion:THREE_SEARCH_VERSION,
    dataset:protocol.dataSha256,checkpoints:Object.fromEntries(names.map(name=>[name,sha(readFileSync(checkpoints[name]))])),
    searchSources:Object.fromEntries(['gravity-start-search-v1','gravity-three-layer-search-v1','gravity-action-graph-v1','two-layer-natural-drop']
        .map(file=>[file,sha(readFileSync(new URL('./lib/'+file+'.mjs',import.meta.url)))]))};
if(longTrackExperiment){
    const baseline=read(resolve(output,'gravity-start-gcn-4580-v1/search-comparison.json'));
    assert.equal(experiment.checkpoints.old,baseline.settings.weights.after);
    assert.deepEqual(inputs.stocks,baseline.experiment.stocks);
    assert.deepEqual(inputs.seeds,baseline.experiment.seeds);
    assert.deepEqual(experiment.searchSources,baseline.experiment.searchSources);
    for(const split of ['validation','test'])assert.equal(protocol.dataSha256[split],baseline.settings.trainedData[split]);
}else assert.equal(experiment.checkpoints.old,'767b724d7b821fc4df00f6a6e55863c14c7863865a5bcd2c9c94ee8ccd1a4304');
const signature=sha(stable(experiment)),roundFolder=resolve(out,'rounds');
mkdirSync(roundFolder,{recursive:true});
const memo=new Map();
let bulletRuns=0;
function measure(row,options={}){
    const {scheme,plan}=row;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,plan.visits,options]));
    if(!memo.has(key)){
        bulletRuns++;
        memo.set(key,measureGravity(row,options).catch(error=>{memo.delete(key);throw error;}));
    }
    return memo.get(key);
}
async function run(extra,seed,name,ranker){
    const path=resolve(roundFolder,extra.join('-')+'-'+seed+'-'+name+'.json');
    if(existsSync(path)){
        const cached=read(path);
        if(cached.signature===signature)return cached;
    }
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const n of extra)inventory[n]++;
    const raw={inventory:Object.fromEntries(Object.entries(inventory).map(([key,n])=>[key+'.glb',n])),
        geometryFamily:'rendered',startModel:'12.glb',maxLayers:2,minimumLayers:2,lengthMode:'auto',
        cols:inputs.area.cols,rows:inputs.area.rows,budget:inputs.budgetPerLayer,beamWidth:inputs.beamWidth,seed};
    const two=await designGravity(raw,new AbortController().signal,{ranker,measure});
    const evidence=read(resolve(PROJECT_ROOT,'output/platform-web/gravity',two.searchId,'search-evidence.json')).candidates;
    const twoBest=evidence.filter(row=>row.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s)[0];
    assert.equal(twoBest?.observation.time_s??null,two.diagnostics.longestSuccessfulTime_s);
    const three=await designGravityThreeLayer({inventory,area:inputs.area,budget:inputs.budgetPerLayer,
        beamWidth:inputs.beamWidth,seed},{ranker,measure,concurrency:6,landingPolicy:inputs.landingPolicy});
    const summarize=(tested,passed,best)=>{
        if(!best)return {tested,passed,time_s:null};
        assert(best.scheme.instances.length<=16&&best.scheme.ball.initial_speed_mps===0);
        return {tested,passed,time_s:best.observation.time_s,blocks:best.scheme.instances.length,layout:geometryKey(best.plan),best};
    };
    function measuredLengths(rows){
        const passing=rows.filter(row=>row.observation.status==='success').map(row=>row.plan.entities.length);
        return {maxPassingBlocks:passing.length?Math.max(...passing):null,
            passing15:passing.filter(n=>n===15).length,passing16:passing.filter(n=>n===16).length};
    }
    const layers={
        2:{searchId:two.searchId,...summarize(two.diagnostics.physicsRuns,two.diagnostics.successfulCandidates,twoBest)},
        3:{...summarize(three.simulations,three.passes,three.best),
            mainPass:three.phases.some(phase=>!phase.phase.startsWith('recovery-')&&phase.passed>0),
            fallback:three.phases.some(phase=>phase.phase==='recovery-second-drop')},
    };
    if(longTrackExperiment){
        Object.assign(layers[2],measuredLengths(evidence));
        Object.assign(layers[3],measuredLengths(three.evidence));
    }
    const best=[2,3].filter(n=>layers[n].time_s!==null)
        .sort((a,b)=>layers[b].time_s-layers[a].time_s||layers[a].layout.localeCompare(layers[b].layout))[0];
    const row={signature,extra,seed,name,layers,selectedLayer:best??null,time_s:layers[best]?.time_s??null};
    const temp=path+'.tmp';
    writeFileSync(temp,JSON.stringify(row)+'\n');
    renameSync(temp,path);
    return row;
}
const tasks=inputs.stocks.flatMap(extra=>inputs.seeds.map(seed=>({extra,seed})));
const trials=new Array(tasks.length);
let next=0;
await Promise.all(Array.from({length:2},async()=>{
    const rankers={};
    try{
        for(const name of names)rankers[name]=await startGravityRanker(checkpoints[name]);
        while(next<tasks.length){
            const i=next++,{extra,seed}=tasks[i];
            const paired=await Promise.all(names.map(name=>run(extra,seed,name,rankers[name])));
            trials[i]={extra,seed,...Object.fromEntries(paired.map(row=>[row.name,row]))};
            console.log(JSON.stringify({extra,seed,models:paired.map(row=>({name:row.name,
                two:row.layers[2].time_s,three:row.layers[3].time_s,best:row.time_s}))}));
        }
    }finally{
        for(const ranker of Object.values(rankers))ranker.close();
    }
}));
const average=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null;
function stats(values){
    const passed=values.filter(Number.isFinite);
    return {successful:passed.length,meanSuccessful_s:average(passed),longest_s:passed.length?Math.max(...passed):null};
}
const score=Object.fromEntries(names.map(name=>[name,{
    combined:stats(trials.map(row=>row[name].time_s)),
    two:stats(trials.map(row=>row[name].layers[2].time_s)),
    three:stats(trials.map(row=>row[name].layers[3].time_s)),
    threeMainPass:trials.filter(row=>row[name].layers[3].mainPass).length,
    ...(longTrackExperiment?{longTracks:Object.fromEntries([2,3].map(layer=>{
        const rows=trials.map(row=>row[name].layers[layer]);
        return [layer,{maxPassingBlocks:Math.max(0,...rows.map(row=>row.maxPassingBlocks??0)),
            casesWith15:rows.filter(row=>row.passing15>0).length,casesWith16:rows.filter(row=>row.passing16>0).length}];
    }))}:{}),
}]));
const delta=trials.map(row=>(row.new.time_s??0)-(row.old.time_s??0));
const paired={newWins:delta.filter(x=>x>1e-10).length,oldWins:delta.filter(x=>x< -1e-10).length,
    ties:delta.filter(x=>Math.abs(x)<=1e-10).length};
const report={signature,experiment,bulletRuns,pairs:trials.length,score,paired,
    rows:trials.map(({extra,seed,...models})=>({extra,seed,...Object.fromEntries(names.map(name=>[name,{
        selectedLayer:models[name].selectedLayer,time_s:models[name].time_s,
        layers:Object.fromEntries(Object.entries(models[name].layers).map(([key,{best,...detail}])=>[key,detail])),
    }]))}))};
writeFileSync(resolve(out,'search-comparison.json'),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({bulletRuns,score,paired}));
