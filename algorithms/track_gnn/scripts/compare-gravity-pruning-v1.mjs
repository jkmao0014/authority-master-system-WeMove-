import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravity,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const output=resolve(PROJECT_ROOT,'../../output');
const baseline=resolve(output,'gravity-start-gcn-4292-v1');
const pointwise=resolve(output,'gravity-start-gcn-4580-v1');
const rankingExperiment=process.argv.includes('--ranking');
const out=rankingExperiment?resolve(output,'gravity-start-gcn-4580-ranking-v1'):pointwise;
const rounds=resolve(out,'rounds');
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const reference=read(resolve(baseline,'search-comparison.json'));
const pointwiseReference=rankingExperiment?read(resolve(pointwise,'search-comparison.json')):null;
const training=read(resolve(out,'training-result.json')),protocol=read(resolve(out,'protocol.json'));
const {experiment}=reference;
assert.equal(experiment.physicsRevision,revision);
assert.equal(experiment.searchVersion,THREE_SEARCH_VERSION);
for(const [file,digest] of Object.entries(experiment.searchSources))
    assert.equal(sha(readFileSync(new URL('./lib/'+file+'.mjs',import.meta.url))),digest);
assert.equal(sha(stable(experiment)),reference.signature);
assert.equal(training.architecture,protocol.architecture);
assert.equal(training.trainingSeed,protocol.seed);
assert.equal(protocol.trainActions,4580);
for(const split of ['validation','test'])assert.equal(protocol.dataSha256[split],experiment.dataset[split]);
const checkpoints={
    platform:resolve(PROJECT_ROOT,'ml/models/gravity-gcn-full-2586.pt'),
    before:resolve(rankingExperiment?pointwise:baseline,'model.pt'),
    after:resolve(out,'model.pt'),
};
const weights=Object.fromEntries(Object.entries(checkpoints).map(([name,path])=>[name,sha(readFileSync(path))]));
assert.equal(weights.platform,experiment.checkpoints.old);
if(pointwiseReference){
    assert.deepEqual(pointwiseReference.experiment,experiment);
    assert.equal(sha(stable(pointwiseReference.settings)),pointwiseReference.signature);
    assert.equal(weights.before,pointwiseReference.settings.weights.after);
    assert.deepEqual(protocol.dataSha256,pointwiseReference.settings.trainedData);
    assert.equal(training.ranking?.weight,protocol.ranking.weight);
}else assert.equal(weights.before,experiment.checkpoints.new);
const settings={baseline:pointwiseReference?.signature??reference.signature,trainedData:protocol.dataSha256,weights};
const signature=sha(stable(settings));
mkdirSync(rounds,{recursive:true});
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
function openingOf(plan){
    const visits=plan.visits.slice(0,2);
    const entered=new Set(visits.map(visit=>visit.id));
    const traveled=new Set(plan.visits.map(visit=>visit.id));
    const supporting=plan.entities.filter(entity=>entered.has(entity.id));
    const entities=plan.entities.filter(entity=>entered.has(entity.id)||(!traveled.has(entity.id)&&supporting.some(block=>
        block.center_mm[2]>entity.center_mm[2]&&block.center_mm[0]===entity.center_mm[0]&&block.center_mm[1]===entity.center_mm[1])));
    return geometryKey({entities,visits});
}
async function inspectOpening(input,ranker){
    const stop=new Error('Opening recorded');
    let candidates;
    try{
        await designGravityThreeLayer(input,{ranker,measure,landingPolicy:experiment.landingPolicy,trace:event=>{
            assert.equal(event.phase,'opening');
            candidates=event.candidates;
            throw stop;
        }});
    }catch(error){
        if(error!==stop)throw error;
    }
    assert(candidates);
    return candidates;
}
function describeOpening(candidates,key){
    const row=candidates.find(candidate=>candidate.key===key);
    assert(row,'the reference opening must be legal under all checkpoints');
    return {rank:row.rank,keptAt:row.keptAt??null};
}
function outcome(tested,passed,mainPass,best){
    assert(tested<=experiment.budgetPerLayer);
    if(!best)return {tested,passed,mainPass,time_s:null};
    assert(best.scheme.ball.initial_speed_mps===0&&best.scheme.instances.length<=16);
    assert.equal(best.observation.status,'success');
    return {tested,passed,mainPass,time_s:best.observation.time_s,blocks:best.scheme.instances.length,
        layout:geometryKey(best.plan),best};
}
async function run(row,rankers){
    const {extra,seed}=row,id=extra.join('-')+'-'+seed,path=resolve(rounds,id+'.json');
    if(existsSync(path)){
        const cached=read(path);
        if(cached.signature===signature)return cached;
    }
    const archived=read(resolve(baseline,'rounds',id+'-old.json'));
    assert.equal(archived.signature,reference.signature);
    assert.equal(archived.layers[3].time_s,row.old.layers[3].time_s);
    const before=pointwiseReference?.rows.find(trial=>trial.extra.join('-')===extra.join('-')&&trial.seed===seed)?.after??row.new;
    if(pointwiseReference)assert(before.opening,'missing matched pointwise trial');
    const referenceOpening=openingOf(archived.layers[3].best.plan);
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const model of extra)inventory[model]++;
    const input={inventory,area:experiment.area,budget:experiment.budgetPerLayer,beamWidth:experiment.beamWidth,seed};
    const [platformOpening,beforeOpening]=await Promise.all([
        inspectOpening(input,rankers.platform),inspectOpening(input,rankers.before)]);
    const raw={inventory:Object.fromEntries(Object.entries(inventory).map(([key,n])=>[key+'.glb',n])),
        geometryFamily:'rendered',startModel:'12.glb',maxLayers:2,minimumLayers:2,lengthMode:'auto',
        cols:input.area.cols,rows:input.area.rows,budget:input.budget,beamWidth:input.beamWidth,seed};
    let afterOpening;
    const two=await designGravity(raw,new AbortController().signal,{ranker:rankers.after,measure,modelId:'gravity-gcn-4580-offline'});
    const evidence=read(resolve(PROJECT_ROOT,'output/platform-web/gravity',two.searchId,'search-evidence.json')).candidates;
    const twoBest=evidence.filter(row=>row.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s)[0];
    assert.equal(twoBest?.observation.time_s??null,two.diagnostics.longestSuccessfulTime_s);
    const three=await designGravityThreeLayer(input,{ranker:rankers.after,measure,concurrency:6,
        landingPolicy:experiment.landingPolicy,trace:event=>{if(event.phase==='opening')afterOpening=event.candidates;}});
    const openingKeys=list=>list.map(candidate=>candidate.key).sort();
    assert.deepEqual(openingKeys(platformOpening),openingKeys(beforeOpening));
    assert.deepEqual(openingKeys(platformOpening),openingKeys(afterOpening));
    const layers={
        2:outcome(two.diagnostics.physicsRuns,two.diagnostics.successfulCandidates,null,twoBest),
        3:outcome(three.simulations,three.passes,three.phases.some(phase=>!phase.phase.startsWith('recovery-')&&phase.passed>0),three.best),
    };
    const selected=[2,3].filter(n=>layers[n].time_s!==null)
        .sort((a,b)=>layers[b].time_s-layers[a].time_s||layers[a].layout.localeCompare(layers[b].layout))[0];
    const saved={signature,extra,seed,twoSearchId:two.searchId,referenceOpening,
        platform:{...row.old,opening:describeOpening(platformOpening,referenceOpening)},
        before:{...before,opening:describeOpening(beforeOpening,referenceOpening)},
        after:{layers,selectedLayer:selected??null,time_s:layers[selected]?.time_s??null,opening:describeOpening(afterOpening,referenceOpening)}};
    writeFileSync(path+'.tmp',JSON.stringify(saved)+'\n');
    renameSync(path+'.tmp',path);
    return saved;
}
const cases=new Array(reference.rows.length),arms=Object.keys(checkpoints);
let next=0;
await Promise.all(Array.from({length:2},async()=>{
    const rankers={};
    try{
        for(const name of arms)rankers[name]=await startGravityRanker(checkpoints[name]);
        while(next<cases.length){
            const index=next++,row=await run(reference.rows[index],rankers);
            cases[index]=row;
            console.log(JSON.stringify({extra:row.extra,seed:row.seed,oldOpening:row.before.opening,
                newOpening:row.after.opening,three:row.after.layers[3].time_s,main:row.after.layers[3].mainPass,best:row.after.time_s}));
        }
    }finally{
        for(const ranker of Object.values(rankers))ranker.close();
    }
}));
function totals(times){
    const measured=times.filter(Number.isFinite);
    return {successful:measured.length,meanSuccessful_s:measured.length?measured.reduce((a,b)=>a+b,0)/measured.length:null,
        longest_s:measured.length?Math.max(...measured):null};
}
const summary=Object.fromEntries(arms.map(arm=>[arm,{
    retainedReferenceOpening:cases.filter(row=>row[arm].opening.keptAt!==null).length,
    threeMainPass:cases.filter(row=>row[arm].layers[3].mainPass).length,
    two:totals(cases.map(row=>row[arm].layers[2].time_s)),
    three:totals(cases.map(row=>row[arm].layers[3].time_s)),
    combined:totals(cases.map(row=>row[arm].time_s)),
}]));
const compare=against=>{
    const differences=cases.map(row=>(row.after.time_s??0)-(row[against].time_s??0));
    return {wins:differences.filter(d=>d>1e-10).length,ties:differences.filter(d=>Math.abs(d)<=1e-10).length,
        losses:differences.filter(d=>d< -1e-10).length};
};
const paired={before:compare('before'),platform:compare('platform')};
writeFileSync(resolve(out,'search-comparison.json'),JSON.stringify({signature,settings,experiment,bulletRuns,
    pairs:cases.length,summary,paired,rows:cases},null,2)+'\n');
console.log(JSON.stringify({bulletRuns,summary,paired}));
