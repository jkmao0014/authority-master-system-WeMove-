import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {closeGravityState,distanceToPath,gravityModel,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {gravityThreeLayerMiddleExtensions,gravityThreeLayerOpenings} from './lib/gravity-three-layer-search-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {channelPath,planScheme,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {fitsStock,groundSuccessors,naturalDropActions,supportVariants} from './lib/two-layer-natural-drop.mjs';

const output=resolve(PROJECT_ROOT,'../../output');
const previous=resolve(output,'gravity-start-gcn-4714-v1');
const out=resolve(output,'gravity-start-deferred-bullet-v1');
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const control=read(resolve(previous,'search-comparison.json')),experiment=control.experiment;
const checkpoint=resolve(previous,'model.pt'),digest=sha(readFileSync(checkpoint));
assert.equal(digest,experiment.checkpoints.new);
assert.equal(revision,experiment.physicsRevision);
for(const [file,hash] of Object.entries(experiment.searchSources))
    assert.equal(sha(readFileSync(new URL('./lib/'+file+'.mjs',import.meta.url))),hash);
const settings={control:control.signature,checkpointSha256:digest,revision,expansionBudget:192,
    bulletBudget:experiment.budgetPerLayer,beamWidth:experiment.beamWidth,outletProbes:6,catchProbes:2,
    minimumLongBlocks:15,area:experiment.area};
const signature=sha(stable(settings));
mkdirSync(resolve(out,'rounds'),{recursive:true});
const {WTrack}=renderedCatalog(),{profile:{ball}}=gravityModel();
const body=(s,id)=>s.entities.find(e=>e.id===id);
const tail=s=>s.visits.at(-1);
const capture=r=>r.observation.status==='success';
const witnessed=(obs,id)=>obs.witness.some(v=>v.id===id);
const pending=new Map();
let actualBulletCalls=0;
function measure(row,options={}){
    const {plan,scheme}=row;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,options,
        plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!pending.has(key)){
        actualBulletCalls++;
        pending.set(key,measureGravity(row,options).catch(error=>{pending.delete(key);throw error;}));
    }
    return pending.get(key);
}
async function mapWork(rows,concurrency,task){
    const results=new Array(rows.length);
    let next=0;
    await Promise.all(Array.from({length:Math.min(concurrency,rows.length)},async()=>{
        while(next<rows.length){const index=next++;results[index]=await task(rows[index]);}
    }));
    return results;
}
function diverse(rows,limit,group){
    const byGroup=new Map();
    for(const row of rows){
        const key=group(row);
        if(!byGroup.has(key))byGroup.set(key,[]);
        byGroup.get(key).push(row);
    }
    const result=[],bins=[...byGroup.values()];
    for(let i=0;result.length<limit&&bins.some(bin=>bin[i]);i++)
        for(const bin of bins)if(bin[i]&&result.length<limit)result.push(bin[i]);
    return result;
}
const lane=row=>{
    const visit=tail(row.state),part=body(row.state,visit.id);
    return stable([row.state.opening,part.model,worldPort(part,visit.output).normal]);
};
function partial(state,options={}){
    const plan=planScheme({...state,id:'deferred-'+geometryKey(state).slice(0,22),title:'跨层接球短仿真'});
    const scheme=WTrack.validate({...plan,ball,finish:null,connections:[]});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    return measure({plan:state,scheme},options);
}
function twoStarts(reference,inventory){
    const path=resolve(PROJECT_ROOT,'output/platform-web/gravity',reference.new.layers[2].searchId,'search-evidence.json');
    const evidence=read(path);
    const roots=evidence.candidates.slice(0,3);
    assert.equal(new Set(roots.map(row=>row.opening)).size,3);
    assert(roots.every(row=>row.plan.visits.length===3&&row.plan.visits.at(-1).id==='finish'));
    return roots.map(row=>({state:{inventory,opening:row.opening,visits:row.plan.visits.slice(0,-1),
        entities:row.plan.entities.filter(e=>e.id!=='finish')}}));
}

async function run(layer,reference,inventory,ranker){
    const started=performance.now(),{seed}=reference,{area,beamWidth}=settings,kit=searchKit(inventory);
    let expansions=0,ranked=0,shortTrials=0;
    const testedShort=[],closed=new Map();
    function expand(rows,producer){
        const advanced=[];
        for(const row of rows){
            if(expansions>=settings.expansionBudget)break;
            expansions++;
            for(const child of producer(row))if(fitsStock([...child.state.entities,{model:'MK'}],inventory))advanced.push(child);
        }
        return advanced;
    }
    const scoreOrder=(a,b)=>b.score-a.score||a.tie.localeCompare(b.tie);
    async function rank(rows){
        const unique=new Map();
        for(const row of rows){
            const key=geometryKey(row.state);
            if(!unique.has(key))unique.set(key,{...row,key,tie:sha(seed+':'+key)});
        }
        const options=[...unique.values()];
        if(!options.length)return [];
        const scores=await ranker.score(options);
        assert.equal(scores.length,options.length);
        ranked+=options.length;
        return options.map((option,i)=>({...option,score:scores[i]})).sort(scoreOrder);
    }
    async function accountShort(rows,stage,execute){
        shortTrials+=rows.length;
        return await mapWork(rows,6,async row=>{
            const result=await execute(row);
            testedShort.push({stage,key:row.key,...result});
            return result;
        });
    }
    async function startsThree(){
        const supports=supportVariants(inventory);
        const openings=await rank(gravityThreeLayerOpenings(inventory,area,supports).map(state=>({state,midCount:0})));
        let upper=diverse(openings,beamWidth,lane);
        const outlets=[];
        for(let depth=0;depth<=2&&upper.length;depth++){
            outlets.push(...upper);
            if(depth<2)upper=diverse(await rank(expand(upper,row=>gravityThreeLayerMiddleExtensions(row,area,supports))),
                beamWidth,lane);
        }
        const outletChoices=diverse(outlets,settings.outletProbes,row=>row.midCount);
        const observations=await accountShort(outletChoices,'outlet',async row=>{
            const id=tail(row.state).id;
            const obs=await partial(row.state,{inspectDropFrom:id});
            return {point:obs.dropPoint_mm,observedExit:witnessed(obs,id),unresolved:obs.status==='censored'};
        });
        const byOutlet=new Map(outletChoices.map((row,i)=>[row.key,observations[i]]));
        const drops=expand(outlets,outlet=>{
            const evidence=byOutlet.get(outlet.key);
            if(evidence&&!evidence.observedExit&&!evidence.unresolved)return [];
            return naturalDropActions(outlet.state,area,{entrySpeedMps:1.3}).map(drop=>{
                let distance=null;
                const point=evidence?.point;
                if(point){
                    const receiver=tail(drop.state),part=body(drop.state,receiver.id);
                    const path=channelPath(part,receiver.input,receiver.output);
                    distance=distanceToPath([point[0],point[1],path[0][2]],path);
                }
                return {...drop,distance,parent:outlet.state,midCount:outlet.midCount};
            });
        });
        const predicted=await rank(drops);
        const priority=row=>row.distance===null?row.score:row.score+.15-.02*row.distance;
        const order=(a,b)=>priority(b)-priority(a)||a.tie.localeCompare(b.tie);
        predicted.sort(order);
        const boundary=diverse(predicted,beamWidth+settings.catchProbes,lane)
            .slice(Math.max(0,beamWidth-1),Math.max(0,beamWidth-1)+settings.catchProbes);
        const catchChecks=await accountShort(boundary,'catch-cutoff',async row=>{
            const obs=await partial(row.state,{additionalLandingIds:[row.flight.to]});
            return {confirmed:witnessed(obs,row.flight.to),unresolved:obs.status==='censored'};
        });
        const checked=new Map(boundary.map((row,i)=>[row.key,catchChecks[i]]));
        const qualified=predicted.filter(row=>{
            const result=checked.get(row.key);
            return !result||result.confirmed||result.unresolved;
        });
        qualified.sort((a,b)=>Number(!!checked.get(b.key)?.confirmed)-Number(!!checked.get(a.key)?.confirmed)||order(a,b));
        return diverse(qualified,beamWidth,lane);
    }
    function collect(rows){
        for(const row of rows){
            const result=closeGravityState(row.state,area,kit,row.key);
            if(!result)continue;
            const {plan,scheme}=result.geometry,layout=geometryKey(plan);
            if(!closed.has(layout))closed.set(layout,{layout,plan,scheme,flight:row.flight,score:row.score,tie:row.tie});
        }
    }
    let frontier=layer===2?await rank(twoStarts(reference,inventory)):await startsThree();
    collect(frontier);
    while(frontier.length&&expansions<settings.expansionBudget){
        const growable=frontier.filter(row=>row.state.entities.length<15);
        if(!growable.length)break;
        const options=await rank(expand(growable,row=>groundSuccessors(row.state,area)
            .map(state=>({state,flight:row.flight}))));
        collect(diverse(options,beamWidth*2,lane));
        frontier=diverse(options,beamWidth,lane);
    }
    const fullBudget=settings.bulletBudget-shortTrials;
    const finals=diverse([...closed.values()].sort(scoreOrder)
        .sort((a,b)=>Number(b.plan.entities.length>=settings.minimumLongBlocks)-Number(a.plan.entities.length>=settings.minimumLongBlocks)),
    fullBudget,row=>row.plan.entities.length);
    const results=await mapWork(finals,6,async row=>{
        const observation=await measure(row,row.flight?{additionalLandingIds:[row.flight.to]}:{});
        return {...row,observation};
    });
    assert(expansions<=settings.expansionBudget&&shortTrials+results.length<=settings.bulletBudget);
    const passing=results.filter(capture).sort((a,b)=>b.observation.time_s-a.observation.time_s);
    for(const row of passing){
        assert.equal(row.observation.witness.length,row.plan.visits.length-2);
        assert.equal(new Set(row.plan.entities.map(e=>Math.round(e.center_mm[2]/48))).size,layer);
        assert(fitsStock(row.plan.entities,inventory));
    }
    return {elapsed_s:(performance.now()-started)/1000,expansions,ranked,shortTrials,fullTrials:results.length,
        passing:passing.length,time_s:passing[0]?.observation.time_s??null,maxGeometryBlocks:Math.max(0,...[...closed.values()].map(r=>r.plan.entities.length)),
        maxPassingBlocks:Math.max(0,...passing.map(r=>r.plan.entities.length)),
        passing15:passing.filter(r=>r.plan.entities.length===15).length,passing16:passing.filter(r=>r.plan.entities.length===16).length,
        best:passing[0]??null,shortEvidence:testedShort,trialEvidence:results.map(({layout,plan,observation})=>({layout,plan,observation}))};
}
const pairs=new Array(control.rows.length);
let next=0;
await Promise.all(Array.from({length:2},async()=>{
    const ranker=await startGravityRanker(checkpoint);
    try{
        while(next<pairs.length){
            const i=next++,reference=control.rows[i],{extra,seed}=reference;
            const file=resolve(out,'rounds',extra.join('-')+'-'+seed+'.json');
            if(existsSync(file)){
                const hit=read(file);
                if(hit.signature===signature){pairs[i]=hit;continue;}
            }
            const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
            for(const n of extra)inventory[n]++;
            const two=await run(2,reference,inventory,ranker),three=await run(3,reference,inventory,ranker);
            const deferred={layers:{2:two,3:three},time_s:Math.max(two.time_s??0,three.time_s??0)||null};
            pairs[i]={signature,extra,seed,control:reference.new,deferred};
            writeFileSync(file+'.tmp',JSON.stringify(pairs[i])+'\n');
            renameSync(file+'.tmp',file);
            console.log(JSON.stringify({extra,seed,two:[two.time_s,two.maxGeometryBlocks,two.maxPassingBlocks],
                three:[three.time_s,three.maxGeometryBlocks,three.maxPassingBlocks],short:three.shortTrials}));
        }
    }finally{ranker.close();}
}));
const mean=values=>values.length?values.reduce((a,b)=>a+b,0)/values.length:null;
const stats=Object.fromEntries(['control','deferred'].map(arm=>{
    const selected=pairs.map(row=>row[arm].time_s).filter(Number.isFinite);
    const layers=Object.fromEntries([2,3].map(layer=>{
        const rows=pairs.map(row=>row[arm].layers[layer]),times=rows.map(row=>row.time_s).filter(Number.isFinite);
        return [layer,{successful:times.length,mean_s:mean(times),maxPassingBlocks:Math.max(0,...rows.map(row=>row.maxPassingBlocks??0)),
            casesWith15:rows.filter(row=>row.passing15>0).length,casesWith16:rows.filter(row=>row.passing16>0).length,
            ...(arm==='deferred'?{maxGeometryBlocks:Math.max(0,...rows.map(row=>row.maxGeometryBlocks)),
                meanExpansions:mean(rows.map(row=>row.expansions)),meanShortTrials:mean(rows.map(row=>row.shortTrials)),
                meanFullTrials:mean(rows.map(row=>row.fullTrials)),meanElapsed_s:mean(rows.map(row=>row.elapsed_s))}:{})}];
    }));
    return [arm,{layers,successful:selected.length,meanCombined_s:mean(selected),longest_s:Math.max(...selected)}];
}));
const differences=pairs.map(row=>(row.deferred.time_s??0)-(row.control.time_s??0));
const paired={deferredWins:differences.filter(d=>d>1e-10).length,controlWins:differences.filter(d=>d< -1e-10).length,
    ties:differences.filter(d=>Math.abs(d)<=1e-10).length};
writeFileSync(resolve(out,'search-comparison.json'),JSON.stringify({signature,settings,stats,paired,actualBulletCalls,pairs},null,2)+'\n');
console.log(JSON.stringify({stats,paired,actualBulletCalls}));
