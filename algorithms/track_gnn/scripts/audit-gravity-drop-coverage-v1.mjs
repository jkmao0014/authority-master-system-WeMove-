import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gravityThreeLayerOpenings,gravityThreeLayerMiddleExtensions,designGravityThreeLayer} from './lib/gravity-three-layer-search-v1.mjs';
import {naturalDropActions,groundSuccessors} from './lib/two-layer-natural-drop.mjs';
import {measureGravity,closeGravityState} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {planScheme,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'),out=resolve(root,'output/gravity-start-drop-pruning-audit');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const previous=resolve(root,'output/gravity-start-short-ablation-v1');
const historical=read(resolve(previous,'search-protocol.json'));
const checkpoint=resolve(root,'output/gravity-start-gcn-full-v1/model.pt');
assert.equal(sha(readFileSync(checkpoint)),historical.checkpoints.full);
mkdirSync(out,{recursive:true});
const area=historical.area,extra=[8,10,10];
const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
for(const n of extra)inventory[n]++;
const kit=searchKit(inventory);
const ball={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
const {WTrack}=renderedCatalog(),key=geometryKey;
const last=s=>s.visits.at(-1);
const body=(s,id)=>s.entities.find(e=>e.id===id);
// The original mixed selector rejected every sampled quarter-arc.
const legacyOnly=step=>last(step.state).kind!=='quarter-arc';
const stages=[],recorded=[];
const ranker=await startGravityRanker(checkpoint);
try{
    for(const seed of historical.seeds){
        const old=read(resolve(previous,'rounds',extra.join('-')+'-'+seed+'-full.json'));
        const frozen=new Map(old.evidence.map(r=>[r.layout,r]));
        const trace=[];
        const result=await designGravityThreeLayer({inventory,area,budget:historical.budget,beamWidth:historical.beamWidth,seed},{
            ranker,landingPolicy:'mixed',allowLanding:legacyOnly,trace:x=>trace.push(x),measure:r=>{
                const prior=frozen.get(r.layout);assert(prior,'Replay differed from original experiment');
                assert.equal(JSON.stringify(r.plan),JSON.stringify(prior.plan));
                return prior.observation;
            },
        });
        assert.deepEqual(JSON.parse(JSON.stringify(result.evidence)),old.evidence);
        stages.push({seed,trace,phases:result.phases,simulations:result.simulations});
    }
}finally{ranker.close();}
const existing=gravityThreeLayerOpenings(inventory,area);
const qualified=[];
for(let i=0;i<existing.length;i+=8){
    const results=await Promise.all(existing.slice(i,i+8).map(async state=>{
        const id='drop-audit-'+key(state).slice(0,20);
        const scheme=WTrack.validate({...planScheme({...state,id,title:'第二次落差复盘开局'}),kit,ball,finish:null,connections:[]});
        const obs=await measureGravity({plan:state,scheme});
        return {state,observation:obs};
    }));
    qualified.push(...results.filter(r=>r.observation.witness.some(v=>v.id==='receiver')).map(r=>r.state));
}
console.log(JSON.stringify({openings:existing.length,physicallyQualified:qualified.length}));
const opens=qualified.flatMap(state=>{
    const middle=gravityThreeLayerMiddleExtensions({state,midCount:0},area)
        .filter(r=>['2','3','4','7','8','10','11'].includes(body(r.state,last(r.state).id).model));
    const strata=new Map();
    for(const {state} of middle.sort((a,b)=>key(a.state).localeCompare(key(b.state)))){
        const v=last(state),p=body(state,v.id),exit=worldPort(p,v.output);
        const bucket=stable([p.model,exit.normal]);
        if(!strata.has(bucket))strata.set(bucket,state);
    }
    return [state,...[...strata.values()].slice(0,16)];
});
const baselineKeys=new Set(),arcKeys=new Set(),populations={legacy:new Map(),missingArc:new Map()};
for(const state of opens){
    const input={entrySpeedMps:1.3};
    const legacy=naturalDropActions(state,area,input).filter(legacyOnly);
    const old=new Set(legacy.map(r=>key(r.state)));
    for(const row of legacy){
        const id=key(row.state);baselineKeys.add(id);
        if(!populations.legacy.has(id))populations.legacy.set(id,{...row,id,parentKey:key(state)});
    }
    for(const row of naturalDropActions(state,area,{...input,receiverKind:'quarter-arc'})){
        const id=key(row.state);
        if(old.has(id))continue;
        arcKeys.add(id);
        if(!populations.missingArc.has(id))populations.missingArc.set(id,{...row,id,parentKey:key(state)});
    }
}
writeFileSync(resolve(out,'before-traces.json'),JSON.stringify({stages,qualified:qualified.map(key),baselineKeys:baselineKeys.size,arcKeys:arcKeys.size})+'\n');
console.log(JSON.stringify({parents:opens.length,baseline:baselineKeys.size,omittedCurves:arcKeys.size}));
function selectProbes(rows,limit){
    const groups=new Map();
    for(const row of [...rows].sort((a,b)=>sha(a.id).localeCompare(sha(b.id)))){
        const e=body(row.state,row.flight.to),launch=body(row.state,row.flight.from);
        const group=stable([row.state.opening,launch.model,e.model,row.state.visits.length,e.center_mm.map((x,i)=>x-launch.center_mm[i])]);
        if(!groups.has(group))groups.set(group,[]);
        groups.get(group).push(row);
    }
    const output=[];
    for(let i=0;output.length<limit;i++){
        const next=[...groups.values()].map(g=>g[i]).filter(Boolean);
        if(!next.length)break;
        output.push(...next.slice(0,limit-output.length));
    }
    return output;
}
const seen=new Set();
async function probe(rows,label,budget){
    const picked=[];
    for(const row of selectProbes(rows,rows.length)){
        if(picked.length>=budget)break;
        const g=closeGravityState(row.state,area,kit);
        if(!g)continue;
        const layout=key(g.geometry.plan);
        if(seen.has(layout))continue;
        seen.add(layout);
        picked.push({...row,...g.geometry,layout,group:label});
    }
    for(let i=0;i<picked.length;i+=8)
        await Promise.all(picked.slice(i,i+8).map(async r=>{
            r.observation=await measureGravity(r,{additionalLandingIds:[r.flight.to]});
        }));
    recorded.push(...picked);
    console.log(JSON.stringify({label,tried:picked.length,caught:picked.filter(r=>r.observation.witness.some(x=>x.id===r.flight.to)).length,
        success:picked.filter(r=>r.observation.status==='success').length}));
    return picked;
}
const legacy=await probe([...populations.legacy.values()],'legacy',72);
const arcs=await probe([...populations.missingArc.values()],'missing-arc',90);
for(const [name,group] of [['legacy',legacy],['missing-arc',arcs]]){
    const near=group.filter(r=>r.observation.witness.some(w=>w.id===r.flight.to));
    const rows=near.flatMap(r=>groundSuccessors(r.state,area).map(state=>({...r,state,id:key(state)})));
    await probe(rows,name+'-extension',48);
}
writeFileSync(resolve(out,'direct-probe.json'),JSON.stringify({inventory,area,results:recorded})+'\n');

