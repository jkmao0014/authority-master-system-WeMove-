import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {alignedModes} from './lib/rendered-forward-pose3d-v3.mjs';
import {naturalDropActions,groundSuccessors,topGrooveModes,supportVariants,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {quaternion} from './lib/rendered-two-layer-plans-v1.mjs';
import {bearing} from './lib/rendered-reverse-descent-v3.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const platform=resolve(PROJECT_ROOT,'../..');
const output=resolve(platform,'output/gravity-start-dataset-v3');
const prev=resolve(platform,'output/gravity-start-dataset-v2/bullet-samples.json');
const source=JSON.parse(readFileSync(prev,'utf8'));
const area={cols:12,rows:12};
const extraStocks=[['3','4','12'],['4','9','11'],['2','4','10'],['4','5','6'],['3','4','8'],['4','7','9']];
const stocks=extraStocks.map(extra=>{
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const v of extra)inventory[v]++;
    return {extra,inventory,kit:searchKit(inventory)};
});
const starts=new Map();
for(const row of source.samples){
    if(row.observation.status!=='success'||row.plan.entities.length>5)continue;
    const entities=row.plan.entities.filter(e=>['source','receiver','support'].includes(e.id));
    const visits=row.plan.visits.slice(0,2);
    if(entities.length!==3||visits[1].id!=='receiver')continue;
    const key=geometryKey({entities,visits});
    if(!starts.has(key))starts.set(key,{entities,visits,opening:row.opening});
}
assert(starts.size>0);
const occupy=(entities,p)=>entities.some(e=>e.center_mm.every((n,i)=>Math.abs(n-p[i])<.02));
const keyForState=s=>geometryKey({entities:s.entities,visits:s.visits});
const proposals=new Map();
function supported(states,variants,inventory){
    const pending=states.entities.filter(e=>e.center_mm[2]>24).flatMap(e=>
        [24,72].filter(z=>z<e.center_mm[2]).map(z=>[...e.center_mm.slice(0,2),z]));
    const entities=[...states.entities];
    for(const p of pending){
        if(occupy(entities,p))continue;
        const v=variants.find(v=>fitsStock([...entities,{model:v.model},{model:'MK'}],inventory));
        if(!v)return null;
        entities.push({...v,id:'base-'+entities.length,center_mm:p,quaternion_xyzw:quaternion(v.r)});
    }
    return {...states,entities};
}
for(const [index,start] of [...starts.values()].entries()){
    for(const [stockIndex,stock] of stocks.entries()){
        const {inventory,kit,extra}=stock;
        const sourceAndReceiver=start.entities.map(e=>({...e,center_mm:e.center_mm.map((x,i)=>i===2?x+48:x)}));
        const prefix={...start,entities:sourceAndReceiver,inventory};
        const base=supportVariants(inventory);
        const alternatives=base.filter(v=>v.model!=='1');
        const offset=(index+stockIndex)%alternatives.length;
        const variants=[base[0],...alternatives.slice(offset),...alternatives.slice(0,offset)];
        const bridges=alignedModes(prefix,topGrooveModes()).filter(x=>!x.alreadyPlaced&&
            Math.abs(x.entity.center_mm[2]-72)<.02&&bearing(x.entity,'bottom').passed)
            .map(x=>({...prefix,entities:[...prefix.entities,x.entity],visits:[...prefix.visits,x.visit]}));
        for(const elevated of [prefix,...bridges]){
            if(elevated.entities.some(e=>!bearing(e,'bottom').passed))continue;
            const raised=supported(elevated,variants,inventory);
            if(!raised)continue;
            for(const action of naturalDropActions(raised,area,{entrySpeedMps:1.3})){
                for(const route of [action.state,...groundSuccessors(action.state,area).slice(0,3)]){
                    const signature=keyForState(route);
                    if(proposals.has(signature))continue;
                    const n=route.visits.length, receiver=route.entities.find(e=>e.id===action.flight.to);
                    if(route.entities.some(e=>e.center_mm.some(x=>Math.abs(x-(24+48*Math.round((x-24)/48)))>.02)))continue;
                    const key=stable([index,stockIndex,n,receiver.model,action.flight.receiverInput,action.flight.receiverOutput,
                        raised.visits.length===2]);
                    proposals.set(signature,{route,kit,extra,flight:action.flight,bucket:key,layout:signature});
                }
            }
        }
    }
}
const buckets=new Map();
for(const row of [...proposals.values()].sort((a,b)=>sha('pilot:'+a.layout).localeCompare(sha('pilot:'+b.layout)))){
    if(!buckets.has(row.bucket))buckets.set(row.bucket,[]);
    buckets.get(row.bucket).push(row);
}
const picked=[],seen=new Set();
const {WTrack}=renderedCatalog();
for(let round=0;picked.length<160;round++){
    let more=false;
    for(const rows of buckets.values()){
        const row=rows[round];if(!row)continue;
        more=true;
        const candidate=closeGravityState(row.route,area,row.kit);
        if(!candidate)continue;
        const {plan,scheme}=candidate.geometry;
        const layout=geometryKey(plan);
        if(seen.has(layout))continue;
        seen.add(layout);
        assert.deepEqual([...new Set(plan.entities.map(e=>e.center_mm[2]))].sort((a,b)=>a-b),[24,72,120]);
        const named=WTrack.validate({...scheme,name:'三层零初速 · '+plan.entities.length+'块',
            description:'12号从第三层静止释放，经第二层4号，随后落到第一层并进入MK。'});
        picked.push({plan,scheme:named,layout,extra:row.extra,flight:row.flight});
        if(picked.length===160)break;
    }
    if(!more)break;
}
console.log(JSON.stringify({starts:starts.size,proposals:proposals.size,evaluating:picked.length}));
assert(picked.length>0);
let next=0;
await Promise.all(Array.from({length:Math.min(8,picked.length)},async()=>{
    while(next<picked.length){
        const row=picked[next++];
        row.observation=await measureGravity(row,{additionalLandingIds:[row.flight.to]});
    }
}));
const successes=picked.filter(x=>x.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s);
mkdirSync(output,{recursive:true});
writeFileSync(resolve(output,'three-layer-pilot.json'),JSON.stringify({physicsRevision:source.physicsRevision,
    starts:starts.size,proposals:proposals.size,samples:picked})+'\n');
if(successes.length)writeFileSync(resolve(output,'three-layer-best.json'),JSON.stringify(successes[0].scheme,null,2)+'\n');
console.log(JSON.stringify({candidates:picked.length,passes:successes.length,
    best:successes[0]?{time:successes[0].observation.time_s,blocks:successes[0].plan.entities.length}:null,
    failures:Object.fromEntries([...new Set(picked.map(x=>x.observation.status))].map(status=>[status,picked.filter(x=>x.observation.status===status).length]))}));

