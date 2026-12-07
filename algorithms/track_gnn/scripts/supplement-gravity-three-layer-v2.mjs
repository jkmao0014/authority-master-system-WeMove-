import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {alignedModes} from './lib/rendered-forward-pose3d-v3.mjs';
import {groundSuccessors,naturalDropActions,topGrooveModes,supportVariants,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {quaternion} from './lib/rendered-two-layer-plans-v1.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'),base=resolve(root,'output/gravity-start-dataset-v3');
const output=resolve(root,'output/gravity-start-three-layer-v2');
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const pilot=read(resolve(base,'three-layer-pilot.json'));
const info=read(resolve(base,'dataset-summary.json'));
const original=new Set(pilot.samples.map(r=>r.layout));
const holdouts=new Set(info.heldOutKits.map(id=>{
    const inventory=info.inventories[id].inventory;
    return stable(Object.entries(inventory).flatMap(([model,n])=>Array(n-1).fill(model.replace('.glb','')))
        .sort((a,b)=>Number(a)-Number(b)));
}));
const models=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const virtual=Object.fromEntries(models.map(m=>[m,['1','MK'].includes(m)?1:4]));
const stocks=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c].map(String);
    if(holdouts.has(stable(extra)))continue;
    const inventory=Object.fromEntries(models.map(m=>[m,1]));
    for(const m of extra)inventory[m]++;
    stocks.push({extra,inventory});
}
const area={cols:12,rows:12},memo=new Map(),stockUses=new Map();
function stockOptions(entities){
    const counts=Object.fromEntries(models.map(m=>[m,0]));
    for(const body of entities)counts[body.model]++;
    counts.MK++;
    const need=models.filter(m=>counts[m]>1).map(m=>[m,counts[m]]);
    if(entities.length>=16||need.reduce((n,[,count])=>n+count-1,0)>3)return [];
    const key=stable(need);
    if(!memo.has(key))memo.set(key,stocks.filter(p=>need.every(([m,count])=>p.inventory[m]>=count)));
    return memo.get(key);
}
const same=(a,b)=>a.every((x,i)=>Math.abs(x-b[i])<.02);
const body=(state,id)=>state.entities.find(e=>e.id===id);
const last=state=>state.visits.at(-1);
const fit=entities=>entities.every(e=>e.center_mm.every(n=>Math.abs(n-24-48*Math.round((n-24)/48))<.02)
    &&e.center_mm[0]>=24&&e.center_mm[0]<=552&&e.center_mm[1]>=-552&&e.center_mm[1]<=-24);
const aboveCatch=row=>row.plan.visits.findIndex(v=>v.id===row.flight.to);
const throughCatch=row=>row.observation.witness.some(v=>v.id===row.flight.to);
const traversed=row=>row.observation.witness.length===row.plan.visits.length-2;
const refresh=(row,visitCount)=>{
    const visits=row.plan.visits.slice(0,visitCount),from=row.plan.visits[0];
    const wanted=new Set(visits.map(v=>v.id)),routeIds=new Set(row.plan.visits.map(v=>v.id));
    const parentBodies=row.plan.entities.filter(e=>wanted.has(e.id)&&e.center_mm[2]>24);
    const entities=row.plan.entities.filter(e=>wanted.has(e.id)||(!routeIds.has(e.id)
        &&parentBodies.some(p=>p.center_mm[2]>e.center_mm[2]&&same(p.center_mm.slice(0,2),e.center_mm.slice(0,2)))));
    const dx=168-body(row.plan,from.id).center_mm[0];
    return {entities:entities.map(e=>({...e,center_mm:e.center_mm.map((x,i)=>i===0?x+dx:x)})),visits,inventory:virtual};
};
const flightOf=(flight,state)=>({...flight,receiverCenter_mm:body(state,flight.to).center_mm});
const modes=topGrooveModes(),supports=supportVariants(virtual);
const seen=new Set(original),parts=new Map();
const dataFile=resolve(output,'bullet-samples.json');
mkdirSync(output,{recursive:true});
const saved=existsSync(dataFile)?read(dataFile):null;
if(saved)assert.equal(saved.physicsRevision,pilot.physicsRevision);
for(const r of saved?.samples??[]){
    assert(!seen.has(r.layout));seen.add(r.layout);
    const key=stable(r.extra);stockUses.set(key,(stockUses.get(key)??0)+1);
}
const all=[...saved?.samples??[]],stages=[...saved?.stages??[]];
function shape(plan){
    const source=body(plan,plan.visits[0].id).center_mm;
    return stable(plan.visits.map(v=>body(plan,v.id).center_mm.map((x,i)=>Math.round((x-source[i])/48))));
}
function transfer(row){
    const route=row.plan.visits.slice(0,aboveCatch(row)+1);
    return stable(route.map(v=>{const e=body(row.plan,v.id);return [e.model,e.r,v.input,v.output];}));
}
function add(state,flight){
    if(!fit(state.entities)||!stockOptions(state.entities).length)return;
    const key=geometryKey(state),tail=last(state),upper=body(state,flight.from);
    if(parts.has(key))return;
    const structure=shape(state),catcher=body(state,flight.to);
    parts.set(key,{state,flight,key,tie:sha('three2:'+key),
        family:stable([upper.model,catcher.model,body(state,tail.id).model,structure])});
}
function queueWithTails(state,flight,limit=0){
    add(state,flight);
    if(!limit)return;
    const groups=new Set();
    for(const next of groundSuccessors(state,area)){
        const v=last(next),key=stable([body(next,v.id).model,shape(next)]);
        if(groups.has(key))continue;
        groups.add(key);
        add(next,flight);
        if(groups.size>=limit)break;
    }
}
function balanced(rows,limit){
    const buckets=new Map(),picked=[];
    for(const row of rows){
        if(!buckets.has(row.family))buckets.set(row.family,[]);
        buckets.get(row.family).push(row);
    }
    for(let i=0;picked.length<limit;i++){
        let more=false;
        for(const bucket of buckets.values()){
            if(!bucket[i])continue;
            more=true;picked.push(bucket[i]);
            if(picked.length===limit)break;
        }
        if(!more)break;
    }
    return picked;
}
async function measureStage(stage,limit){
    const proposals=[...parts.values()].sort((a,b)=>a.tie.localeCompare(b.tie));
    parts.clear();
    if(stages.some(s=>s.stage===stage))return;
    const rows=[];
    for(const {state,flight,key} of balanced(proposals,proposals.length)){
        const pool=stockOptions(state.entities).reduce((best,p)=>{
            const n=stockUses.get(stable(p.extra))??0;
            return best===null||n<best.n?{p,n}:best;
        },null)?.p;
        if(!pool)continue;
        const {inventory,extra}=pool;
        const candidate=closeGravityState({...state,inventory},area,searchKit(inventory),key);
        if(!candidate)continue;
        const {plan,scheme}=candidate.geometry,layout=geometryKey(plan);
        if(seen.has(layout))continue;
        seen.add(layout);
        assert(fitsStock(plan.entities,inventory));
        assert.equal(new Set(plan.entities.map(e=>stable(e.center_mm))).size,plan.entities.length);
        assert.deepEqual([...new Set(plan.entities.map(e=>e.center_mm[2]))].sort((a,b)=>a-b),[24,72,120]);
        const ids=plan.visits.map(v=>v.id);
        assert.equal(ids.indexOf(flight.to),ids.indexOf(flight.from)+1);
        const posed=Object.fromEntries(plan.entities.map(e=>[stable(e.center_mm),e]));
        for(const e of plan.entities)if(e.center_mm[2]>24)assert(posed[stable([e.center_mm[0],e.center_mm[1],e.center_mm[2]-48])]);
        rows.push({layout,plan,scheme:{...scheme,name:'三层零初速 · '+plan.entities.length+'块',
            description:'12号从第三层静止释放，经第二层4号接球，随后落到第一层并进入MK。'},flight:flightOf(flight,state),extra,stage});
        const stock=stable(extra);stockUses.set(stock,(stockUses.get(stock)??0)+1);
        if(rows.length===limit)break;
    }
    let cursor=0;
    await Promise.all(Array.from({length:Math.min(8,rows.length)},async()=>{
        while(cursor<rows.length){
            const row=rows[cursor++];
            row.observation=await measureGravity(row,{additionalLandingIds:[row.flight.to]});
        }
    }));
    all.push(...rows);
    const summary={stage,simulated:rows.length,passed:rows.filter(x=>x.observation.status==='success').length,
        crossedSecondCatch:rows.filter(throughCatch).length,censored:rows.filter(x=>x.observation.status==='censored').length};
    stages.push(summary);
    writeFileSync(dataFile,JSON.stringify({physicsRevision:pilot.physicsRevision,stages,samples:all})+'\n');
    console.log(JSON.stringify(summary));
}

const pilotParents=pilot.samples.filter(throughCatch);
const verified=new Map(),upperParents=new Map();
for(const r of pilotParents){
    const i=aboveCatch(r);
    const pre=refresh(r,i+1);
    queueWithTails(pre,flightOf(r.flight,pre),12);
    const key=geometryKey(refresh(r,i));
    if(!verified.has(key))verified.set(key,refresh(r,i));
    const prefix=refresh(r,2),baseKey=geometryKey(prefix);
    if(!upperParents.has(baseKey))upperParents.set(baseKey,prefix);
}
console.log(JSON.stringify({initialWitnesses:pilotParents.length,openingGeometries:upperParents.size}));
await measureStage('keep-verified-transfer',80);
for(const upper of verified.values()){
    for(const step of naturalDropActions(upper,area,{entrySpeedMps:1.3}))queueWithTails(step.state,step.flight,3);
}
await measureStage('vary-catcher',90);
for(const prefix of upperParents.values()){
    const variants=new Set();
    for(const option of alignedModes(prefix,modes)){
        const p=option.entity.center_mm;
        if(option.alreadyPlaced||p[2]!==72)continue;
        const category=stable([option.entity.model,option.visit.kind,option.visit.input,option.visit.output]);
        if(variants.has(category))continue;
        variants.add(category);
        for(const support of supports){
            const lower=[p[0],p[1],24];
            if(!prefix.entities.some(e=>same(e.center_mm,lower))){
                const base={...support,id:'bridge-foot',center_mm:lower,quaternion_xyzw:quaternion(support.r)};
                const state={...prefix,entities:[...prefix.entities,option.entity,base],visits:[...prefix.visits,option.visit]};
                if(!stockOptions(state.entities).length)continue;
                for(const step of naturalDropActions(state,area,{entrySpeedMps:1.3}))queueWithTails(step.state,step.flight,1);
                break;
            }
        }
    }
}
await measureStage('vary-middle-connector',100);

for(let blocks=8;blocks<=16;blocks++){
    if(stages.some(s=>s.stage==="extend-"+blocks))continue;
    const parents=[...pilotParents,...all.filter(r=>r.observation.status==='success'||(throughCatch(r)&&traversed(r)))]
        .filter(r=>r.plan.entities.length===blocks-1);
    const selections=new Set();
    for(const row of parents.sort((a,b)=>(b.observation.time_s??0)-(a.observation.time_s??0))){
        const key=stable([transfer(row),shape(row.plan)]);
        if(selections.has(key))continue;
        selections.add(key);
        const state=refresh(row,row.plan.visits.length-1);
        queueWithTails(state,flightOf(row.flight,state),10);
        if(selections.size>=40)break;
    }
    await measureStage('extend-'+blocks,70);
}
const success=all.filter(x=>x.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s);
if(success.length){
    const biggest=[...success].sort((a,b)=>b.plan.entities.length-a.plan.entities.length||b.observation.time_s-a.observation.time_s)[0];
    for(const [name,row] of [['longest-time',success[0]],['most-blocks',biggest]]){
        const repeat=await measureGravity(row,{additionalLandingIds:[row.flight.to]});
        assert.deepEqual(repeat,row.observation);
        writeFileSync(resolve(output,name+'.json'),JSON.stringify(row.scheme,null,2)+'\n');
    }
}
console.log(JSON.stringify({total:all.length,passes:success.length,best:success[0]?.observation.time_s,maxBlocks:Math.max(0,...success.map(x=>x.plan.entities.length))}));

