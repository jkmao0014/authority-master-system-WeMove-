import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {gravityThreeLayerOpenings,gravityThreeLayerMiddleExtensions} from './lib/gravity-three-layer-search-v1.mjs';
import {groundSuccessors,naturalDropActions,supportVariants} from './lib/two-layer-natural-drop.mjs';
import {measureGravity,closeGravityState} from './lib/gravity-start-search-v1.mjs';
import {groupGravityCandidates,geometryKey,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {planScheme,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const prior=resolve(root,'output/gravity-start-opening-supplement-v1');
const out=resolve(root,'output/gravity-start-branch-supplement-v1');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const data=p=>read(resolve(root,'output',p));
const old=read(resolve(prior,'dataset-summary.json'));
const two=data('gravity-start-dataset-v3/dataset-summary.json');
const three=data('gravity-start-three-layer-gnn-v2/dataset-summary.json');
const originalTest=data('gravity-start-three-layer-beam-ablation/protocol.json');
const freshTest=data('gravity-start-gcn-opening-v1/protocol.json');
assert([two,three,originalTest,freshTest].every(x=>x.physicsRevision===revision));
assert.equal(old.settings.revision,revision);
const stockKey=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
const reserved=new Set([...old.settings.extras,...originalTest.stocks,...freshTest.stocks].map(stockKey));
for(const row of Object.values(two.inventories)){
    reserved.add(stockKey(Object.entries(row.inventory).flatMap(([id,n])=>Array(n-1).fill(id.replace('.glb','')))));
}
for(const p of ['gravity-start-dataset-v3/bullet-samples.json','gravity-start-dataset-v3/three-layer-pilot.json','gravity-start-three-layer-v2/bullet-samples.json']){
    for(const row of data(p).samples)reserved.add(stockKey(row.extra));
}
const heldFamilies=new Set(['validation','test'].flatMap(s=>three.splits[s].families));
const heldPaperLayouts=new Set([two.split,three.splits].flatMap(split=>['validation','test'].flatMap(s=>split[s].layouts)));
const stocks=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];
    if(!reserved.has(stockKey(extra)))stocks.push(extra);
}
const samplingSeed='20261203';
stocks.sort((a,b)=>sha(samplingSeed+':'+stockKey(a)).localeCompare(sha(samplingSeed+':'+stockKey(b))));
const extras=[2,3].flatMap(n=>stocks.filter(s=>new Set(s).size===n).slice(0,3));
assert.equal(extras.length,6);
const inventoryOf=extra=>{
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const n of extra)inventory[n]++;
    return inventory;
};
const area={cols:12,rows:12},budget=12,perKind=6;
const protocol={revision,area,budget,perKind,samplingSeed,extras,heldFamilies:[...heldFamilies].sort(),prior:old.files.train,
    geometryLibrarySha256:sha(readFileSync(new URL('./lib/gravity-three-layer-search-v1.mjs',import.meta.url)))};
const signature=sha(stable(protocol));
mkdirSync(resolve(out,'evidence'),{recursive:true});
const save=(path,text)=>{
    const temp=path+'.tmp';writeFileSync(temp,text);renameSync(temp,path);
};
const json=(name,value)=>save(resolve(out,name),JSON.stringify(value,null,2)+'\n');

const body=(state,id)=>state.entities.find(e=>e.id===id);
const visitOf=state=>state.visits.at(-1);
const direction=state=>{
    const v=visitOf(state),b=body(state,v.id);
    return [worldPort(b,v.input).normal,worldPort(b,v.output).normal];
};
const lane=state=>{
    const v=visitOf(state),b=body(state,v.id),[start,end]=direction(state);
    return stable([b.model,start,end]);
};
const score=state=>{
    const [start,end]=direction(state);
    return -start.reduce((n,x,i)=>n+x*end[i],0);
};
const layoutKey=state=>geometryKey(state);
const order=(a,b)=>b.score-a.score||a.tie.localeCompare(b.tie);
function rank(rows){
    const unique=new Map();
    for(const row of rows){
        const key=layoutKey(row.state);
        if(!unique.has(key))unique.set(key,{...row,key,tie:sha(samplingSeed+':'+key),score:score(row.state)});
    }
    return [...unique.values()].sort(order);
}
function diverse(rows){
    const buckets=new Map();
    for(const row of rows){
        const k=lane(row.state);
        if(!buckets.has(k))buckets.set(k,[]);
        buckets.get(k).push(row);
    }
    return Array.from({length:Math.max(0,...[...buckets.values()].map(x=>x.length))},(_,i)=>
        [...buckets.values()].map(x=>x[i]).filter(Boolean)).flat();
}
const memo=new Map();
let physicalCalls=0;
async function measure(entry,options){
    const {scheme,plan}=entry;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,
        options??{},plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(key)){
        physicalCalls++;
        memo.set(key,measureGravity(entry,options).catch(error=>{memo.delete(key);throw error;}));
    }
    return memo.get(key);
}
const {WTrack}=renderedCatalog();
async function probeOpening(state){
    const key=layoutKey(state),plan=planScheme({...state,id:'branch-parent-'+key.slice(0,20),title:'验证第一次接球'});
    const scheme=WTrack.validate({...plan,finish:null,connections:[],
        ball:{radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05}});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    const observation=await measure({plan:state,scheme});
    return observation.witness.some(w=>w.id===state.visits[1].id)?{key,state,observation}:null;
}
const allowed=step=>{
    const {state,flight}=step;
    const before=state.visits.slice(0,state.visits.findIndex(v=>v.id===flight.to));
    return !heldFamilies.has(before.map(v=>body(state,v.id).model).join('→'));
};
const drops=state=>naturalDropActions(state,area,{entrySpeedMps:1.3}).filter(allowed);
const atSecondCatch=row=>row.observation.witness.some(v=>v.id===row.flight.to);
const physicsOrder=(a,b)=>Number(b.observation.status==='success')-Number(a.observation.status==='success')
    ||Number(atSecondCatch(b))-Number(atSecondCatch(a))
    ||b.observation.witness.length-a.observation.witness.length
    ||(b.observation.time_s??0)-(a.observation.time_s??0)||order(a,b);

async function follow(action,kit){
    const start=action.kind==='drop-now'?[action]:drops(action.state);
    const trials=[],seen=new Set();
    const grounding=rows=>rows.flatMap(row=>groundSuccessors(row.state,area).map(state=>({state,flight:row.flight})));
    async function test(entries,cap){
        const next=[];
        for(const item of diverse(rank(entries))){
            if(next.length>=cap)break;
            const result=closeGravityState(item.state,area,kit,item.key);
            if(!result)continue;
            const {plan,scheme}=result.geometry,layout=geometryKey(plan);
            if(seen.has(layout))continue;
            assert(!heldPaperLayouts.has(layout));
            seen.add(layout);
            next.push({...item,plan,scheme,layout});
        }
        await Promise.all(next.map(async row=>{
            row.observation=await measure(row,{additionalLandingIds:[row.flight.to]});
        }));
        trials.push(...next);
        return next.sort(physicsOrder);
    }
    // Reserve room for trying longer lower routes, even when a branch can
    // generate many distinct immediate ways to land.
    const short=await test(start,3);
    const lower=await test(grounding(short.slice(0,3)),5);
    await test(grounding(lower.slice(0,3)),budget-trials.length);
    if(trials.length<budget){
        const other=await test(start,budget-trials.length);
        if(trials.length<budget)await test(grounding([...lower,...other].sort(physicsOrder)),budget-trials.length);
    }
    assert(trials.length<=budget);
    const witnessed=trials.filter(atSecondCatch);
    const passing=trials.filter(row=>row.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s);
    const censored=trials.filter(row=>row.observation.status==='censored').length;
    const best=passing[0];
    return {probes:trials.length,censored,catchPassed:witnessed.length,endPassed:passing.length,
        best:best?{plan:best.plan,scheme:best.scheme,layout:best.layout,flight:best.flight,observation:best.observation}:null,
        evidence:trials.map(({plan,layout,flight,observation})=>({layout,plan,flight,observation}))};
}
function actionsFor(parent,supports){
    const direct=diverse(rank(drops(parent).map(step=>({...step,kind:'drop-now'})))).slice(0,perKind);
    const middle=gravityThreeLayerMiddleExtensions({state:parent,midCount:0},area,supports)
        .filter(row=>drops(row.state).length).map(row=>({...row,kind:'extend-middle'}));
    return [...direct,...diverse(rank(middle)).slice(0,perKind)];
}
function isKnown(row){
    return row.followup.catchPassed>0||
        (row.followup.probes===budget&&row.followup.censored===0);
}
const all=[];
for(const extra of extras){
    const path=resolve(out,'evidence',extra.join('-')+'.json');
    if(existsSync(path)){
        const saved=read(path);
        assert.equal(saved.signature,signature);
        all.push(...saved.groups);
        continue;
    }
    const inventory=inventoryOf(extra),kit=searchKit(inventory),supports=supportVariants(inventory);
    const openings=gravityThreeLayerOpenings(inventory,area,supports);
    const parents=[];
    for(let i=0;i<openings.length;i+=8)
        parents.push(...(await Promise.all(openings.slice(i,i+8).map(probeOpening))).filter(Boolean));
    assert(parents.length>0);
    const groups=[];
    for(const parent of parents){
        const selected=actionsFor(parent.state,supports);
        assert.deepEqual(Object.fromEntries(['drop-now','extend-middle'].map(kind=>[kind,selected.filter(a=>a.kind===kind).length])),
            {'drop-now':perKind,'extend-middle':perKind});
        const outcomes=[];
        for(let i=0;i<selected.length;i+=2){
            outcomes.push(...await Promise.all(selected.slice(i,i+2).map(async row=>({
                ...row,labelId:sha(stable([parent.key,row.key,inventory])),followup:await follow(row,kit),
            }))));
        }
        groups.push({...parent,extra,actions:outcomes});
    }
    save(path,JSON.stringify({signature,extra,groups})+'\n');
    all.push(...groups);
    const measured=groups.flatMap(g=>g.actions);
    console.log(JSON.stringify({extra,groups:groups.length,actions:measured.length,
        caught:measured.filter(a=>a.followup.catchPassed>0).length,arrived:measured.filter(a=>a.followup.endPassed>0).length,
        probes:measured.reduce((n,a)=>n+a.followup.probes,0)}));
}

const encoded=[];
let mixedCatch=0,mixedTerminal=0,crossKindCatch=0,crossKindTerminal=0;
for(const group of all){
    const known=group.actions.filter(isKnown);
    const passed=known.filter(a=>a.followup.catchPassed>0),failed=known.filter(a=>!a.followup.catchPassed);
    const wins=known.filter(a=>a.followup.endPassed>0),misses=known.filter(a=>!a.followup.endPassed
        &&a.followup.probes===budget&&a.followup.censored===0);
    mixedCatch+=Number(passed.length>0&&failed.length>0);
    mixedTerminal+=Number(wins.length>0&&misses.length>0);
    crossKindCatch+=Number(passed.some(a=>failed.some(b=>a.kind!==b.kind)));
    crossKindTerminal+=Number(wins.some(a=>misses.some(b=>a.kind!==b.kind)));
    if((!passed.length||!failed.length)&&(!wins.length||!misses.length))continue;
    const rows=group.actions.map(action=>({...action,parent:group.state}));
    const [combined,...rest]=groupGravityCandidates(rows,{version:MULTIDROP_VERSION});
    assert.equal(rest.length,0);
    assert.equal(combined.indices.length,rows.length);
    const labels=combined.indices.map(i=>{
        const e=rows[i];
        if(!isKnown(e))return null;
        return {layout:e.labelId,through:Number(e.followup.catchPassed>0),
            reached:e.followup.endPassed>0?1:null,time:e.followup.best?.observation.time_s??null,
            continuationReached:e.followup.endPassed>0?1:e.followup.probes===budget&&e.followup.censored===0?0:null};
    });
    encoded.push({parentKey:group.key,kind:'three-layer-second-drop-choice',graph:combined.graph,labels});
}
assert(encoded.length>0);
const added=encoded.flatMap(r=>r.labels).filter(Boolean);
assert.equal(new Set(added.map(x=>x.layout)).size,added.length);
const originalTrain=readFileSync(resolve(prior,'train.jsonl'),'utf8');
assert.equal(sha(originalTrain),old.files.train);
const previous=new Set(originalTrain.trim().split(/\r?\n/).flatMap(s=>JSON.parse(s).labels.filter(Boolean).map(l=>l.layout)));
assert(added.every(l=>!previous.has(l.layout)));
const supplement=encoded.map(r=>JSON.stringify(r)).join('\n')+'\n';
const files={train:originalTrain+supplement,'branches-only':supplement};
for(const s of ['validation','test']){
    files[s]=readFileSync(resolve(prior,s+'.jsonl'),'utf8');assert.equal(sha(files[s]),old.files[s]);
}
for(const [s,value] of Object.entries(files))save(resolve(out,s+'.jsonl'),value);
const tried=all.flatMap(g=>g.actions);
const summary={protocol,signature,openingGroups:all.length,uniqueOpeningGeometries:new Set(all.map(x=>x.key)).size,
    encodedGroups:encoded.length,mixedCatch,mixedTerminal,crossKindCatch,crossKindTerminal,
    actionsTried:tried.length,testedLayouts:new Set(tried.flatMap(a=>a.followup.evidence.map(r=>r.layout))).size,
    probes:tried.reduce((n,a)=>n+a.followup.probes,0),fullBudgetActions:tried.filter(a=>a.followup.probes===budget).length,
    labelsAdded:added.length,secondCatch:added.filter(l=>l.through).length,arrived:added.filter(l=>l.reached).length,
    completeNotFound:added.filter(l=>l.continuationReached===0).length,
    trainBefore:old.newTrain,trainAfter:old.newTrain+added.length,actualBulletCallsThisProcess:physicalCalls,
    files:Object.fromEntries(Object.entries(files).map(([k,v])=>[k,sha(v)]))};
json('dataset-summary.json',summary);
console.log(JSON.stringify(summary));

