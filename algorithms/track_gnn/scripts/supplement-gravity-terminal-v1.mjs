import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,readdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {fitsStock,groundSuccessors} from './lib/two-layer-natural-drop.mjs';

const output=resolve(PROJECT_ROOT,'../../output');
const prior='gravity-start-second-catch-supplement-v1';
const destination=resolve(output,'gravity-start-terminal-supplement-v1');
const read=name=>readFileSync(resolve(output,name),'utf8');
const json=name=>JSON.parse(read(name));
const rows=text=>text.trim().split(/\r?\n/).map(line=>JSON.parse(line));
const baseline=json(prior+'/dataset-summary.json');
assert.equal(baseline.protocol.revision,revision);
const splits=Object.fromEntries(['train','validation','test'].map(name=>{
    const text=read(prior+'/'+name+'.jsonl');
    assert.equal(sha(text),baseline.files[name]);
    return [name,text];
}));
const train=rows(splits.train).flatMap(row=>row.labels.filter(Boolean));
const held=['validation','test'].flatMap(split=>rows(splits[split]));
const heldLayouts=new Set(held.flatMap(row=>row.labels.filter(Boolean).map(label=>label.layout)));
const heldParents=new Set(held.map(row=>row.parentKey).filter(Boolean));
const knownLayouts=new Set([...heldLayouts,...train.map(row=>row.layout)]);
const threeSplit=json('gravity-start-three-layer-gnn-v2/dataset-summary.json').splits;
const heldFamilies=new Set([...threeSplit.validation.families,...threeSplit.test.families]);
const holdoutStocks=new Set();
const stockKey=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
for(const path of ['gravity-start-three-layer-beam-ablation/protocol.json',
    'gravity-start-gcn-opening-v1/protocol.json','gravity-start-short-ablation-v1/search-protocol.json']){
    for(const extra of json(path).stocks)holdoutStocks.add(stockKey(extra));
}
holdoutStocks.add(stockKey([8,10,10]));
const observed=new Map();
function collect(value){
    if(!value||typeof value!=='object')return;
    if(value.plan?.visits?.at(-1)?.id==='finish'&&value.plan.entities&&value.observation){
        const layout=geometryKey(value.plan),previous=observed.get(layout);
        if(!previous||(!previous.scheme&&value.scheme))observed.set(layout,value);
        knownLayouts.add(layout);
        return;
    }
    Object.values(value).forEach(collect);
}
for(const file of ['gravity-start-dataset-v3/bullet-samples.json','gravity-start-dataset-v3/three-layer-pilot.json',
    'gravity-start-three-layer-v2/bullet-samples.json','gravity-start-success-supplement-v1/full-evidence.json',
    'gravity-start-coverage-supplement-v1/paired-evidence.json','gravity-start-coverage-supplement-v1/novel-evidence.json']){
    const data=json(file);
    assert.equal(data.physicsRevision??data.revision,revision);
    collect(data);
}
for(const file of readdirSync(resolve(output,prior,'evidence')).filter(file=>file.endsWith('.json'))){
    const data=json(prior+'/evidence/'+file);
    assert.equal(data.signature,baseline.signature);
    collect(data);
    for(const group of data.groups)for(const action of group.actions)
        for(const row of action.continuation?.evidence??[])knownLayouts.add(row.layout);
}
for(const layout of heldLayouts){
    const row=observed.get(layout);
    if(row?.extra)holdoutStocks.add(stockKey(row.extra));
}
const models=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const stocks=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c],key=stockKey(extra);
    if(holdoutStocks.has(key))continue;
    const inventory=Object.fromEntries(models.map(m=>[m,1+extra.filter(n=>String(n)===m).length]));
    stocks.push({extra,inventory,tie:sha('terminal-v1:'+key)});
}
stocks.sort((a,b)=>a.tie.localeCompare(b.tie));
const area={cols:12,rows:12},kits=new Map(),evidence=[];
const hasPassed=row=>row.observation.status==='success';
const body=(state,id)=>state.entities.find(e=>e.id===id);
function parentOf(row){
    const {plan}=row;
    let flight=row.flight;
    if(!flight){
        const index=plan.visits.findIndex((visit,i)=>i>=2&&body(plan,plan.visits[i-1].id).center_mm[2]>body(plan,visit.id).center_mm[2]);
        if(index>=0)flight={from:plan.visits[index-1].id,to:plan.visits[index].id};
    }
    const state={entities:plan.entities.filter(e=>e.id!=='finish'),visits:plan.visits.slice(0,-1)};
    const layers=new Set(state.entities.map(e=>e.center_mm[2])).size;
    if(layers!==2&&layers!==3)return null;
    if(heldParents.has(geometryKey(state))||(layers===3&&!flight))return null;
    const upper=flight?state.visits.slice(0,state.visits.findIndex(v=>v.id===flight.to)):state.visits.slice(0,2);
    const family=upper.map(v=>body(state,v.id).model).join('→');
    if(layers===3&&heldFamilies.has(family))return null;
    if(body(state,state.visits.at(-1).id).center_mm[2]!==24)return null;
    return {state,flight,family,layers};
}
const templates=[...observed].filter(([layout,row])=>!heldLayouts.has(layout)&&row.scheme&&hasPassed(row))
    .map(([,row])=>parentOf(row)).filter(Boolean);
function proposals(parents,limit){
    const bins=new Map(),proposed=new Set();
    for(const parent of parents){
        const {state,flight,family}=parent;
        const parentKey=geometryKey(state);
        for(const child of groundSuccessors({...state,inventory:Object.fromEntries(models.map(m=>[m,16]))},area)){
            const tie=sha('terminal-v1:'+geometryKey(child));
            const offset=Number.parseInt(tie.slice(0,8),16)%stocks.length;
            const required=[...child.entities,{model:'MK'}];
            let stock;
            for(let i=0;i<stocks.length;i++){
                const item=stocks[(offset+i)%stocks.length];
                if(fitsStock(required,item.inventory)){stock=item;break;}
            }
            if(!stock)continue;
            if(!kits.has(stock))kits.set(stock,searchKit(stock.inventory));
            child.inventory=stock.inventory;
            const closed=closeGravityState(child,area,kits.get(stock),tie);
            if(!closed)continue;
            const {plan,scheme}=closed.geometry,layout=geometryKey(plan);
            if(knownLayouts.has(layout)||proposed.has(layout))continue;
            proposed.add(layout);
            const model=body(child,child.visits.at(-1).id).model;
            const key=stable([family,model,plan.entities.length]);
            if(!bins.has(key))bins.set(key,[]);
            bins.get(key).push({state:child,plan,scheme,layout,flight,family,extra:stock.extra,layers:parent.layers,parentKey,tie});
        }
    }
    const buckets=[...bins.values()].map(list=>list.sort((a,b)=>a.tie.localeCompare(b.tie)));
    buckets.sort((a,b)=>a[0].tie.localeCompare(b[0].tie));
    const selected=[];
    for(let i=0;selected.length<limit&&buckets.some(bucket=>bucket.length>i);i++)
        for(const bucket of buckets)if(bucket[i]&&selected.length<limit)selected.push(bucket[i]);
    return selected;
}
async function run(parents,limit){
    const candidates=proposals(parents,limit);
    let next=0;
    await Promise.all(Array.from({length:6},async()=>{
        while(next<candidates.length){
            const row=candidates[next++];
            row.observation=await measureGravity(row,{additionalLandingIds:row.flight?[row.flight.to]:[]});
            if(hasPassed(row))assert(Number.isFinite(row.observation.time_s)&&row.observation.time_s>0
                &&row.observation.witness.length===row.plan.visits.length-2);
        }
    }));
    for(const row of candidates)knownLayouts.add(row.layout);
    evidence.push(...candidates);
    const passed=candidates.filter(hasPassed);
    console.log(JSON.stringify({layers:parents[0]?.layers,simulated:candidates.length,passed:passed.length}));
    return passed;
}
for(const layers of [2,3]){
    const parents=templates.filter(row=>row.layers===layers);
    const first=await run(parents,110);
    await run(first,70);
}

const added=evidence.filter(hasPassed);
assert(added.length>0);
const encoded=groupGravityCandidates(added,{version:MULTIDROP_VERSION}).map(({indices,graph})=>({
    kind:'terminal-success-extension',parentKey:added[indices[0]].parentKey,graph,
    labels:indices.map(i=>{
        const {layout,observation,plan,layers}=added[i];
        return {layout,reached:1,through:1,time:observation.time_s,blocks:plan.entities.length,layers};
    }),
}));
assert.equal(new Set(added.map(row=>row.layout)).size,added.length);
const addition=encoded.map(row=>JSON.stringify(row)).join('\n')+'\n';
splits.train+=addition;
mkdirSync(destination,{recursive:true});
for(const [name,text] of Object.entries({...splits,added:addition}))writeFileSync(resolve(destination,name+'.jsonl'),text);
writeFileSync(resolve(destination,'evidence.json'),JSON.stringify({revision,samples:evidence})+'\n');
const byLayer=Object.fromEntries([2,3].map(layers=>{
    const tested=evidence.filter(row=>row.layers===layers),passed=tested.filter(hasPassed);
    return [layers,{tested:tested.length,passed:passed.length,stocks:new Set(passed.map(row=>stockKey(row.extra))).size,
        families:new Set(passed.map(row=>row.family)).size,parents:new Set(passed.map(row=>row.parentKey)).size,
        byBlocks:Object.fromEntries([...new Set(passed.map(row=>row.plan.entities.length))].sort((a,b)=>a-b)
            .map(n=>[n,passed.filter(row=>row.plan.entities.length===n).length]))}];
}));
const summary={revision,baseline:prior,trainBefore:train.length,trainAfter:train.length+added.length,
    passedBefore:train.filter(label=>label.reached===1).length,added:added.length,
    stocks:new Set(added.map(row=>stockKey(row.extra))).size,byLayer,
    files:Object.fromEntries(Object.entries(splits).map(([name,text])=>[name,sha(text)]))};
writeFileSync(resolve(destination,'dataset-summary.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary));
