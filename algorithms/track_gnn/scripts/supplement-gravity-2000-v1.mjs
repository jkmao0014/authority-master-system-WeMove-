import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,readdirSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {fitsStock,groundSuccessors} from './lib/two-layer-natural-drop.mjs';

const output=resolve(PROJECT_ROOT,'../../output');
const prior='gravity-start-second-catch-supplement-v1';
const source='gravity-start-terminal-supplement-v1';
const destination=resolve(output,'gravity-start-2000-passing-v1');
const target=2000;
const read=name=>readFileSync(resolve(output,name),'utf8');
const json=name=>JSON.parse(read(name));
const rows=text=>text.trim().split(/\r?\n/).map(line=>JSON.parse(line));
const baseline=json(prior+'/dataset-summary.json');
const original=json(source+'/dataset-summary.json');
assert.equal(baseline.protocol.revision,revision);
assert.equal(original.revision,revision);
const splits=Object.fromEntries(['train','validation','test'].map(name=>{
    const text=read(source+'/'+name+'.jsonl');
    assert.equal(sha(text),original.files[name]);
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
const continuationLayouts=new Map();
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
    'gravity-start-coverage-supplement-v1/paired-evidence.json','gravity-start-coverage-supplement-v1/novel-evidence.json',
    source+'/evidence.json']){
    const data=json(file);
    assert.equal(data.physicsRevision??data.revision,revision);
    collect(data);
}
for(const file of readdirSync(resolve(output,prior,'evidence')).filter(file=>file.endsWith('.json'))){
    const data=json(prior+'/evidence/'+file);
    assert.equal(data.signature,baseline.signature);
    collect(data);
    for(const group of data.groups)for(const action of group.actions){
        for(const row of action.continuation?.evidence??[])knownLayouts.add(row.layout);
        if(action.continuation?.best)
            continuationLayouts.set(action.labelId,{layout:geometryKey(action.continuation.best.plan),time:action.continuation.best.observation.time_s});
    }
}
function registerContinuation(parent,action){
    const row=action.rows.find(item=>item.layout===action.best);
    if(row?.observation.status!=='success')return;
    const id=sha(stable([geometryKey(parent),geometryKey(action.state),parent.inventory]));
    const previous=continuationLayouts.get(id);
    if(!previous||previous.time<row.observation.time_s)
        continuationLayouts.set(id,{layout:geometryKey(row.plan),time:row.observation.time_s});
}
for(const group of json('gravity-start-coverage-supplement-v1/paired-evidence.json').matched)
    for(const action of group.actions)registerContinuation(group.parent,action);
for(const row of json('gravity-start-coverage-supplement-v1/novel-evidence.json').expanded)
    registerContinuation(row.parent,row.action);
for(const type of ['opening','branch']){
    const directory='gravity-start-'+type+'-supplement-v1/evidence';
    for(const file of readdirSync(resolve(output,directory)).filter(name=>name.endsWith('.json'))){
        const data=json(directory+'/'+file);
        collect(data);
        for(const row of data.rows??data.groups.flatMap(group=>group.actions)){
            const best=row.followup?.best;
            if(best?.observation.status==='success')
                continuationLayouts.set(row.labelId,{layout:geometryKey(best.plan),time:best.observation.time_s});
        }
    }
}
const baselinePassing=new Set(train.filter(label=>label.reached===1).flatMap(label=>{
    const mapped=continuationLayouts.get(label.layout);
    if(mapped)return [mapped.layout];
    return 'continuationReached' in label?[]:[label.layout];
}));
for(const layout of baselinePassing)knownLayouts.add(layout);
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
const generationStock=Object.fromEntries(models.map(model=>[model,16]));
const hasPassed=row=>row.observation.status==='success';
const body=(state,id)=>state.entities.find(e=>e.id===id);
const terminalStats=new Map();
function modeKey(state){
    const visit=state.visits.at(-1);
    return body(state,visit.id).model+':'+visit.kind;
}
function recordOutcome(row){
    const key=modeKey(row.state);
    if(!terminalStats.has(key))terminalStats.set(key,{passed:0,total:0});
    const mode=terminalStats.get(key);
    mode.total++;
    if(hasPassed(row))mode.passed++;
}
function terminalPriority(state){
    const mode=terminalStats.get(modeKey(state));
    return mode?(mode.passed+2)/(mode.total+5):.4;
}
function parentOf(row){
    const {plan}=row;
    let flight=row.flight;
    if(!flight){
        const index=plan.visits.findIndex((visit,i)=>i>=2&&body(plan,plan.visits[i-1].id).center_mm[2]>body(plan,visit.id).center_mm[2]);
        if(index>=0)flight={from:plan.visits[index-1].id,to:plan.visits[index].id};
    }
    const state={entities:plan.entities.filter(e=>e.id!=='finish'),visits:plan.visits.slice(0,-1)};
    const layers=new Set(state.entities.map(e=>Math.round((e.center_mm[2]-24)/48))).size;
    if(layers!==2&&layers!==3)return null;
    if(heldParents.has(geometryKey(state))||(layers===3&&!flight))return null;
    const upper=flight?state.visits.slice(0,state.visits.findIndex(v=>v.id===flight.to)):state.visits.slice(0,2);
    const family=upper.map(v=>body(state,v.id).model).join('→');
    if(layers===3&&heldFamilies.has(family))return null;
    if(body(state,state.visits.at(-1).id).center_mm[2]!==24)return null;
    return {state,flight,family,layers};
}

mkdirSync(destination,{recursive:true});
const batchDirectory=resolve(destination,'batches');
mkdirSync(batchDirectory,{recursive:true});
function save(name,value){
    const path=resolve(destination,name),temp=path+'.tmp';
    writeFileSync(temp,value);
    renameSync(temp,path);
}
const completed=readdirSync(batchDirectory).filter(name=>/^\d{5}\.json$/.test(name)).sort();
const protocol=sha(stable({revision,source:original.files,target,version:'balanced-plausible-extension-v1'}));
for(const row of json(source+'/evidence.json').samples)recordOutcome(row);
for(const batch of completed){
    const record=JSON.parse(readFileSync(resolve(batchDirectory,batch),'utf8'));
    assert.equal(record.protocol,protocol);
    for(const row of record.samples){
        if(knownLayouts.has(row.layout))continue;
        evidence.push(row);
        knownLayouts.add(row.layout);
        recordOutcome(row);
    }
}
const parents={2:new Map(),3:new Map()},processed={2:new Set(),3:new Set()};
function enqueue(parent){
    if(!parent||parent.state.entities.length>=15)return;
    const key=geometryKey(parent.state);
    if(!parents[parent.layers].has(key))parents[parent.layers].set(key,{...parent,key});
}
for(const [layout,row] of observed){
    if(!heldLayouts.has(layout)&&row.scheme&&hasPassed(row))enqueue(parentOf(row));
}
for(const row of evidence.filter(hasPassed))enqueue(row);

function selectParents(layers,count){
    const groups=new Map();
    for(const parent of parents[layers].values()){
        if(processed[layers].has(parent.key))continue;
        const group=stable([parent.family,parent.state.entities.length]);
        if(!groups.has(group))groups.set(group,[]);
        groups.get(group).push(parent);
    }
    const bins=[...groups.values()];
    const chosen=[];
    for(let i=0;chosen.length<count&&bins.some(bin=>bin[i]);i++){
        for(const bin of bins)if(bin[i]&&chosen.length<count)chosen.push(bin[i]);
    }
    for(const parent of chosen)processed[layers].add(parent.key);
    return chosen;
}
function stockFor(entities,tie){
    const offset=Number.parseInt(tie.slice(0,8),16)%stocks.length;
    for(let i=0;i<stocks.length;i++){
        const stock=stocks[(offset+i)%stocks.length];
        if(fitsStock(entities,stock.inventory))return stock;
    }
    return null;
}
function* candidates(parent){
    const {state,flight,family,layers,key}=parent;
    const choices=groundSuccessors({...state,inventory:generationStock},area).map(child=>{
        const layout=geometryKey(child);
        return {child,order:sha('2000:'+layout),priority:terminalPriority(child)};
    }).sort((a,b)=>b.priority-a.priority||a.order.localeCompare(b.order));
    const byMode=new Set();
    let emitted=0;
    for(const {child,order} of choices){
        const mode=modeKey(child);
        if(byMode.has(mode))continue;
        const stock=stockFor([...child.entities,{model:'MK'}],order);
        if(!stock)continue;
        if(!kits.has(stock))kits.set(stock,searchKit(stock.inventory));
        child.inventory=stock.inventory;
        const closed=closeGravityState(child,area,kits.get(stock),order);
        if(!closed)continue;
        const {plan,scheme}=closed.geometry,layout=geometryKey(plan);
        if(knownLayouts.has(layout))continue;
        byMode.add(mode);
        knownLayouts.add(layout);
        yield {state:child,plan,scheme,layout,flight,family,layers,parentKey:key,extra:stock.extra};
        if(++emitted>=7)break;
    }
}
const pools={2:[],3:[]};
function proposals(layers,limit){
    const result=[],pool=pools[layers];
    while(result.length<limit){
        if(!pool.length)pool.push(...selectParents(layers,18).map(candidates));
        if(!pool.length)break;
        const iterator=pool.shift(),candidate=iterator.next();
        if(!candidate.done){result.push(candidate.value);pool.push(iterator);}
    }
    return result;
}
async function measure(candidate){
    const options={additionalLandingIds:candidate.flight?[candidate.flight.to]:[]};
    try{
        return await measureGravity(candidate,options);
    }catch{
        return await measureGravity(candidate,options);
    }
}
let passed=evidence.filter(hasPassed).length,batch=completed.length;
let layers=2;
console.log(JSON.stringify({baselinePassing:baselinePassing.size,resumed:passed,target,
    parents:Object.fromEntries([2,3].map(n=>[n,parents[n].size]))}));
while(baselinePassing.size+passed<target){
    let candidates=proposals(layers,100);
    if(!candidates.length)candidates=proposals(5-layers,100);
    if(!candidates.length)break;
    let next=0;
    await Promise.all(Array.from({length:14},async()=>{
        while(next<candidates.length){
            const row=candidates[next++];
            row.observation=await measure(row);
            if(hasPassed(row))assert(Number.isFinite(row.observation.time_s)&&row.observation.time_s>0
                &&row.observation.witness.length===row.plan.visits.length-2);
        }
    }));
    const successful=candidates.filter(hasPassed);
    for(const row of candidates)recordOutcome(row);
    for(const row of successful)enqueue(row);
    evidence.push(...candidates);
    passed+=successful.length;
    save('batches/'+String(++batch).padStart(5,'0')+'.json',
        JSON.stringify({protocol,revision,selectionPolicy:'terminal-mode-pass-priority',samples:candidates})+'\n');
    console.log(JSON.stringify({batch,layers:candidates[0].layers,simulated:candidates.length,
        passed:successful.length,added:passed,current:baselinePassing.size+passed,target}));
    layers=5-layers;
}

const successes=evidence.filter(hasPassed);
assert.equal(new Set(successes.map(row=>row.layout)).size,successes.length);
assert(successes.every(row=>!baselinePassing.has(row.layout)&&!heldLayouts.has(row.layout)));
const encoded=groupGravityCandidates(successes,{version:MULTIDROP_VERSION}).map(({indices,graph})=>({
    kind:'terminal-success-extension',parentKey:successes[indices[0]].parentKey,graph,
    labels:indices.map(i=>{
        const {layout,observation,plan,layers}=successes[i];
        return {layout,reached:1,through:1,time:observation.time_s,blocks:plan.entities.length,layers};
    }),
}));
assert.equal(encoded.reduce((sum,row)=>sum+row.labels.length,0),successes.length);
const addition=encoded.map(row=>JSON.stringify(row)).join('\n')+'\n';
splits.train+=addition;
for(const [name,text] of Object.entries({...splits,added:addition}))save(name+'.jsonl',text);
save('baseline-passing-layouts.json',JSON.stringify([...baselinePassing].sort())+'\n');
const byLayer=Object.fromEntries([2,3].map(n=>{
    const tested=evidence.filter(row=>row.layers===n),passing=tested.filter(hasPassed);
    const blocks=passing.map(row=>row.plan.entities.length);
    return [n,{tested:tested.length,passed:passing.length,parents:new Set(passing.map(row=>row.parentKey)).size,
        families:new Set(passing.map(row=>row.family)).size,stocks:new Set(passing.map(row=>stockKey(row.extra))).size,
        minBlocks:blocks.length?Math.min(...blocks):null,maxBlocks:blocks.length?Math.max(...blocks):null,
        longest_s:passing.length?Math.max(...passing.map(row=>row.observation.time_s)):null}];
}));
const summary={revision,protocol,target,baseline:source,trainBefore:train.length,trainAfter:train.length+passed,
    positiveLabelsBefore:train.filter(label=>label.reached===1).length,
    baselinePassing:baselinePassing.size,verifiedNew:passed,verifiedTotal:baselinePassing.size+passed,
    tested:evidence.length,distinctStocks:new Set(successes.map(row=>stockKey(row.extra))).size,byLayer,
    files:Object.fromEntries(Object.entries(splits).map(([name,text])=>[name,sha(text)]))};
save('dataset-summary.json',JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary));
assert(summary.verifiedTotal>=target,'生成器没有覆盖到所需的独立成功布局数量');
