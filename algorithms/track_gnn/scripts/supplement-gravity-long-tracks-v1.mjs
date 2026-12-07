import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,readdirSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {fitsStock,groundSuccessors} from './lib/two-layer-natural-drop.mjs';

const output=resolve(PROJECT_ROOT,'../../output');
const source='gravity-start-pruning-supplement-v1',out=resolve(output,'gravity-start-long-tracks-v1');
const load=path=>JSON.parse(readFileSync(resolve(output,path),'utf8'));
const read=path=>readFileSync(resolve(output,path),'utf8');
const lines=text=>text.trim().split(/\r?\n/).filter(Boolean).map(line=>JSON.parse(line));
const labels=text=>lines(text).flatMap(row=>row.labels.filter(Boolean));
const baseline=load(source+'/dataset-summary.json');
assert.equal(baseline.protocol.revision,revision);
const files=Object.fromEntries(['train','validation','test'].map(name=>{
    const text=read(source+'/'+name+'.jsonl');
    assert.equal(sha(text),baseline.files[name]);
    return [name,text];
}));
const original=labels(files.train);
const taken=new Set(Object.values(files).flatMap(text=>labels(text).flatMap(row=>[row.layout,row.terminalLayout].filter(Boolean))));
const heldRows=[...lines(files.validation),...lines(files.test)];
const held=new Set(heldRows.flatMap(row=>row.labels.filter(Boolean).map(label=>label.layout)));
const heldParents=new Set(heldRows.map(row=>row.parentKey).filter(Boolean));
const heldThree=load('gravity-start-three-layer-gnn-v2/dataset-summary.json').splits;
const heldFamilies=new Set([...heldThree.validation.families,...heldThree.test.families]);
const stockKey=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
const reserved=new Set([stockKey([8,10,10])]);
for(const protocol of ['gravity-start-three-layer-beam-ablation/protocol.json','gravity-start-gcn-opening-v1/protocol.json',
    'gravity-start-short-ablation-v1/search-protocol.json','gravity-start-gcn-second-catch-v1/test-protocol.json'])
    for(const extra of load(protocol).stocks)reserved.add(stockKey(extra));
for(const row of load('gravity-start-dataset-v3/bullet-samples.json').samples)
    if(held.has(row.layout))reserved.add(stockKey(row.extra));

const models=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const unrestricted=Object.fromEntries(models.map(m=>[m,16]));
const available=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extras=[a,b,c],key=stockKey(extras);
    if(reserved.has(key))continue;
    const inventory=Object.fromEntries(models.map(m=>[m,1+extras.filter(n=>String(n)===m).length]));
    available.push({extras,inventory,key});
}
const area={cols:12,rows:12},kits=new Map();
const blockOf=(plan,id)=>plan.entities.find(e=>e.id===id);
const tail=plan=>plan.visits.at(-1);
const same=(a,b)=>a.every((v,i)=>Math.abs(v-b[i])<.02);
const passed=row=>row.observation.status==='success';
const layersOf=plan=>new Set(plan.entities.map(e=>Math.round((e.center_mm[2]-24)/48))).size;
const seedPassing=new Set(load('gravity-start-2000-passing-v1/baseline-passing-layouts.json'));
for(const dir of ['gravity-start-2000-passing-v1','gravity-start-short-supplement-v2',source])
    for(const row of labels(read(dir+'/added.jsonl')))if(row.reached===1)seedPassing.add(row.terminalLayout??row.layout);
assert.equal(seedPassing.size,baseline.verifiedAfter);
for(const key of seedPassing)taken.add(key);

const templates=new Map(),modeStats=new Map();
const modeOf=state=>{
    const visit=tail(state);
    return blockOf(state,visit.id).model+':'+visit.kind;
};
function record(row){
    if(!row?.plan?.visits?.length||!row.plan.entities||!row.observation)return;
    const key=geometryKey(row.plan);
    taken.add(key);
    if(row.state){
        const mode=modeOf(row.state),stats=modeStats.get(mode)??{ok:0,total:0};
        stats.total++;
        stats.ok+=Number(passed(row));
        modeStats.set(mode,stats);
    }
    if(passed(row)&&seedPassing.has(key)&&row.plan.entities.length>=13&&row.plan.entities.length<=16&&!held.has(key))
        templates.set(key,{...row,layout:key});
}
for(const file of ['gravity-start-dataset-v2/bullet-samples.json','gravity-start-dataset-v3/bullet-samples.json',
    'gravity-start-three-layer-v2/bullet-samples.json','gravity-start-success-supplement-v1/full-evidence.json',
    'gravity-start-terminal-supplement-v1/evidence.json'])
    load(file).samples.forEach(record);
for(const file of readdirSync(resolve(output,'gravity-start-2000-passing-v1/batches')).filter(name=>name.endsWith('.json')).sort())
    load('gravity-start-2000-passing-v1/batches/'+file).samples.forEach(record);

function trim(state,count){
    const removed=state.visits.slice(-count),visits=state.visits.slice(0,-count);
    const keep=new Set(visits.map(v=>v.id)),cut=new Set(removed.map(v=>v.id));
    return {...state,visits,entities:state.entities.filter(e=>!cut.has(e.id)||keep.has(e.id))};
}
function asSeed(row){
    const {plan}=row,layer=layersOf(plan);
    if(layer!==2&&layer!==3)return null;
    const state=trim({...plan,inventory:unrestricted},1);
    const drops=state.visits.slice(0,-1).map((v,i)=>({from:v.id,to:state.visits[i+1].id}))
        .filter(({from,to})=>blockOf(state,from).center_mm[2]-blockOf(state,to).center_mm[2]>1);
    const flight=layer===3?(row.flight??drops.at(-1)):null;
    const catchIndex=flight?state.visits.findIndex(v=>v.id===flight.to):1;
    const family=(flight?state.visits.slice(0,catchIndex):state.visits.slice(0,2)).map(v=>blockOf(state,v.id).model).join('→');
    if((layer===3&&(catchIndex<2||heldFamilies.has(family)))||heldParents.has(geometryKey(state)))return null;
    if(blockOf(state,tail(state).id).center_mm[2]!==24)return null;
    return {state,flight,family,layer,catchIndex,key:row.layout};
}
function priority(state){
    const counts=modeStats.get(modeOf(state));
    return counts?(counts.ok+2)/(counts.total+5):.4;
}
function stockFor(state,key){
    const pieces=[...state.entities,{model:'MK'}];
    const offset=Number.parseInt(key.slice(0,8),16)%available.length;
    for(let i=0;i<available.length;i++){
        const stock=available[(offset+i)%available.length];
        if(fitsStock(pieces,stock.inventory))return stock;
    }
    return null;
}
function possibleNext(state){
    return groundSuccessors({...state,inventory:unrestricted},area).map(child=>{
        const key=geometryKey(child);
        return {child,key,p:priority(child)};
    }).sort((a,b)=>b.p-a.p||a.key.localeCompare(b.key));
}
function* rewrite(seed){
    const {state,catchIndex}=seed;
    for(let i=state.visits.length-1;i>catchIndex&&i>=state.visits.length-6;i--){
        const visit=state.visits[i],victim=blockOf(state,visit.id);
        if(victim.center_mm[2]!==24||state.visits.filter(v=>v.id===visit.id).length!==1)continue;
        const prefix={...state,visits:state.visits.slice(0,i),entities:state.entities.filter(e=>e.id!==victim.id)};
        const exit=worldPort(victim,visit.output);
        for(const {child} of possibleNext(prefix)){
            const newVisit=tail(child),part=blockOf(child,newVisit.id);
            if(!same(part.center_mm,victim.center_mm)||part.model===victim.model)continue;
            const out=worldPort(part,newVisit.output);
            if(!same(out.normal,exit.normal)||!same(out.position_mm,exit.position_mm))continue;
            yield {...state,entities:state.entities.map(e=>e.id===victim.id?{...part,id:victim.id}:e),
                visits:state.visits.map((v,j)=>j===i?{...newVisit,id:victim.id}:v)};
        }
    }
}
function* replacementProposals(seed){
    for(const changed of rewrite(seed)){
        if(changed.entities.length>=13)yield {state:changed,method:'channel-preserving-replacement'};
        if(changed.entities.length===14)
            for(const {child} of possibleNext(changed))yield {state:child,method:'replace-and-extend'};
    }
}
function* extensionProposals(seed){
    const {state,catchIndex}=seed;
    const starts=[state];
    for(let cut=1;cut<=2;cut++)if(state.visits.length-cut>catchIndex+1)starts.push(trim(state,cut));
    for(const prefix of starts){
        let frontier=[prefix];
        for(let depth=0;depth<3&&frontier.length;depth++){
            const next=[];
            for(const partial of frontier){
                if(partial.entities.length>=15)continue;
                const actions=possibleNext(partial).filter(({child,key})=>stockFor(child,key));
                for(const {child} of actions)if(child.entities.length>=13)yield {state:child,method:'tail-extension'};
                next.push(...actions.slice(0,3).map(row=>row.child));
            }
            frontier=next.slice(0,9);
        }
    }
}
const settings={revision,files:baseline.files,area,experiment:'long-track-extension-and-replacement-v1',
    passes:3,maxPerLayerPerPass:100};
const signature=sha(stable(settings)),roundFolder=resolve(out,'rounds');
mkdirSync(roundFolder,{recursive:true});
const save=(path,value)=>{
    const dest=resolve(out,path),tmp=dest+'.tmp';
    writeFileSync(tmp,value);
    renameSync(tmp,dest);
};
function collectCandidates(rawSeeds,limit,pass){
    const pools={14:[],15:[],16:[]},queued=new Set();
    const sourceOrder=rawSeeds.map(asSeed).filter(Boolean)
        .sort((a,b)=>sha('long-seed-v1:'+pass+':'+a.key).localeCompare(sha('long-seed-v1:'+pass+':'+b.key)));
    const sources=[16,15,14,13].flatMap(n=>sourceOrder.filter(row=>row.state.entities.length===n-1)
        .slice(0,n>=15?24:12));
    for(const seed of sources){
        if(Object.values(pools).every(list=>list.length>=limit))break;
        const perSize={14:0,15:0,16:0};
        const options=pass===1?[extensionProposals(seed),replacementProposals(seed)]:
            [replacementProposals(seed),extensionProposals(seed)];
        for(const proposals of options){
            let fromMethod=0;
            for(const option of proposals){
                if(fromMethod>=15)break;
                const state=option.state,n=state.entities.length+1;
                if(!pools[n]||pools[n].length>=limit||perSize[n]>=12)continue;
                const key=geometryKey(state);
                if(queued.has(key)||heldParents.has(key))continue;
                const stock=stockFor(state,key);
                if(!stock)continue;
                queued.add(key);
                pools[n].push({...option,state:{...state,inventory:stock.inventory},stock,key,n,seed});
                perSize[n]++;
                fromMethod++;
            }
        }
    }
    const caps={14:Math.round(limit*.16),15:Math.round(limit*.44),16:Math.round(limit*.40)};
    const candidates=[];
    function add(row){
        const {stock,key,state,seed,method}=row;
        if(!kits.has(stock))kits.set(stock,searchKit(stock.inventory));
        const closed=closeGravityState(state,area,kits.get(stock),key);
        if(!closed)return false;
        const {plan,scheme}=closed.geometry,layout=geometryKey(plan);
        if(taken.has(layout))return false;
        taken.add(layout);
        candidates.push({layout,plan,scheme,state,layer:seed.layer,family:seed.family,flight:seed.flight,
            reference:seed.key,method,extras:stock.extras});
        return true;
    }
    for(const n of [16,15,14]){
        let count=0;
        for(const method of ['channel-preserving-replacement','replace-and-extend','tail-extension']){
            let used=0;
            const quota=Math.floor(caps[n]/3);
            for(let i=0;i<pools[n].length&&used<quota;){
                if(pools[n][i].method!==method){i++;continue;}
                const [row]=pools[n].splice(i,1);
                used+=Number(add(row));
            }
            count+=used;
        }
        while(pools[n].length&&count<caps[n])count+=Number(add(pools[n].shift()));
    }
    for(const n of [16,15,14])while(candidates.length<limit&&pools[n].length)add(pools[n].shift());
    return candidates;
}
const all=[];
for(let pass=1;pass<=settings.passes;pass++){
    for(const layer of [2,3]){
        const path='rounds/'+pass+'-'+layer+'.json';
        let trial;
        if(existsSync(resolve(out,path))){
            trial=JSON.parse(readFileSync(resolve(out,path),'utf8'));
            assert.equal(trial.signature,signature);
        }else{
            const success=all.filter(row=>row.layer===layer&&passed(row));
            const old=[...templates.values()].filter(row=>layersOf(row.plan)===layer);
            const seeds=pass===1?old:[...success,...old];
            const picked=collectCandidates(seeds,settings.maxPerLayerPerPass,pass);
            let next=0;
            await Promise.all(Array.from({length:12},async()=>{
                while(next<picked.length){
                    const row=picked[next++];
                    row.observation=await measureGravity(row,{additionalLandingIds:row.flight?[row.flight.to]:[]});
                    if(passed(row))assert(row.observation.time_s>0&&row.observation.witness.length===row.plan.visits.length-2
                        &&layersOf(row.plan)===layer&&fitsStock(row.plan.entities,row.state.inventory));
                }
            }));
            trial={signature,pass,layer,proposalPolicy:'balanced-extension-and-replacement',samples:picked};
            save(path,JSON.stringify(trial)+'\n');
        }
        for(const row of trial.samples)taken.add(row.layout);
        all.push(...trial.samples);
        console.log(JSON.stringify({pass,layer,tested:trial.samples.length,
            promising:trial.samples.filter(row=>passed(row)&&row.plan.entities.length>=15).length,
            full16:trial.samples.filter(row=>passed(row)&&row.plan.entities.length===16).length}));
    }
}
const positives=all.filter(passed);
assert.equal(new Set(all.map(row=>row.layout)).size,all.length);
assert(positives.every(row=>!seedPassing.has(row.layout)&&!held.has(row.layout)));
const encoded=groupGravityCandidates(positives,{version:MULTIDROP_VERSION}).map(({indices,graph})=>({
    kind:'long-terminal-extension-v1',graph,labels:indices.map(i=>{
        const row=positives[i];
        return {layout:row.layout,through:1,reached:1,time:row.observation.time_s,blocks:row.plan.entities.length,layers:row.layer};
    }),
}));
assert.equal(encoded.reduce((sum,row)=>sum+row.labels.length,0),positives.length);
assert(positives.length>0);
const added=encoded.map(row=>JSON.stringify(row)).join('\n')+'\n';
files.train+=added;
for(const [name,text] of Object.entries({...files,added}))save(name+'.jsonl',text);
const bySize=Object.fromEntries([2,3].map(layer=>[layer,Object.fromEntries([14,15,16].map(n=>{
    const tried=all.filter(row=>row.layer===layer&&row.plan.entities.length===n),passedRoutes=tried.filter(passed);
    return [n,{tested:tried.length,passed:passedRoutes.length,stocks:new Set(passedRoutes.map(row=>stockKey(row.extras))).size,
        longest_s:passedRoutes.length?Math.max(...passedRoutes.map(row=>row.observation.time_s)):null}];
}))]));
const summary={signature,settings,baseline:source,trainBefore:original.length,trainAfter:original.length+positives.length,
    verifiedBefore:seedPassing.size,verifiedAfter:seedPassing.size+positives.length,tested:all.length,
    bySize,added:positives.length,files:Object.fromEntries(Object.entries(files).map(([name,text])=>[name,sha(text)]))};
save('dataset-summary.json',JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary));
