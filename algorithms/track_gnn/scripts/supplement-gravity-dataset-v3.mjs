import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {groundSuccessors,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const prev=resolve(root,'output/gravity-start-dataset-v2'),output=resolve(root,'output/gravity-start-dataset-v3');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const source=read(resolve(prev,'bullet-samples.json'));
const summary=read(resolve(prev,'dataset-summary.json'));
const reserved=new Set([...source.samples.map(x=>x.layout),...Object.values(summary.split).flatMap(x=>x.layouts)]);
const validationParents=new Set(readFileSync(resolve(prev,'validation.jsonl'),'utf8').trim().split(/\r?\n/).map(x=>JSON.parse(x).parentKey));
const area={cols:12,rows:12};
const existing=new Set([...source.inventories.map(stable),...Object.values(summary.inventories).map(stock=>stable(
    Object.entries(stock.inventory).flatMap(([id,count])=>Array(Math.max(0,count-1)).fill(id.replace('.glb',''))).sort((a,b)=>Number(a)-Number(b))))]);
const extras=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const key=[a,b,c].map(String);
    if(!existing.has(stable(key)))extras.push(key);
}
const pools=extras.map(extra=>{
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const id of extra)inventory[id]++;
    return {extra,inventory,kit:searchKit(inventory)};
});
const cmp=(a,b)=>sha('v3:'+a.layout).localeCompare(sha('v3:'+b.layout));
const passing=source.samples.filter(r=>r.observation.status==='success').sort(cmp);
mkdirSync(output,{recursive:true});
const outputFile=resolve(output,'bullet-samples.json');
const prior=existsSync(outputFile)?read(outputFile):source;
assert.equal(prior.physicsRevision,source.physicsRevision);
const records=new Map(prior.samples.map(x=>[x.layout,x]));
const local=new Set(source.samples.map(x=>x.layout));
const byPool=new Map();
for(const row of records.values())if(!local.has(row.layout)){
    const key=stable(row.extra);
    byPool.set(key,(byPool.get(key)??0)+1);
}
for(const length of [5,6,7,8,9,10,11,12,13]){
    const pending=[];
    const parents=[...passing,...[...records.values()].filter(x=>!local.has(x.layout)&&x.observation.status==='success')];
    for(const parent of parents.filter(x=>x.plan.entities.length===length-1).sort(cmp)){
        if(pending.length>=36)break;
        const entities=parent.plan.entities.filter(e=>e.id!=='finish'),visits=parent.plan.visits.slice(0,-1);
        if(validationParents.has(geometryKey({entities,visits})))continue;
        const basePool=pools.find(p=>fitsStock([...entities,{model:'MK'}],p.inventory));
        if(!basePool)continue;
        const virtualInventory={...basePool.inventory};
        for(const e of entities)virtualInventory[e.model]=Math.max(virtualInventory[e.model],entities.filter(x=>x.model===e.model).length+1);
        for(let i=2;i<=12;i++)virtualInventory[i]=Math.max(virtualInventory[i],2);
        const options=groundSuccessors({entities,visits,inventory:virtualInventory,opening:parent.opening},area)
            .map(state=>({state,layout:geometryKey(state)})).sort(cmp);
        let added=0;
        for(const {state} of options){
            const needed=[...state.entities,{model:'MK'}];
            const available=pools.filter(p=>fitsStock(needed,p.inventory)).sort((a,b)=>
                (byPool.get(stable(a.extra))??0)-(byPool.get(stable(b.extra))??0)||
                sha(parent.layout+stable(a.extra)).localeCompare(sha(parent.layout+stable(b.extra))));
            if(!available.length)continue;
            const pool=available[0];
            const candidate=closeGravityState({...state,inventory:pool.inventory},area,pool.kit);
            if(!candidate)continue;
            const layout=geometryKey(candidate.geometry.plan);
            if(reserved.has(layout)||records.has(layout))continue;
            reserved.add(layout);
            const key=stable(pool.extra);
            byPool.set(key,(byPool.get(key)??0)+1);
            pending.push({layout,opening:parent.opening,extra:pool.extra,...candidate.geometry});
            if(++added>=5||pending.length>=36)break;
        }
    }
    let cursor=0;
    await Promise.all(Array.from({length:Math.min(8,pending.length)},async()=>{
        while(cursor<pending.length){
            const row=pending[cursor++];
            row.observation=await measureGravity(row);
        }
    }));
    for(const row of pending)records.set(row.layout,row);
    writeFileSync(outputFile,JSON.stringify({...source,depths:[],inventories:[...source.inventories,...extras.filter(x=>byPool.has(stable(x)))],samples:[...records.values()]})+'\n');
    console.log(JSON.stringify({length,simulated:pending.length,passed:pending.filter(x=>x.observation.status==='success').length}));
}
assert(records.size>source.samples.length);

