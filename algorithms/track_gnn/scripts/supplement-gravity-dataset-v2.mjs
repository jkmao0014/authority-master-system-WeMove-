import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision as physicsRevision} from '../../../packages/marble-physics/bullet.mjs';
import {groundSuccessors,topGrooveModes,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {I,quaternion,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const platform=resolve(PROJECT_ROOT,'../..');
const baseline=resolve(platform,'output/gravity-start-gnn-v1');
const output=resolve(process.argv[2]??resolve(platform,'output/gravity-start-dataset-v2'));
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const jsonl=file=>readFileSync(file,'utf8').trim().split(/\r?\n/).map(JSON.parse);
const split=read(resolve(baseline,'dataset-summary.json'));
const area={cols:12,rows:12};
const heldLayouts=new Set([...split.split.validation.layouts,...split.split.test.layouts]);
const validationParents=new Set(jsonl(resolve(baseline,'validation.jsonl')).map(x=>x.parentKey));
const archive=read(resolve(platform,'output/gravity-start-search-v1/suite-results.json'));
const trainLayouts=new Set(split.split.train.layouts);
const known=new Map();
for(const {kit,searchId} of archive){
    if(split.heldOutKits.includes(kit))continue;
    const evidence=read(resolve(PROJECT_ROOT,'output/platform-web/gravity',searchId,'search-evidence.json'));
    for(const row of evidence.candidates){
        const key=geometryKey(row.plan);
        if(trainLayouts.has(key)&&['success','failure'].includes(row.observation.status)&&!known.has(key))
            known.set(key,row.observation);
    }
}
assert.equal(known.size,trainLayouts.size);
const extras=[['4','6','12'],['2','4','6'],['3','5','8'],['4','6','10'],
    ['5','7','9'],['6','8','12'],['2','10','12'],['7','8','11'],['3','9','12']];
function stock(added){
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const m of added)inventory[m]++;
    return inventory;
}
const pools=extras.map(items=>{
    const inventory=stock(items);
    return {inventory,kit:searchKit(inventory),extras:items};
});
const existingStock=new Set(Object.values(split.inventories).map(raw=>stable(raw.inventory)));
for(const {inventory} of pools)assert(!existingStock.has(stable(Object.fromEntries(
    Object.entries(inventory).map(([k,v])=>[k+'.glb',v])))));
const rootPool=pools[0], x=264,y=-264;
const cube=(id,model,center_mm,r=I)=>({id,model,center_mm,r,quaternion_xyzw:quaternion(r)});
const modes=topGrooveModes().filter(m=>m.model==='4');
const sources=[
    {r:I,input:'z+:1',out:'x+:1',centre:[x+48,y,24],dir:[1,0,0]},
    {r:[[0,1,0],[0,0,1],[1,0,0]],input:'x+:1',out:'z+:1',centre:[x,y+48,24],dir:[0,1,0]},
];
const starters=sources.flatMap((s,opening)=>modes.filter(m=>m.inormal.every((v,i)=>v===-s.dir[i]))
    .map(m=>({opening,inventory:rootPool.inventory,entities:[
        cube('support','1',[x,y,24]),cube('source','12',[x,y,72],s.r),
        cube('receiver','4',s.centre,m.r)],
        visits:[{id:'source',input:s.input,output:s.out},{id:'receiver',input:m.input,output:m.output}]})));

function make(state,pool){
    const tail=state.visits.at(-1),parent={visits:state.visits.slice(0,-1),
        entities:state.entities.filter(e=>e.id!==tail.id)};
    if(validationParents.has(geometryKey(parent)))return null;
    const candidate=closeGravityState(state,area,pool.kit);
    if(!candidate)return null;
    const layout=geometryKey(candidate.geometry.plan);
    if(heldLayouts.has(layout))return null;
    assert.equal(candidate.geometry.scheme.ball.initial_speed_mps,0);
    assert(candidate.geometry.plan.entities.every(e=>e.center_mm.every(n=>Number.isInteger((n-24)/48))));
    return {layout,opening:state.opening,state,extra:pool.extras,...candidate.geometry};
}

const unavailable=new Set(heldLayouts),reserved=new Set();
const archives=[];
const depths=[];
const outputFile=resolve(output,'bullet-samples.json');
mkdirSync(output,{recursive:true});
const priorRun=existsSync(outputFile)?read(outputFile):null;
if(priorRun){
    assert.equal(priorRun.physicsRevision,physicsRevision);
    assert.equal(priorRun.trainSHA256,sha(readFileSync(resolve(baseline,'train.jsonl'))));
}
const checkpointed=new Map((priorRun?.samples??[]).map(row=>[row.layout,row]));
function save(){
    writeFileSync(outputFile,JSON.stringify({physicsRevision,trainSHA256:sha(readFileSync(resolve(baseline,'train.jsonl'))),
        inventories:extras,depths,samples:[...checkpointed.values()]})+'\n');
}

function openPath(state){
    const headings=state.visits.slice(1).map(v=>worldPort(state.entities.find(e=>e.id===v.id),v.output).normal);
    const turn=(a,b)=>a[0]*b[1]-a[1]*b[0];
    return headings.slice(1).map((h,i)=>turn(headings[i],h)).join(',');
}
function modelOf(state,visit){return state.entities.find(e=>e.id===visit.id).model;}
function diversify(rows,n,group){
    const ordered=[...rows].sort((a,b)=>sha('20261129:'+a.layout).localeCompare(sha('20261129:'+b.layout)));
    const groups=new Map();
    for(const row of ordered){
        const key=group(row);
        if(!groups.has(key))groups.set(key,[]);
        groups.get(key).push(row);
    }
    const selected=[];
    for(let i=0;selected.length<n;i++){
        let progress=false;
        for(const bucket of groups.values()){
            if(!bucket[i])continue;
            selected.push(bucket[i]);progress=true;
            if(selected.length===n)break;
        }
        if(!progress)break;
    }
    return selected;
}

async function run(rows,blocks,limit){
    const candidates=new Map();
    for(const row of rows)if(row&&!reserved.has(row.layout)&&!unavailable.has(row.layout)&&!candidates.has(row.layout))
        candidates.set(row.layout,row);
    const set=[...candidates.values()];
    const picked=diversify(set,Math.min(set.length,limit),row=>stable([row.opening,openPath(row.state),
        modelOf(row.state,row.state.visits.at(-1)),row.extra]));
    let next=0,runs=0;
    await Promise.all(Array.from({length:Math.min(8,picked.length)},async()=>{
        while(next<picked.length){
            const row=picked[next++];
            const old=known.get(row.layout)??checkpointed.get(row.layout)?.observation;
            row.observation=old??await measureGravity(row);
            if(!old)runs++;
            assert(['success','failure','censored'].includes(row.observation.status));
        }
    }));
    for(const row of picked){
        reserved.add(row.layout);
        if(!known.has(row.layout)){
            const {state,...value}=row;
            archives.push(value);checkpointed.set(row.layout,value);
        }
    }
    const info={blocks,available:set.length,evaluated:picked.length,bulletRuns:runs,
        passed:picked.filter(row=>row.observation.status==='success').length,
        added:picked.filter(row=>!known.has(row.layout)).length};
    depths.push(info);save();console.log(JSON.stringify(info));
    return picked;
}
const four=await run(starters.map(s=>make(s,rootPool)),4,Infinity);
const openingPass=four.filter(r=>r.observation.status==='success');
assert(openingPass.length>=3);
const five=await run(openingPass.flatMap(r=>groundSuccessors(r.state,area).map(s=>make(s,rootPool))),5,Infinity);
assert(five.some(r=>r.observation.status==='success'&&!known.has(r.layout)));

let frontier=diversify(five.filter(r=>r.observation.status==='success'),18,
    row=>stable([row.opening,openPath(row.state),modelOf(row.state,row.state.visits.at(-1))]));
for(let blocks=6;blocks<=12&&frontier.length;blocks++){
    const proposals=new Map();
    for(const [index,row] of frontier.entries()){
        if(validationParents.has(geometryKey(row.state)))continue;
        const offset=(index*2+blocks)%pools.length;
        const rotated=[...pools.slice(offset),...pools.slice(0,offset)];
        const compatible=rotated.filter(pool=>fitsStock(row.state.entities,pool.inventory)).slice(0,3);
        for(const pool of compatible){
            const state={...row.state,inventory:pool.inventory};
            for(const child of groundSuccessors(state,area)){
                // Close and validate only selected routes. The final MK placement follows the last outlet.
                const layout=geometryKey(child);
                if(!proposals.has(layout))proposals.set(layout,{layout,state:child,pool});
            }
        }
    }
    const order=diversify([...proposals.values()],proposals.size,row=>
        stable([row.state.opening,openPath(row.state),modelOf(row.state,row.state.visits.at(-1)),row.pool.extras]));
    const next=[];
    for(const proposal of order){
        const child=make(proposal.state,proposal.pool);
        if(child&&!reserved.has(child.layout))next.push(child);
        if(next.length===60)break;
    }
    const byDepth=await run(next,blocks,60);
    const viable=byDepth.filter(r=>r.observation.status==='success'||r.observation.witness.length===r.plan.visits.length-2);
    frontier=diversify(viable,18,row=>stable([row.opening,openPath(row.state),modelOf(row.state,row.state.visits.at(-1))]));
}
assert(archives.some(x=>x.plan.entities.length>=6&&x.observation.status==='success'));
save();
console.log(JSON.stringify({newLayouts:archives.length,success:archives.filter(x=>x.observation.status==='success').length}));

