import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {groundSuccessors} from './lib/two-layer-natural-drop.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {closeGravityState,gravityInput} from './lib/gravity-start-search-v1.mjs';
import {FEATURE_VERSION,geometryKey,groupGravityCandidates} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,stable} from './lib/platform-simulation.mjs';

const platform=resolve(PROJECT_ROOT,'../..');
const out=resolve(process.argv[2]??resolve(platform,'output/gravity-start-gnn-v1'));
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const suite=read(resolve(platform,'output/gravity-start-search-v1/suite-results.json'));
const held=new Set(['05','08','09']);
const all=new Map();
const sourceInventories={};
let rawCount=0;
for(const trial of suite){
    const round=read(resolve(PROJECT_ROOT,'output/platform-web/gravity',trial.searchId,'search-evidence.json'));
    const settings=gravityInput(round.input);
    sourceInventories[trial.kit]=round.input;
    for(const candidate of round.candidates){
        assert.equal(candidate.scheme.ball.initial_speed_mps,0);
        const signature=geometryKey(candidate.plan);
        if(!all.has(signature))all.set(signature,[]);
        all.get(signature).push({...candidate,settings,kitNumber:trial.kit,signature});
        rawCount++;
    }
}
const entries=[],blocked=[];
for(const [signature,rows] of all){
    const observed=rows.filter(row=>['success','failure'].includes(row.observation.status));
    if(!observed.length){blocked.push({signature,reason:'censored-only'});continue;}
    const agree=observed.every(row=>{
        const a=row.observation,b=observed[0].observation;
        return a.status===b.status&&a.witness.length===b.witness.length&&
            (a.status==='failure'||Math.abs(a.time_s-b.time_s)<=1/240);
    });
    if(!agree){blocked.push({signature,reason:'duplicate-physics-conflict'});continue;}
    const train=observed.find(row=>!held.has(row.kitNumber));
    if(!train&&rows.some(row=>!held.has(row.kitNumber))){
        blocked.push({signature,reason:'overlap-with-censored-train-inventory'});continue;
    }
    const row=train??observed[0];
    const state={visits:row.plan.visits.slice(0,-1),entities:row.plan.entities.filter(e=>e.id!=='finish'),
        opening:row.opening,inventory:row.settings.inventory};
    const parent={visits:state.visits.slice(0,-1),entities:state.entities.filter(e=>e.id!==state.visits.at(-1).id),
        opening:row.opening,inventory:state.inventory};
    assert(parent.visits.length>=1);
    const parentKey=geometryKey(parent);
    const split=train?(parseInt(parentKey.slice(0,8),16)%5===0?'validation':'train'):'test';
    const label={layout:signature,reached:Number(row.observation.status==='success'),
        through:Number(row.observation.witness.length===state.visits.length-1),
        time:row.observation.time_s};
    if(label.reached)assert(label.through&&label.time>0);
    entries.push({split,row,parent,parentKey,state,label});
}

const datasets={train:[],validation:[],test:[]};
const groups=new Map();
for(const a of entries){
    const key=stable([a.split,a.parentKey,a.parent.entities,a.parent.visits,a.parent.inventory]);
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(a);
}
for(const batch of groups.values()){
    const {row,parent,parentKey,split}=batch[0];
    const {area,inventory}=row.settings;
    const kit=searchKit(inventory);
    const options=new Map(batch.map(b=>[b.row.signature,{state:b.state,label:b.label}]));
    if(parent.visits.length>=2){
        for(const state of groundSuccessors(parent,area)){
            const candidate=closeGravityState(state,area,kit);
            if(!candidate)continue;
            const signature=geometryKey(candidate.geometry.plan);
            if(!options.has(signature))options.set(signature,{state,label:null});
        }
    }
    const rows=[...options.values()];
    const grouped=groupGravityCandidates(rows);
    assert.equal(grouped.length,1);
    const {graph,indices}=grouped[0];
    datasets[split].push({parentKey,graph,labels:indices.map(i=>rows[i].label)});
}
mkdirSync(out,{recursive:true});
const counts={};
for(const [split,rows] of Object.entries(datasets)){
    const labels=rows.flatMap(r=>r.labels).filter(Boolean);
    counts[split]={groups:rows.length,actions:labels.length,pass:labels.filter(x=>x.reached).length,
        fail:labels.filter(x=>!x.reached).length,
        shortActions:rows.filter(r=>r.graph.context.at(-1)<=2/16).reduce((sum,x)=>sum+x.labels.filter(Boolean).length,0),
        siblingGroups:rows.filter(r=>r.labels.filter(Boolean).length>=2).length,
        informativeSiblingGroups:rows.filter(r=>r.labels.some(x=>x?.reached)&&r.labels.some(x=>x?.reached===0)).length,
        layouts:labels.map(x=>x.layout)};
    assert(labels.length&&counts[split].pass,split);
    writeFileSync(resolve(out,split+'.jsonl'),rows.map(x=>JSON.stringify(x)).join('\n')+'\n');
}
assert.equal(new Set(Object.values(counts).flatMap(x=>x.layouts)).size,entries.length);
const trainedParents=new Set([...datasets.train,...datasets.validation].map(r=>r.parentKey));
const summary={version:FEATURE_VERSION,heldOutKits:[...held],rawLayouts:rawCount,uniqueLayouts:all.size,
    excluded:blocked,testGroupsWithKnownPrefix:datasets.test.filter(x=>trainedParents.has(x.parentKey)).length,
    split:counts,inventories:sourceInventories};
writeFileSync(resolve(out,'dataset-summary.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify({...summary,inventories:undefined,excluded:blocked.length,
    split:Object.fromEntries(Object.entries(counts).map(([k,v])=>[k,{...v,layouts:undefined}]))}));

