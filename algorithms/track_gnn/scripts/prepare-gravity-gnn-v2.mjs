import assert from 'node:assert/strict';
import {copyFileSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision as physicsRevision} from '../../../packages/marble-physics/bullet.mjs';
import {groundSuccessors,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {closeGravityState} from './lib/gravity-start-search-v1.mjs';
import {FEATURE_VERSION,geometryKey,groupGravityCandidates} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const platform=resolve(PROJECT_ROOT,'../..');
const baseline=resolve(platform,'output/gravity-start-gnn-v1');
const output=resolve(process.argv[2]??resolve(platform,'output/gravity-start-dataset-v2'));
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const jsonl=file=>readFileSync(file,'utf8').trim().split(/\r?\n/).map(JSON.parse);
const base=read(resolve(baseline,'dataset-summary.json'));
assert.equal(base.version,FEATURE_VERSION);
const original=jsonl(resolve(baseline,'train.jsonl'));
const oldLabels=new Map(original.flatMap(row=>row.labels).filter(Boolean).map(label=>[label.layout,label]));
const reserved=new Set([...base.split.validation.layouts,...base.split.test.layouts]);
const validationParents=new Set(jsonl(resolve(baseline,'validation.jsonl')).map(row=>row.parentKey));
const extra=read(resolve(output,'bullet-samples.json'));
assert.equal(extra.physicsRevision,physicsRevision);
assert.equal(extra.trainSHA256,sha(readFileSync(resolve(baseline,'train.jsonl'))));
const byLayout=new Map();
const sourceArchive=read(resolve(platform,'output/gravity-start-search-v1/suite-results.json'));
for(const {kit,searchId} of sourceArchive){
    if(base.heldOutKits.includes(kit))continue;
    const evidence=read(resolve(PROJECT_ROOT,'output/platform-web/gravity',searchId,'search-evidence.json'));
    for(const row of evidence.candidates){
        const key=geometryKey(row.plan);
        if(oldLabels.has(key)&&['success','failure'].includes(row.observation.status)&&!byLayout.has(key))byLayout.set(key,row);
    }
}
assert.equal(byLayout.size,oldLabels.size);
const censored=[];
for(const row of extra.samples){
    const key=geometryKey(row.plan);
    assert.equal(key,row.layout);
    assert(!reserved.has(key)&&!byLayout.has(key),'新增数据与冻结划分冲突或重复');
    if(row.observation.status==='censored'){censored.push(key);continue;}
    assert(['success','failure'].includes(row.observation.status));
    byLayout.set(key,row);
}

const area={cols:12,rows:12};
const groups=new Map(),lengths={},newRows=[];
for(const [layout,row] of byLayout){
    const {plan,scheme,observation}=row;
    assert.equal(scheme.ball.initial_speed_mps,0);
    const inventory=Object.fromEntries(scheme.kit.data.items.map(i=>[i.definition.model_id.slice(9),i.quantity]));
    assert(fitsStock(plan.entities,inventory));
    assert.equal(plan.entities.length,scheme.instances.length);
    assert.equal(plan.entities.find(e=>e.id===plan.visits[0].id).model,'12');
    assert.equal(plan.entities.find(e=>e.id===plan.visits[1].id).model,'4');
    const state={inventory,opening:row.opening,entities:plan.entities.filter(e=>e.id!=='finish'),visits:plan.visits.slice(0,-1)};
    const last=state.visits.at(-1);
    const parent={...state,visits:state.visits.slice(0,-1),entities:state.entities.filter(e=>e.id!==last.id)};
    const parentKey=geometryKey(parent);
    assert(!validationParents.has(parentKey));
    const label={layout,reached:Number(observation.status==='success'),
        through:Number(observation.witness.length===state.visits.length-1),time:observation.time_s};
    if(label.reached)assert(label.through&&label.time>0);
    if(oldLabels.has(layout))assert.deepEqual(label,oldLabels.get(layout));
    else newRows.push({parentKey,layout,label,row});
    const key=stable([parentKey,parent.entities,parent.visits,inventory]);
    if(!groups.has(key))groups.set(key,{parent,parentKey,inventory,options:new Map()});
    groups.get(key).options.set(layout,{state,label});
    const n=scheme.instances.length;
    lengths[n]??={count:0,pass:0,added:0,newPass:0};
    lengths[n].count++;
    lengths[n].pass+=label.reached;
    if(!oldLabels.has(layout)){lengths[n].added++;lengths[n].newPass+=label.reached;}
}

const train=[];
for(const {parent,parentKey,inventory,options} of groups.values()){
    const kit=searchKit(inventory);
    if(parent.visits.length>=2){
        for(const state of groundSuccessors(parent,area)){
            const next=closeGravityState(state,area,kit);
            if(!next)continue;
            const signature=geometryKey(next.geometry.plan);
            if(!options.has(signature))options.set(signature,{state,label:null});
        }
    }
    const rows=[...options.values()];
    const value=groupGravityCandidates(rows);
    assert.equal(value.length,1);
    const {graph,indices}=value[0];
    train.push({parentKey,graph,labels:indices.map(i=>rows[i].label)});
}
const labels=train.flatMap(r=>r.labels).filter(Boolean),layoutSet=new Set(labels.map(l=>l.layout));
assert.equal(layoutSet.size,byLayout.size);
assert.equal(layoutSet.size,labels.length);
assert(labels.every(l=>!reserved.has(l.layout)));
writeFileSync(resolve(output,'train.jsonl'),train.map(r=>JSON.stringify(r)).join('\n')+'\n');
for(const name of ['validation','test']){
    copyFileSync(resolve(baseline,name+'.jsonl'),resolve(output,name+'.jsonl'));
    assert.equal(sha(readFileSync(resolve(baseline,name+'.jsonl'))),sha(readFileSync(resolve(output,name+'.jsonl'))));
}
const counts={groups:train.length,actions:labels.length,pass:labels.filter(x=>x.reached).length,
    fail:labels.filter(x=>!x.reached).length,shortActions:(lengths[4]?.count??0)+(lengths[5]?.count??0),
    siblingGroups:train.filter(r=>r.labels.filter(Boolean).length>=2).length,
    informativeSiblingGroups:train.filter(r=>r.labels.some(x=>x?.reached)&&r.labels.some(x=>x?.reached===0)).length,
    layouts:labels.map(x=>x.layout)};
const short=newRows.filter(x=>x.row.scheme.instances.length<=5),long=newRows.filter(x=>x.row.scheme.instances.length>=6);
function coverage(rows){
    const model=new Set(),poses=new Set(),channels=new Set(),turnShapes=new Set();
    const term={};
    for(const {row} of rows){
        const v=row.plan.visits.at(-2),e=row.plan.entities.find(x=>x.id===v.id);
        model.add(e.model);poses.add(stable([e.model,e.r]));channels.add(stable([e.model,v.input,v.output]));
        const structure=row.plan.visits.map(visit=>{
            const body=row.plan.entities.find(x=>x.id===visit.id);
            return [body.center_mm,visit.id==='finish'];
        });
        turnShapes.add(stable(structure));
        term[row.observation.termination]=(term[row.observation.termination]??0)+1;
    }
    return {count:rows.length,passes:rows.filter(x=>x.label.reached).length,models:[...model].sort((a,b)=>Number(a)-Number(b)),
        poses:poses.size,channels:channels.size,shapes:turnShapes.size,termination:term};
}
const added={short:coverage(short),long:coverage(long),
    byInventory:Object.fromEntries([...new Set(newRows.map(x=>x.row.extra.join(',')))].map(id=>
        [id,newRows.filter(x=>x.row.extra.join(',')===id).length]))};
const summary={version:FEATURE_VERSION,heldOutKits:base.heldOutKits,physicsRevision,
    originals:oldLabels.size,newLabels:newRows.length,censored:censored.length,countsByLength:lengths,addition:added,
    split:{train:counts,validation:base.split.validation,test:base.split.test},inventories:base.inventories};
writeFileSync(resolve(output,'dataset-summary.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify({counts:{...counts,layouts:undefined},lengths,added,censored:censored.length}));

