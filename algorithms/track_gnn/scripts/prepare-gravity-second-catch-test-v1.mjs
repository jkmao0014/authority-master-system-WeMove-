import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {planScheme,channelPath} from './lib/rendered-two-layer-plans-v1.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {naturalDropActions,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {measureGravity,distanceToPath} from './lib/gravity-start-search-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'),output=resolve(root,'output');
const out=resolve(output,'gravity-start-gcn-second-catch-v1');
const read=p=>JSON.parse(readFileSync(resolve(output,p),'utf8'));
const label=read('gravity-start-three-layer-gnn-v2/dataset-summary.json');
const previous=read('gravity-start-short-ablation-v1/search-protocol.json');
const supplement=read('gravity-start-second-catch-supplement-v1/dataset-summary.json');
assert.equal(previous.physicsRevision,revision);
assert.equal(supplement.protocol.revision,revision);
const area=previous.area;
const seeds=previous.seeds,budget=previous.budget,beamWidth=previous.beamWidth;
const stockKey=a=>a.map(Number).sort((a,b)=>a-b).join(',');
const extras=inventory=>Object.entries(inventory).flatMap(([m,n])=>Array(n-1).fill(m.replace('.glb','')));
const excluded=new Set();
const exclude=value=>{assert.equal(value.length,3);excluded.add(stockKey(value));};
for(const [p,f] of [
    ['gravity-start-short-ablation-v1/search-protocol.json','stocks'],
    ['gravity-start-three-layer-beam-ablation/protocol.json','stocks'],
    ['gravity-start-gcn-opening-v1/protocol.json','stocks'],
])read(p)[f].forEach(exclude);
Object.values(read('gravity-start-dataset-v3/dataset-summary.json').inventories)
    .forEach(x=>exclude(extras(x.inventory)));
for(const path of ['gravity-start-dataset-v3/bullet-samples.json',
    'gravity-start-dataset-v3/three-layer-pilot.json','gravity-start-three-layer-v2/bullet-samples.json'])
    read(path).samples.forEach(x=>exclude(x.extra));
read('gravity-start-opening-supplement-v1/dataset-summary.json').settings.extras.forEach(exclude);
read('gravity-start-branch-supplement-v1/dataset-summary.json').protocol.extras.forEach(exclude);
read('gravity-start-coverage-supplement-v1/paired-evidence.json').matched.forEach(x=>exclude(x.extra));
read('gravity-start-coverage-supplement-v1/novel-evidence.json').expanded.forEach(x=>exclude(x.extra));
for(const f of ['gravity-start-success-supplement-v1/full-evidence.json','gravity-start-coverage-supplement-v1/short-evidence.json'])
    read(f).samples.forEach(x=>exclude(extras(x.inventory)));
supplement.protocol.selected.forEach(x=>exclude(x.extra));
const available=[];
const seed='20261207';
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const test=[a,b,c];if(!excluded.has(stockKey(test)))available.push(test);
}
available.sort((a,b)=>sha(seed+stockKey(a)).localeCompare(sha(seed+stockKey(b))));
const stocks=[2,3].flatMap(n=>available.filter(a=>new Set(a).size===n).slice(0,3));
assert.equal(stocks.length,6);
const settings={stocks,seeds,budget,beamWidth,area,revision,excludedStocks:excluded.size,selectionSeed:seed,
    actionLimit:20,trialSlots:6,heldOutUpstreamFamilies:label.splits.test.families,
    trainSha256:supplement.files.train};
mkdirSync(out,{recursive:true});
writeFileSync(resolve(out,'test-protocol.json'),JSON.stringify(settings,null,2)+'\n');
console.log(JSON.stringify(settings));

const inventoryOf=extra=>{
    const s=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const m of extra)s[m]++;
    return s;
};
const find=(s,id)=>s.entities.find(e=>e.id===id);
const last=s=>s.visits.at(-1);
const layouts=new Set(label.splits.test.layouts);
const templates=new Map();
for(const file of ['gravity-start-dataset-v3/three-layer-pilot.json','gravity-start-three-layer-v2/bullet-samples.json']){
    for(const r of read(file).samples){
        if(!layouts.has(r.layout)||!r.observation.witness.some(w=>w.id===r.flight.from))continue;
        const {plan,flight}=r,i=plan.visits.findIndex(v=>v.id===flight.to);
        assert(i>=2);
        const visits=plan.visits.slice(0,i), ids=new Set(visits.map(v=>v.id));
        const routeIds=new Set(plan.visits.map(v=>v.id));
        const upper=plan.entities.filter(e=>ids.has(e.id));
        const entities=plan.entities.filter(e=>ids.has(e.id)||!routeIds.has(e.id)&&upper.some(p=>
            p.center_mm[0]===e.center_mm[0]&&p.center_mm[1]===e.center_mm[1]&&p.center_mm[2]>e.center_mm[2]));
        const parent={entities,visits},key=geometryKey(parent);
        const family=visits.map(v=>find(parent,v.id).model).join('→');
        assert(label.splits.test.families.includes(family));
        if(!templates.has(key))templates.set(key,{parent,key,family});
    }
}
const {WTrack}=renderedCatalog(),ball={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
function scheme(state,kit){
    const layout=geometryKey(state);
    const plan=planScheme({...state,id:'frozen-second-catch-'+layout.slice(0,16),title:'留出开局试验'});
    const value=WTrack.validate({...plan,kit,ball,finish:null,connections:[]});
    assert.deepEqual(WTrack.structuralIssues(value),[]);
    return value;
}
const counts=new Map(),memo=new Map();
function measured(state,kit,options){
    const k=sha(stable([state.entities,state.visits,options]));
    if(!memo.has(k))memo.set(k,measureGravity({plan:state,scheme:scheme(state,kit)},options));
    return memo.get(k);
}
function pick(parent,point){
    const evidence=new Map();
    for(const row of naturalDropActions(parent,area,{entrySpeedMps:1.3})){
        const k=geometryKey(row.state);
        if(evidence.has(k))continue;
        const v=last(row.state),b=find(row.state,v.id);
        const path=channelPath(b,v.input,v.output);
        const dist=point?distanceToPath([point[0],point[1],path[0][2]],path):Infinity;
        evidence.set(k,{...row,key:k,dist,kind:v.kind,model:b.model,tie:sha(seed+k)});
    }
    const ordered=[...evidence.values()].sort((a,b)=>(a.dist===b.dist?0:a.dist-b.dist)||a.tie.localeCompare(b.tie));
    const buckets=new Map(),selected=new Map(),seenModel=new Set();
    for(const trial of ordered){
        if(!seenModel.has(trial.model)&&selected.size<8){
            selected.set(trial.key,trial);seenModel.add(trial.model);
        }
        const key=stable([trial.kind,trial.flight.receiverCenter_mm,trial.model]);
        if(!buckets.has(key))buckets.set(key,[]);
        buckets.get(key).push(trial);
    }
    for(let i=0;selected.size<settings.actionLimit;i++){
        let more=false;
        for(const list of buckets.values()){
            if(!list[i])continue;
            more=true;selected.set(list[i].key,list[i]);
            if(selected.size===settings.actionLimit)break;
        }
        if(!more)break;
    }
    return [...selected.values()];
}
const groups=[];
for(const stock of stocks){
    const inventory=inventoryOf(stock),kit=searchKit(inventory),usedFamilies=new Set();
    const pool=[...templates.values()].filter(t=>fitsStock([...t.parent.entities,{model:'MK'}],inventory))
        .sort((a,b)=>(counts.get(a.key)??0)-(counts.get(b.key)??0)||sha(seed+a.key).localeCompare(sha(seed+b.key)));
    let added=0;
    for(const t of pool){
        if(usedFamilies.has(t.family))continue;
        const parent={...t.parent,inventory};
        const local=await measured(parent,kit,{inspectDropFrom:last(parent).id});
        if(!local.witness.some(w=>w.id===last(parent).id))continue;
        const actions=pick(parent,local.dropPoint_mm);
        if(actions.length<settings.trialSlots)continue;
        for(let i=0;i<actions.length;i+=8){
            await Promise.all(actions.slice(i,i+8).map(async a=>{
                const obs=await measured(a.state,kit,{additionalLandingIds:[a.flight.to]});
                a.passed=obs.witness.some(w=>w.id===a.flight.to)?1:obs.status==='censored'?null:0;
            }));
        }
        assert(actions.filter(a=>a.passed!==null).length>=settings.trialSlots);
        groups.push({extra:stock,parent,parentKey:t.key,family:t.family,launch:local,actions});
        counts.set(t.key,(counts.get(t.key)??0)+1);
        usedFamilies.add(t.family);
        if(++added>=2)break;
    }
    assert(added>0);
}
assert(groups.some(g=>g.actions.some(a=>a.passed===1)));
writeFileSync(resolve(out,'fixed-prefix-test.json'),JSON.stringify({settings,groups})+'\n');
console.log(JSON.stringify({fixedGroups:groups.length,uniquePrefixes:counts.size,
    actions:groups.reduce((a,g)=>a+g.actions.length,0),passing:groups.reduce((n,g)=>n+g.actions.filter(a=>a.passed===1).length,0)}));

