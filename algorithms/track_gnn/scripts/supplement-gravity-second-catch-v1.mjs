import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {naturalDropActions,groundSuccessors,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {closeGravityState,distanceToPath,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {channelPath,planScheme,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'),base=resolve(root,'output');
const previous=resolve(base,'gravity-start-success-supplement-v1');
const out=resolve(base,'gravity-start-second-catch-supplement-v1');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const src=p=>read(resolve(base,p));
const latest=read(resolve(previous,'dataset-summary.json'));
assert.equal(latest.revision,revision);
const earlier=src('gravity-start-dataset-v3/dataset-summary.json');
const three=src('gravity-start-three-layer-gnn-v2/dataset-summary.json');
const paired=src('gravity-start-coverage-supplement-v1/paired-evidence.json');
const novel=src('gravity-start-coverage-supplement-v1/novel-evidence.json');
const positive=read(resolve(previous,'full-evidence.json'));
assert([earlier,three].every(x=>x.physicsRevision===revision));
assert([paired,novel,positive].every(x=>x.revision===revision));
const area={cols:12,rows:12},budget=8,perGroup=10;
const ball={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
const key=x=>x.map(Number).sort((a,b)=>a-b).join(',');
const asExtras=stock=>Object.entries(stock).flatMap(([m,n])=>Array(n-1).fill(m.replace('.glb','')));
const blocked=new Set();
const prevent=items=>{assert.equal(items.length,3);blocked.add(key(items));};
for(const path of ['gravity-start-three-layer-beam-ablation/protocol.json','gravity-start-gcn-opening-v1/protocol.json',
    'gravity-start-short-ablation-v1/search-protocol.json'])
    src(path).stocks.forEach(prevent);
prevent([8,10,10]);
Object.values(earlier.inventories).forEach(x=>prevent(asExtras(x.inventory)));
for(const file of ['gravity-start-dataset-v3/bullet-samples.json','gravity-start-dataset-v3/three-layer-pilot.json',
    'gravity-start-three-layer-v2/bullet-samples.json'])
    src(file).samples.forEach(row=>prevent(row.extra));
src('gravity-start-opening-supplement-v1/dataset-summary.json').settings.extras.forEach(prevent);
src('gravity-start-branch-supplement-v1/dataset-summary.json').protocol.extras.forEach(prevent);
paired.matched.forEach(x=>prevent(x.extra));
novel.expanded.forEach(x=>prevent(x.extra));
positive.samples.forEach(row=>prevent(asExtras(row.inventory)));
src('gravity-start-coverage-supplement-v1/short-evidence.json').samples.forEach(row=>prevent(asExtras(row.inventory)));

const heldFamilies=new Set(['validation','test'].flatMap(k=>three.splits[k].families));
const heldLayouts=new Set([earlier.split,three.splits].flatMap(s=>['validation','test'].flatMap(k=>s[k].layouts)));
const seed='20261206';
const stocks=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];
    if(blocked.has(key(extra)))continue;
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const n of extra)inventory[n]++;
    stocks.push({extra,inventory});
}
stocks.sort((a,b)=>sha(seed+':'+key(a.extra)).localeCompare(sha(seed+':'+key(b.extra))));
const body=(s,id)=>s.entities.find(e=>e.id===id);
const last=s=>s.visits.at(-1);
function beforeLanding(row){
    const {plan,flight}=row;
    const i=plan.visits.findIndex(v=>v.id===flight.to);
    assert(i>=2);
    const allRoute=new Set(plan.visits.map(v=>v.id));
    const visits=plan.visits.slice(0,i),live=new Set(visits.map(v=>v.id));
    const upper=plan.entities.filter(e=>live.has(e.id));
    const entities=plan.entities.filter(e=>live.has(e.id)||(!allRoute.has(e.id)&&upper.some(p=>
        p.center_mm[2]>e.center_mm[2]&&p.center_mm[0]===e.center_mm[0]&&p.center_mm[1]===e.center_mm[1])));
    return {entities,visits};
}
const type=s=>s.visits.map(v=>body(s,v.id).model).join('→');
const family=s=>s.visits.slice(0,2).map(v=>body(s,v.id).model).join('→');
const sourceRoutes=[...positive.samples.filter(r=>r.flight),
    ...paired.matched.flatMap(g=>g.actions.flatMap(a=>a.rows)),
    ...novel.expanded.flatMap(g=>g.action.rows)];
const templates=new Map();
for(const route of sourceRoutes){
    if(route.observation.status!=='success')continue;
    const state=beforeLanding(route),id=geometryKey(state);
    if(!heldFamilies.has(type(state))&&!templates.has(id))templates.set(id,state);
}
const allTemplates=[...templates].sort(([a],[b])=>sha(seed+a).localeCompare(sha(seed+b)));
const categories=['12→4','12→10','11→4'];
assert(categories.every(name=>allTemplates.some(([,p])=>family(p)===name)));
const selected=[];
for(const stock of stocks){
    if(selected.length===8)break;
    const groups=categories.map(name=>allTemplates.filter(([,p])=>family(p)===name
        &&fitsStock([...p.entities,{model:'MK'}],stock.inventory)));
    if(groups.some(r=>r.length===0))continue;
    selected.push({...stock,parents:groups.map(g=>g[(selected.length*3)%g.length][0])});
}
assert.equal(selected.length,8);
const protocol={revision,seed,area,budget,perGroup,selected: selected.map(({extra,parents})=>({extra,parents})),
    keptValidation:latest.files.validation,keptTest:latest.files.test,trainBefore:latest.files.train,
    generatorSha256:sha(readFileSync(new URL('./lib/two-layer-natural-drop.mjs',import.meta.url)))};
const signature=sha(stable(protocol));
mkdirSync(resolve(out,'evidence'),{recursive:true});
const save=(p,text)=>{const tmp=p+'.tmp';writeFileSync(tmp,text);renameSync(tmp,p);};
const {WTrack}=renderedCatalog();
const memo=new Map();
let physicalRuns=0;
function measured(entry,options){
    const {scheme,plan}=entry;
    const k=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,options,
        plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(k)){
        physicalRuns++;
        memo.set(k,measureGravity(entry,options).catch(error=>{memo.delete(k);throw error;}));
    }
    return memo.get(k);
}
function partial(state,kit,tag){
    const layout=geometryKey(state);
    const p=planScheme({...state,id:tag+'-'+layout.slice(0,20),title:'零初速 · 第二次接球验证'});
    const scheme=WTrack.validate({...p,kit,ball,finish:null,connections:[]});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    return {scheme,plan:state};
}
function choose(state,point){
    const e=body(state,last(state).id);
    const drop=worldPort(e,last(state).output).position_mm;
    const found=new Map();
    for(const speed of [.75,1.05,1.3]){
        for(const a of naturalDropActions(state,area,{entrySpeedMps:speed})){
            const id=geometryKey(a.state);
            if(found.has(id))continue;
            const v=last(a.state),catcher=body(a.state,v.id);
            const path=channelPath(catcher,v.input,v.output);
            const distance=point?distanceToPath([point[0],point[1],path[0][2]],path):Infinity;
            const gap=Math.round(Math.hypot(catcher.center_mm[0]-drop[0],catcher.center_mm[1]-drop[1]));
            found.set(id,{...a,id,distance,tie:sha(seed+id),kind:v.kind,model:catcher.model,gap});
        }
    }
    const ordered=[...found.values()].sort((a,b)=>(a.distance===b.distance?0:a.distance-b.distance)||a.tie.localeCompare(b.tie));
    const picked=new Map(),nearModels=new Set();
    for(const row of ordered){
        if(nearModels.has(row.model))continue;
        picked.set(row.id,row);nearModels.add(row.model);
        if(picked.size===5)break;
    }
    const variants=new Set();
    for(const row of ordered){
        if(picked.size===perGroup)break;
        if(picked.has(row.id))continue;
        const kind=stable([row.kind,row.gap,row.model]);
        if(variants.has(kind))continue;
        variants.add(kind);picked.set(row.id,row);
    }
    if(picked.size<perGroup)
        for(const row of ordered){picked.set(row.id,row);if(picked.size===perGroup)break;}
    return [...picked.values()];
}
function ranked(states){
    return [...new Map(states.map(s=>[geometryKey(s),s])).entries()].map(([id,state])=>({id,state,tie:sha(seed+id)}))
        .sort((a,b)=>a.tie.localeCompare(b.tie));
}
async function continueRoute(entry,kit){
    const all=[],seen=new Set(),flight=entry.flight;
    async function run(states,limit){
        const candidates=[];
        for(const item of ranked(states)){
            if(candidates.length>=limit)break;
            const closed=closeGravityState(item.state,area,kit,item.id);
            if(!closed)continue;
            const {scheme,plan}=closed.geometry,layout=geometryKey(plan);
            if(seen.has(layout)||heldLayouts.has(layout))continue;
            seen.add(layout);
            candidates.push({...item,scheme,plan,layout});
        }
        await Promise.all(candidates.map(async r=>{r.observation=await measured(r,{additionalLandingIds:[flight.to]});}));
        all.push(...candidates);
        return candidates;
    }
    await run([entry.state],1);
    const children=groundSuccessors(entry.state,area);
    const first=await run(children,4);
    const priority=(a,b)=>Number(b.observation.status==='success')-Number(a.observation.status==='success')
        ||b.observation.witness.length-a.observation.witness.length
        ||(b.observation.time_s??0)-(a.observation.time_s??0)||a.tie.localeCompare(b.tie);
    await run([...first].sort(priority).slice(0,3).flatMap(r=>groundSuccessors(r.state,area)),budget-all.length);
    if(all.length<budget)await run(children,budget-all.length);
    const passed=all.filter(x=>x.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s);
    return {probes:all.length,passed:passed.length,censored:all.filter(x=>x.observation.status==='censored').length,
        best:passed[0]?{layout:passed[0].layout,scheme:passed[0].scheme,plan:passed[0].plan,observation:passed[0].observation}:null,
        evidence:all.map(({layout,observation})=>({layout,observation}))};
}
const groups=[];
for(const stock of selected){
    const file=resolve(out,'evidence',stock.extra.join('-')+'.json');
    if(existsSync(file)){
        const cached=read(file);
        assert.equal(cached.signature,signature);
        groups.push(...cached.groups);
        continue;
    }
    const kit=searchKit(stock.inventory),current=[];
    for(const parentId of stock.parents){
        const parent={...templates.get(parentId),inventory:stock.inventory};
        const parentObservation=await measured(partial(parent,kit,'upper-outlet'),{inspectDropFrom:last(parent).id});
        if(!parentObservation.witness.some(v=>v.id===last(parent).id))continue;
        const options=choose(parent,parentObservation.dropPoint_mm);
        if(options.length<2)continue;
        const optionsMeasured=[];
        for(let i=0;i<options.length;i+=4){
            optionsMeasured.push(...await Promise.all(options.slice(i,i+4).map(async action=>{
                const local=await measured(partial(action.state,kit,'catch-only'),{additionalLandingIds:[action.flight.to]});
                const passed=local.witness.some(w=>w.id===action.flight.to);
                const id=sha(stable([parentId,action.id,stock.inventory]));
                return {...action,labelId:id,local,passed};
            })));
        }
        const positives=optionsMeasured.filter(e=>e.passed);
        for(let i=0;i<positives.length;i+=2){
            await Promise.all(positives.slice(i,i+2).map(async a=>{a.continuation=await continueRoute(a,kit);}));
        }
        current.push({parentId,parent,parentObservation,extra:stock.extra,actions:optionsMeasured});
    }
    save(file,JSON.stringify({signature,groups:current})+'\n');
    groups.push(...current);
    console.log(JSON.stringify({extra:stock.extra,groups:current.length,actions:current.flatMap(g=>g.actions).length,
        secondCatch:current.flatMap(g=>g.actions).filter(a=>a.passed).length,
        terminal:current.flatMap(g=>g.actions).filter(a=>a.continuation?.best).length}));
}
const existing=Object.fromEntries(['train','validation','test'].map(name=>{
    const text=readFileSync(resolve(previous,name+'.jsonl'),'utf8');assert.equal(sha(text),latest.files[name]);return [name,text];
}));
const before=existing.train.trim().split(/\r?\n/).flatMap(l=>JSON.parse(l).labels.filter(Boolean));
const used=new Set(before.map(y=>y.layout));
const encoded=[];
let mixed=0;
for(const group of groups){
    const inputs=group.actions.map(action=>({...action,parent:group.parent}));
    const [joined,...rest]=groupGravityCandidates(inputs,{version:MULTIDROP_VERSION});
    assert.equal(rest.length,0);
    assert(joined.graph.choices.every(i=>joined.graph.nodes[i].slice(-2).join(',')==='0,1'));
    const labels=joined.indices.map(i=>{
        const e=inputs[i],time=e.continuation?.best?.observation.time_s??null;
        if(!e.passed&&e.local.status==='censored')return null;
        assert(!used.has(e.labelId));used.add(e.labelId);
        return {layout:e.labelId,through:Number(e.passed),reached:time===null?null:1,time,
            continuationReached:time!==null?1:e.continuation?.probes===budget&&e.continuation.censored===0?0:null};
    });
    if(!labels.some(Boolean))continue;
    mixed+=Number(labels.some(x=>x?.through===1)&&labels.some(x=>x?.through===0));
    encoded.push({parentKey:group.parentId,kind:'three-layer-second-catch',graph:joined.graph,labels});
}
const labels=encoded.flatMap(r=>r.labels).filter(Boolean);
assert(labels.some(r=>r.through===1)&&labels.some(r=>r.through===0));
const file=encoded.map(r=>JSON.stringify(r)).join('\n')+'\n';
existing.train+=file;
for(const [k,value] of Object.entries({...existing,'second-catch-only':file}))save(resolve(out,k+'.jsonl'),value);
const raw=groups.flatMap(g=>g.actions);
const stats={signature,protocol,groups:encoded.length,mixed,geometries:new Set(groups.map(x=>x.parentId)).size,
    proposed:raw.length,added:labels.length,uncertain:raw.length-labels.length,actualCalls:physicalRuns,
    catching:labels.filter(x=>x.through===1).length,missedCatch:labels.filter(x=>x.through===0).length,
    terminal:labels.filter(x=>x.reached===1).length,
    controlledTerminalMiss:labels.filter(x=>x.continuationReached===0).length,
    types:[...new Set(raw.map(a=>a.kind))],models:[...new Set(raw.map(a=>a.model))].sort((a,b)=>Number(a)-Number(b)),
    successfulModels:[...new Set(raw.filter(a=>a.passed).map(a=>a.model))].sort((a,b)=>Number(a)-Number(b)),
    downstreamProbes:raw.reduce((n,row)=>n+(row.continuation?.probes??0),0),
    fullDownstream:raw.filter(r=>r.continuation?.probes===budget).length,
    trainBefore:before.length,trainAfter:before.length+labels.length,
    files:Object.fromEntries(Object.entries(existing).map(([k,v])=>[k,sha(v)]))};
save(resolve(out,'dataset-summary.json'),JSON.stringify(stats,null,2)+'\n');
console.log(JSON.stringify(stats));

