import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {cubeRotations,I,planScheme,quaternion,worldPort,channelPath} from './lib/rendered-two-layer-plans-v1.mjs';
import {bearing} from './lib/rendered-reverse-descent-v3.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {gravityThreeLayerMiddleExtensions} from './lib/gravity-three-layer-search-v1.mjs';
import {fitsStock,groundSuccessors,naturalDropActions,supportVariants} from './lib/two-layer-natural-drop.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const prior=resolve(root,'output/gravity-start-coverage-supplement-v1');
const out=resolve(root,'output/gravity-start-success-supplement-v1');
mkdirSync(out,{recursive:true});
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const local=p=>read(resolve(prior,p));
const short=local('short-evidence.json'),novel=local('novel-evidence.json'),summary=local('dataset-summary.json');
assert.equal(short.revision,revision);assert.equal(novel.revision,revision);
const split=Object.fromEntries(['train','validation','test'].map(k=>{
    const text=readFileSync(resolve(prior,k+'.jsonl'),'utf8');assert.equal(sha(text),summary.files[k]);return [k,text];
}));
const existing=new Set(Object.values(split).flatMap(x=>x.trim().split(/\r?\n/).flatMap(l=>JSON.parse(l).labels.filter(Boolean).map(y=>y.layout))));
const seen=new Set([...existing,...short.samples.map(r=>r.layout),...novel.expanded.flatMap(r=>r.action.rows.map(x=>x.layout))]);
const catalog=renderedCatalog(), {WTrack}=catalog;
const ball={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
const abs=(a,b)=>a.every((v,i)=>Math.abs(v-b[i])<.02);
const part=(id,model,center_mm,r=I)=>({id,model,center_mm,r,quaternion_xyzw:quaternion(r)});
const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
for(const m of ['2','3','4'])inventory[m]++;
const kit=searchKit(inventory),x=168,y=-264,area={cols:12,rows:12};
const all=[],shortRows=[];
const successful=row=>row.observation.status==='success';
const last=s=>s.visits.at(-1);
const body=(s,id)=>s.entities.find(e=>e.id===id);
async function simulate(rows){
    for(let i=0;i<rows.length;i+=8){
        await Promise.all(rows.slice(i,i+8).map(async item=>{
            item.observation=await measureGravity(item,item.options);
        }));
    }
    all.push(...rows);
}
function checkSupports(entities){
    return entities.every(e=>{
        if(e.center_mm[2]===24)return true;
        const below=entities.find(b=>abs(b.center_mm,[e.center_mm[0],e.center_mm[1],e.center_mm[2]-48]));
        return below&&bearing(e,'bottom').passed&&bearing(below,'top').passed;
    });
}
function shortCandidate(entities,visits,family,{verifyVerticalBores=false}={}){
    if(!fitsStock(entities,inventory)||!checkSupports(entities))return;
    const plan={entities,visits},layout=geometryKey(plan);
    if(seen.has(layout))return;
    const base=planScheme({...plan,id:'short-success-'+layout.slice(0,20),title:'零初速短轨道 · '+entities.length+'块'});
    const scheme=WTrack.validate({...base,kit,ball,description:'验证出球、通道与 MK 捕获。'});
    if(WTrack.structuralIssues(scheme).length)return;
    seen.add(layout);
    shortRows.push({plan,scheme,layout,inventory,family,options:{verifyVerticalBores}});
}

const rotations=cubeRotations(),shafts=[];
for(const model of Array.from({length:11},(_,i)=>String(i+2))){
    const record=catalog.proof.models.find(m=>m.modelId==='rendered/'+model);
    for(const ch of record.channels.filter(ch=>ch.path.kind==='straight'&&!ch.terminal)){
        for(const r of rotations){
            const source=part('source',model,[x,y,72],r);
            if(!bearing(source,'bottom').passed||!bearing(source,'top').passed)continue;
            for(const [input,output] of [[ch.inputPortId,ch.outputPortId],[ch.outputPortId,ch.inputPortId]]){
                const a=worldPort(source,input),b=worldPort(source,output);
                if(!abs(a.normal,[0,0,1])||!abs(b.normal,[0,0,-1]))continue;
                if(!channelPath(source,input,output).every(p=>Math.hypot(p[0]-x,p[1]-y)<.02))continue;
                shafts.push({source,input,output});
                shortCandidate([source,part('finish','MK',[x,y,24])],
                    [{id:'source',input,output},{id:'finish',input:'z+:1'}],'two-vertical');
            }
        }
    }
}
const shaftPairs=[];
for(const entry of shafts){
    for(const transfer of shafts){
        shaftPairs.push({entry,transfer,hash:sha(stable([entry,transfer]))});
    }
}
shaftPairs.sort((a,b)=>a.hash.localeCompare(b.hash));
const bins=new Map();
for(const row of shaftPairs){
    const key=row.entry.source.model+'→'+row.transfer.source.model;
    if(!bins.has(key))bins.set(key,[]);
    bins.get(key).push(row);
}
for(let i=0;shortRows.filter(r=>r.family==='three-vertical').length<34;i++){
    const rows=[...bins.values()].map(r=>r[i]).filter(Boolean);
    if(!rows.length)break;
    for(const {entry,transfer} of rows){
        if(shortRows.filter(r=>r.family==='three-vertical').length>=34)break;
        const a={...entry.source,center_mm:[x,y,120]},b={...transfer.source,id:'shaft',center_mm:[x,y,72]};
        shortCandidate([a,b,part('finish','MK',[x,y,24])],
            [{id:'source',input:entry.input,output:entry.output},
                {id:'shaft',input:transfer.input,output:transfer.output,closedVertical:true},
                {id:'finish',input:'z+:1'}],'three-vertical',{verifyVerticalBores:true});
    }
}
const supports=supportVariants(inventory).filter(v=>v.model!=='1');
for(const sample of short.samples.filter(r=>successful(r)&&r.family==='supported-side-drop')){
    for(const v of supports){
        const old=sample.plan.entities.find(e=>e.id==='support');
        const entities=sample.plan.entities.map(e=>e.id==='support'?part(old.id,v.model,old.center_mm,v.r):e);
        shortCandidate(entities,sample.plan.visits,'three-side-support');
    }
}
console.log(JSON.stringify({shortCandidates:shortRows.length,verticalModels:[...new Set(shafts.map(x=>x.source.model))]}));
await simulate(shortRows);
const shortProgress=Object.fromEntries([...new Set(shortRows.map(r=>r.family))].map(f=>{
    const rows=shortRows.filter(r=>r.family===f);
    return [f,[rows.length,rows.filter(successful).length]];
}));
writeFileSync(resolve(out,'short-evidence.json'),JSON.stringify({revision,samples:shortRows})+'\n');
console.log(JSON.stringify({short:shortProgress}));

const stateFrom=r=>({entities:r.plan.entities.filter(e=>e.id!=='finish'),visits:r.plan.visits.slice(0,-1),inventory:r.inventory});
function buildLong(proposals,limit,family){
    const rows=[],unique=new Map();
    for(const item of proposals){
        if(!fitsStock([...item.state.entities,{model:'MK'}],item.state.inventory))continue;
        const k=geometryKey(item.state);
        if(!unique.has(k))unique.set(k,{...item,key:k,tie:sha('positive-v1:'+k)});
    }
    const buckets=new Map();
    for(const row of [...unique.values()].sort((a,b)=>a.tie.localeCompare(b.tie))){
        const b=body(row.state,last(row.state).id);
        const group=stable([row.shape,b.model,worldPort(b,last(row.state).output).normal,row.state.entities.length]);
        if(!buckets.has(group))buckets.set(group,[]);
        buckets.get(group).push(row);
    }
    for(let i=0;rows.length<limit;i++){
        let any=false;
        for(const list of buckets.values()){
            const row=list[i];if(!row)continue;
            any=true;
            const closed=closeGravityState(row.state,area,searchKit(row.state.inventory),row.key);
            if(!closed)continue;
            const {plan,scheme}=closed.geometry,layout=geometryKey(plan);
            if(seen.has(layout))continue;
            seen.add(layout);
            rows.push({plan,layout,flight:row.flight,inventory:row.state.inventory,shape:row.shape,scheme:{...scheme,
                name:'零初速 · 三层 · '+plan.entities.length+'块',description:'以 Bullet 验证两次下降和最终 MK 捕获。'},
                family,options:{additionalLandingIds:[row.flight.to]}});
            if(rows.length===limit)break;
        }
        if(!any)break;
    }
    return rows;
}
const goodNovel=novel.expanded.flatMap(x=>x.action.rows.filter(successful).map(r=>({...r,inventory:x.parent.inventory,shape:x.shape})));
function extensions(pool){
    return pool.flatMap(r=>groundSuccessors(stateFrom(r),area).map(state=>({state,shape:r.shape,flight:r.flight})));
}
const first=buildLong(extensions(goodNovel),40,'three-12-to-10');
await simulate(first);
const next=buildLong(extensions(first.filter(successful)),28,'three-12-to-10');
await simulate(next);
console.log(JSON.stringify({extended:first.length+next.length,passed:[...first,...next].filter(successful).length}));

const proposals11=[];
for(const row of novel.passingOpenings.filter(x=>body(x.parent,'source').model==='11')){
    const parent=row.parent;
    const middle=gravityThreeLayerMiddleExtensions({state:parent,midCount:0},area);
    for(const state of [parent,...middle.filter(m=>['2','3','4','7','10','11'].includes(body(m.state,last(m.state).id).model)).map(m=>m.state)]){
        for(const speed of [.55,.85,1.3]){
            for(const drop of naturalDropActions(state,area,{entrySpeedMps:speed})){
                const item={...drop,shape:row.shape};
                proposals11.push(item);
                proposals11.push(...groundSuccessors(drop.state,area).slice(0,2).map(s=>({...item,state:s})));
            }
        }
    }
}
const pilot=buildLong(proposals11,64,'three-11-to-4');
await simulate(pilot);
const follow=buildLong(extensions(pilot.filter(successful)),20,'three-11-to-4');
await simulate(follow);
console.log(JSON.stringify({new11:pilot.length+follow.length,passed:[...pilot,...follow].filter(successful).length}));
writeFileSync(resolve(out,'full-evidence.json'),JSON.stringify({revision,samples:all})+'\n');

const grouped=new Map();
const tally={};
for(const row of all){
    const counts=tally[row.family]??={simulated:0,pass:0,fail:0,censored:0};
    counts.simulated++;counts.pass+=Number(successful(row));counts.fail+=Number(row.observation.status==='failure');
    counts.censored+=Number(row.observation.status==='censored');
    if(row.observation.status==='censored')continue;
    const isShort=row.plan.entities.length<=3;
    const state=isShort?{...row.plan,inventory:row.inventory}:stateFrom(row);
    const group=stable([row.family,row.inventory,state.visits.slice(0,-1),
        state.entities.filter(e=>e.id!==state.visits.at(-1).id)]);
    if(!grouped.has(group))grouped.set(group,[]);
    const reached=Number(successful(row));
    const through=Number(row.observation.sourceExit_s!==null&&row.observation.witness.length===row.plan.visits.length-2);
    assert(!reached||through);
    grouped.get(group).push({state,kind:row.family,
        label:{layout:row.layout,reached,through,time:row.observation.time_s,blocks:row.plan.entities.length}});
}
const graphs=[];
for(const members of grouped.values()){
    for(const {graph,indices} of groupGravityCandidates(members,{version:MULTIDROP_VERSION})){
        const row=members[indices[0]];
        graphs.push({kind:row.kind,graph,labels:indices.map(i=>members[i].label)});
    }
}
assert(graphs.length>0);
const labels=graphs.flatMap(g=>g.labels);
assert.equal(new Set(labels.map(l=>l.layout)).size,labels.length);
assert(labels.every(l=>!existing.has(l.layout)));
const addition=graphs.map(g=>JSON.stringify(g)).join('\n')+'\n';
split.train+=addition;
for(const [k,text] of Object.entries(split))writeFileSync(resolve(out,k+'.jsonl'),text);
writeFileSync(resolve(out,'added.jsonl'),addition);
const byLength=Object.fromEntries([...new Set(labels.map(l=>l.blocks))].sort((a,b)=>a-b).map(n=>{
    const a=labels.filter(l=>l.blocks===n);
    return [n,{labels:a.length,pass:a.filter(l=>l.reached).length}];
}));
const stats={revision,before:summary.trainAfter,added:labels.length,passingAdded:labels.filter(l=>l.reached).length,
    after:summary.trainAfter+labels.length,tally,byLength,files:Object.fromEntries(Object.entries(split).map(([k,v])=>[k,sha(v)]))};
writeFileSync(resolve(out,'dataset-summary.json'),JSON.stringify(stats,null,2)+'\n');
console.log(JSON.stringify(stats));

