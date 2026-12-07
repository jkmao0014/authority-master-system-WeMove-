import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {groundSuccessors,topGrooveModes,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {closeGravityState,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {planScheme,quaternion,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {bearing} from './lib/rendered-reverse-descent-v3.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'), output=resolve(root,'output/gravity-start-coverage-supplement-v1');
const data=p=>JSON.parse(readFileSync(resolve(root,'output',p),'utf8'));
const read=p=>JSON.parse(readFileSync(p,'utf8'));
mkdirSync(output,{recursive:true});
const branch=data('gravity-start-branch-supplement-v1/dataset-summary.json');
const known=[...branch.protocol.extras.flatMap(stock=>
    data('gravity-start-branch-supplement-v1/evidence/'+stock.join('-')+'.json').groups)];
assert.equal(branch.protocol.revision,revision);
const open=data('gravity-start-opening-supplement-v1/dataset-summary.json');
const testA=data('gravity-start-three-layer-beam-ablation/protocol.json');
const testB=data('gravity-start-gcn-opening-v1/protocol.json');
const oldTwo=data('gravity-start-dataset-v3/dataset-summary.json');
const oldThree=data('gravity-start-three-layer-gnn-v2/dataset-summary.json');
const key=x=>x.map(Number).sort((a,b)=>a-b).join(',');
const reserved=new Set([...branch.protocol.extras,...open.settings.extras,...testA.stocks,...testB.stocks].map(key));
for(const s of Object.values(oldTwo.inventories))reserved.add(key(Object.entries(s.inventory)
    .flatMap(([m,n])=>Array(n-1).fill(m.replace('.glb','')))));
for(const path of ['gravity-start-dataset-v3/bullet-samples.json','gravity-start-dataset-v3/three-layer-pilot.json','gravity-start-three-layer-v2/bullet-samples.json']){
    for(const row of data(path).samples)reserved.add(key(row.extra));
}
const held=new Set([oldTwo.split,oldThree.splits].flatMap(s=>['validation','test'].flatMap(k=>s[k].layouts)));
const heldFamilies=new Set(['validation','test'].flatMap(s=>oldThree.splits[s].families));
const branchLayouts=new Set(known.flatMap(g=>g.actions.flatMap(a=>a.followup.evidence.map(r=>r.layout))));
const stocks=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];if(reserved.has(key(extra)))continue;
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const m of extra)inventory[m]++;
    stocks.push({extra,inventory});
}
const seed='coverage-20261204';
stocks.sort((a,b)=>sha(seed+key(a.extra)).localeCompare(sha(seed+key(b.extra))));
const area={cols:12,rows:12},budget=12;
const {WTrack}=renderedCatalog();
const ball={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
const body=(s,id)=>s.entities.find(e=>e.id===id);
const last=s=>s.visits.at(-1);
const same=(a,b)=>a.every((n,i)=>Math.abs(n-b[i])<.02);
const signature=s=>geometryKey(s);
function family(s,flight){
    const i=s.visits.findIndex(v=>v.id===flight.to);
    assert(i>=2);
    return s.visits.slice(0,i).map(v=>body(s,v.id).model).join('→');
}
const fits=(s,stock)=>fitsStock([...s.entities,{model:'MK'}],stock.inventory);
const memo=new Map();
let calls=0;
function measure(row,options){
    const {scheme,plan}=row;
    const hash=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,
        options??{},plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(hash)){
        calls++;
        memo.set(hash,measureGravity(row,options).catch(err=>{memo.delete(hash);throw err;}));
    }
    return memo.get(hash);
}
const templates=[];
for(const group of known){
    for(const action of group.actions.filter(a=>a.followup.best)){
        const best=action.followup.best,catchIdx=best.plan.visits.findIndex(v=>v.id===best.flight.to);
        const visits=best.plan.visits.slice(0,catchIdx+1),routeIds=new Set(best.plan.visits.map(v=>v.id));
        const ids=new Set(visits.map(v=>v.id));
        const entities=best.plan.entities.filter(e=>!routeIds.has(e.id)||ids.has(e.id));
        const catchState={...action.state,entities,visits};
        templates.push({parent:group.state,parentKey:group.key,action:action.state,kind:action.kind,
            state:catchState,flight:best.flight,referenceTime_s:best.observation.time_s});
    }
}
const unique=new Map(templates.map(t=>[signature(t.state),t]));
const values=[...unique.values()];
console.log(JSON.stringify({prefixTemplates:values.length}));
const byParent=new Map();
for(const t of values){
    if(!byParent.has(t.parentKey))byParent.set(t.parentKey,[]);
    byParent.get(t.parentKey).push(t);
}

function rankStates(rows){
    const ordered=[...new Map(rows.map(s=>[signature(s),s])).entries()]
        .map(([key,state])=>({state,key,tie:sha(seed+key)})).sort((a,b)=>a.tie.localeCompare(b.tie));
    const buckets=new Map();
    for(const row of ordered){
        const v=last(row.state),p=body(row.state,v.id);
        const k=stable([p.model,worldPort(p,v.output).normal]);
        if(!buckets.has(k))buckets.set(k,[]);
        buckets.get(k).push(row);
    }
    return Array.from({length:Math.max(0,...[...buckets.values()].map(x=>x.length))},(_,i)=>
        [...buckets.values()].map(x=>x[i]).filter(Boolean)).flat();
}
async function rollout(template,stock){
    const {inventory}=stock,initial={...template.state,inventory};
    const kit=searchKit(inventory),out=[],seen=new Set();
    function assemble(groups,n){
        const rows=[];
        for(const row of groups){
            if(rows.length===n)break;
            const closed=closeGravityState(row.state,area,kit,row.key);
            if(!closed)continue;
            const {plan,scheme}=closed.geometry,layout=signature(plan);
            if(seen.has(layout)||held.has(layout))continue;
            seen.add(layout);
            rows.push({...row,plan,layout,flight:template.flight,scheme:{...scheme,name:'三层零初速 · '+plan.entities.length+'块',
                description:'按指定开局与跨层通道验证，到达 MK 由 Bullet 捕获事件确认。'}});
        }
        return rows;
    }
    async function run(rows){
        for(let i=0;i<rows.length;i+=4)
            await Promise.all(rows.slice(i,i+4).map(async row=>{
                row.observation=await measure(row,{additionalLandingIds:[row.flight.to]});
            }));
        out.push(...rows);
        return rows;
    }
    const initialChildren=groundSuccessors(initial,area);
    const head=assemble(rankStates([initial]),1);
    head.push(...assemble(rankStates(initialChildren),5-head.length));
    const first=await run(head);
    const order=(a,b)=>Number(b.observation.status==='success')-Number(a.observation.status==='success')
        ||b.observation.witness.length-a.observation.witness.length||(b.observation.time_s??0)-(a.observation.time_s??0);
    const extension=[...first].sort(order).slice(0,3).flatMap(r=>groundSuccessors(r.state,area));
    await run(assemble(rankStates(extension),budget-out.length));
    if(out.length<budget)await run(assemble(rankStates(initialChildren),budget-out.length));
    assert(out.length<=budget);
    const pass=out.filter(r=>r.observation.status==='success').sort((a,b)=>b.observation.time_s-a.observation.time_s);
    return {count:out.length,censored:out.filter(r=>r.observation.status==='censored').length,
        confirmedCatch:out.filter(r=>r.observation.witness.some(v=>v.id===r.flight.to)).length,
        best:pass[0]?pass[0].layout:null,novelSuccesses:pass.filter(r=>!branchLayouts.has(r.layout)).length,
        rows:out.map(({plan,scheme,layout,flight,observation})=>({plan,scheme,layout,flight,observation}))};
}
function withStock(template,stock,measurement){
    return {kind:template.kind,state:{...template.action,inventory:stock.inventory},...measurement};
}
const pairedFile=resolve(output,'paired-evidence.json');
let matched=existsSync(pairedFile)?read(pairedFile).matched:[];
if(!matched.length){
    for(const templates of byParent.values()){
        const direct=templates.filter(t=>t.kind==='drop-now'),mid=templates.filter(t=>t.kind==='extend-middle');
        for(const d of direct){
            for(const m of mid){
                const choices=stocks.filter(stock=>fits(d.state,stock)&&fits(m.state,stock)).slice(0,4);
                for(const stock of choices){
                    const runs=await Promise.all([rollout(d,stock),rollout(m,stock)]);
                    const group={parent:{...d.parent,inventory:stock.inventory},extra:stock.extra,actions:[
                        withStock(d,stock,runs[0]),withStock(m,stock,runs[1])]};
                    matched.push(group);
                    console.log(JSON.stringify({paired:matched.length,stock:stock.extra,scope:group.actions.map(a=>[a.count,Boolean(a.best),a.novelSuccesses])}));
                }
                if(matched.length>=16)break;
            }
            if(matched.length>=16)break;
        }
        if(matched.length>=16)break;
    }
    writeFileSync(pairedFile,JSON.stringify({revision,matched})+'\n');
}

function openStateSubstitutions(parent,inventory){
    const src=body(parent,'source'),rec=body(parent,'receiver'),oldVisit=parent.visits[1];
    const aimIn=worldPort(rec,oldVisit.input).normal,aimOut=worldPort(rec,oldVisit.output).normal;
    const result=[];
    for(const sourceModel of ['11','12']){
        for(const mode of topGrooveModes().filter(m=>['2','3','4','8','9','10','11'].includes(m.model)
            &&same(m.inormal,aimIn)&&same(m.onormal,aimOut))){
            if(sourceModel===src.model&&mode.model===rec.model)continue;
            const a={...src,model:sourceModel},b={...rec,model:mode.model,r:mode.r,quaternion_xyzw:quaternion(mode.r)};
            if(!bearing(a,'bottom').passed||!bearing(b,'bottom').passed)continue;
            const entities=parent.entities.map(e=>e.id===src.id?a:e.id===rec.id?b:e);
            const visits=[parent.visits[0],{...oldVisit,input:mode.input,output:mode.output}];
            const sub={...parent,entities,visits,inventory};
            if(!fits(sub,{inventory}))continue;
            const existing=worldPort(rec,oldVisit.output),replacement=worldPort(b,mode.output);
            if(!same(existing.position_mm,replacement.position_mm))continue;
            result.push(sub);
        }
    }
    return result;
}
function replaceOpening(template,sub,stock){
    const changed=new Map(sub.entities.map(x=>[x.id,x]));
    const inject=s=>({...s,inventory:stock.inventory,entities:s.entities.map(e=>changed.get(e.id)??e),
        visits:[...sub.visits,...s.visits.slice(2)]});
    return {...template,parent:sub,action:inject(template.action),state:inject(template.state)};
}
async function localProbe(state){
    const label=signature(state);
    const s=planScheme({...state,id:'coverage-opening-'+label.slice(0,20),title:'新开局接球检验'});
    const scheme=WTrack.validate({...s,kit:searchKit(state.inventory),finish:null,connections:[],ball});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    const obs=await measure({plan:state,scheme});
    return obs.witness.some(w=>w.id===state.visits[1].id)?obs:null;
}
const novelFile=resolve(output,'novel-evidence.json'),novel=[];
const seen=new Set();
const probes=[];
for(const templateList of byParent.values()){
    const parent=templateList[0].parent;
    const gross=Object.fromEntries(Object.keys(parent.inventory).map(m=>[m,['1','MK'].includes(m)?1:4]));
    for(const sub of openStateSubstitutions(parent,gross)){
        const preferred=stocks.map(stock=>{
            const variants=templateList.map(t=>replaceOpening(t,{...sub,inventory:stock.inventory},stock))
                .filter(t=>fits(t.state,stock)&&!heldFamilies.has(family(t.state,t.flight)));
            return {stock,variants};
        }).sort((a,b)=>new Set(b.variants.map(t=>t.kind)).size-new Set(a.variants.map(t=>t.kind)).size
            ||b.variants.length-a.variants.length).find(x=>x.variants.length);
        if(!preferred)continue;
        const shape=signature(sub);
        if(seen.has(shape))continue;
        seen.add(shape);
        probes.push({shape,parent:{...sub,inventory:preferred.stock.inventory},...preferred});
    }
}
console.log(JSON.stringify({eligibleNovelOpenings:probes.length}));
const selectedNovel=[];
const probeBuckets=new Map();
for(const row of probes.sort((a,b)=>sha(seed+a.shape).localeCompare(sha(seed+b.shape)))){
    const k=stable([row.parent.opening,body(row.parent,'source').model,body(row.parent,'receiver').model]);
    if(!probeBuckets.has(k))probeBuckets.set(k,[]);
    probeBuckets.get(k).push(row);
}
for(let i=0;selectedNovel.length<128;i++){
    const rows=[...probeBuckets.values()].map(v=>v[i]).filter(Boolean);
    if(!rows.length)break;
    selectedNovel.push(...rows.slice(0,128-selectedNovel.length));
}
for(let i=0;i<selectedNovel.length;i+=8){
    const measured=await Promise.all(selectedNovel.slice(i,i+8).map(async row=>({...row,opening:await localProbe(row.parent)})));
    novel.push(...measured.filter(r=>r.opening));
}
console.log(JSON.stringify({novelOpeningTrials:selectedNovel.length,novelPassed:novel.length}));
const expanded=[];
for(const item of novel.slice(0,12)){
    const choice=[];
    for(const name of ['drop-now','extend-middle']){
        choice.push(...item.variants.filter(x=>x.kind===name).slice(0,2));
    }
    for(let i=0;i<choice.length;i+=2){
        const next=await Promise.all(choice.slice(i,i+2).map(async t=>withStock(t,item.stock,await rollout(t,item.stock))));
        expanded.push(...next.map(a=>({shape:item.shape,extra:item.stock.extra,parent:item.parent,opening:item.opening,action:a})));
    }
    console.log(JSON.stringify({novel:item.shape.slice(0,8),models:item.parent.entities.filter(e=>['source','receiver'].includes(e.id)).map(e=>e.model),
        measured:choice.length,passes:expanded.filter(x=>x.shape===item.shape&&x.action.best).length}));
}
writeFileSync(novelFile,JSON.stringify({revision,counts:{tried:selectedNovel.length,passed:novel.length},passingOpenings:novel.map(({variants,...r})=>r),expanded})+'\n');
console.log(JSON.stringify({paired:matched.length,novel:novel.length,expanded:expanded.length,actualCalls:calls}));

