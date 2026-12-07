import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {I,applyR,cubeRotations,planScheme,quaternion,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {bearing} from './lib/rendered-reverse-descent-v3.mjs';
import {geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {gravityThreeLayerOpenings} from './lib/gravity-three-layer-search-v1.mjs';
import {topGrooveModes,fitsStock} from './lib/two-layer-natural-drop.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha} from './lib/platform-simulation.mjs';

const out=resolve(PROJECT_ROOT,'../../output/gravity-start-coverage-supplement-v1');
mkdirSync(out,{recursive:true});
const {WTrack,modelMap,proof}=renderedCatalog();
const close=(a,b)=>a.every((v,i)=>Math.abs(v-b[i])<.02);
const part=(id,model,center_mm,r=I)=>({id,model,center_mm,r,quaternion_xyzw:quaternion(r)});
const stock=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
for(const m of [2,3,11])stock[m]++;
const kit=searchKit(stock),ball={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
const candidates=new Map(),x=168,y=-264;
function queue(entities,visits,family){
    if(!fitsStock(entities,stock))return;
    const zmap=new Map(entities.map(e=>[e.center_mm.join(','),e]));
    for(const upper of entities.filter(e=>e.center_mm[2]>24)){
        const below=zmap.get([upper.center_mm[0],upper.center_mm[1],upper.center_mm[2]-48].join(','));
        if(!below||!bearing(upper,'bottom').passed||!bearing(below,'top').passed)return;
    }
    const plan={entities,visits},layout=geometryKey(plan);
    if(candidates.has(layout))return;
    const base=planScheme({...plan,id:'gravity-short-'+layout.slice(0,20),title:'零初速短轨道 · '+entities.length+'块'});
    const scheme=WTrack.validate({...base,kit,ball,description:'以 Bullet 验证零初速短轨道的出球和 MK 捕获。'});
    if(WTrack.structuralIssues(scheme).length)return;
    candidates.set(layout,{plan,scheme,layout,family,inventory:stock});
}
const rotations=cubeRotations();
for(const model of ['2','3','11','12']){
    const info=proof.models.find(m=>m.modelId==='rendered/'+model);
    const ports=modelMap.get('rendered/'+model).ports;
    for(const r of rotations.filter(r=>r[2][2]===0)){
        const source=part('source',model,[x,y,72],r),mk=part('finish','MK',[x,y,24]);
        for(const ch of info.channels.filter(c=>!c.terminal)){
            for(const [input,output] of [[ch.inputPortId,ch.outputPortId],[ch.outputPortId,ch.inputPortId]]){
                const entry=worldPort(source,input),exit=worldPort(source,output);
                if(!close(entry.normal,[0,0,1])||!close(exit.normal,[0,0,-1]))continue;
                if(Math.hypot(exit.position_mm[0]-x,exit.position_mm[1]-y)>25)continue;
                queue([source,mk],[{id:source.id,input,output},{id:mk.id,input:'z+:1'}],'stacked-release');
                const topGrooves=topGrooveModes().filter(m=>['2','3','4','5','8','10','11'].includes(m.model));
                for(const mode of topGrooves){
                    const catcher=part('catcher',mode.model,[x,y,24],mode.r);
                    const inlet=worldPort(catcher,mode.input),outlet=worldPort(catcher,mode.output);
                    if(Math.hypot(inlet.position_mm[0]-exit.position_mm[0],inlet.position_mm[1]-exit.position_mm[1])>25)continue;
                    const finish=part('finish','MK',[x+48*outlet.normal[0],y+48*outlet.normal[1],24]);
                    const end=modelMap.get('rendered/MK').ports.find(p=>close(p.normal,outlet.normal.map(a=>-a)));
                    queue([source,catcher,finish],[{id:source.id,input,output},
                        {id:catcher.id,input:mode.input,output:mode.output},{id:finish.id,input:end.id}],'stacked-then-groove');
                }
            }
        }
    }
}
const seen=new Set();
for(const state of gravityThreeLayerOpenings(stock,{cols:12,rows:12})){
    const v=state.visits[0],body=state.entities.find(e=>e.id===v.id);
    if(seen.has(state.opening))continue;seen.add(state.opening);
    for(const model of ['11','12']){
        const src=part('source',model,[x,y,72],body.r),exit=worldPort(src,v.output);
        const prop=part('support','1',[x,y,24]);
        for(const distance of [1,2,3]){
            const finish=part('finish','MK',[x+48*distance*exit.normal[0],y+48*distance*exit.normal[1],24]);
            const p=modelMap.get('rendered/MK').ports.find(p=>close(p.normal,exit.normal.map(n=>-n)));
            if(p)queue([src,prop,finish],[v,{id:finish.id,input:p.id}],'supported-side-drop');
        }
    }
}
const rows=[...candidates.values()];
const simple=rows.filter(x=>x.family!=='stacked-then-groove');
const variants=rows.filter(x=>x.family==='stacked-then-groove').sort((a,b)=>sha(a.layout).localeCompare(sha(b.layout)));
const buckets=new Map();
for(const row of variants){
    const key=row.plan.entities.slice(0,2).map(e=>e.model).join(':');
    if(!buckets.has(key))buckets.set(key,[]);
    buckets.get(key).push(row);
}
const picked=[...simple];
for(let i=0;picked.length<150;i++){
    const next=[...buckets.values()].map(rows=>rows[i]).filter(Boolean);
    if(!next.length)break;
    picked.push(...next.slice(0,150-picked.length));
}
console.log(JSON.stringify({generated:rows.length,picked:picked.length,two:picked.filter(x=>x.plan.entities.length===2).length}));
for(let i=0;i<picked.length;i+=8)
    await Promise.all(picked.slice(i,i+8).map(async row=>{row.observation=await measureGravity(row);}));
assert(picked.some(row=>row.plan.entities.length===2)&&picked.some(row=>row.plan.entities.length===3));
const count={};
for(const r of picked){
    const n=r.plan.entities.length;
    const x=count[n]??={total:0,passed:0,families:{}};
    x.total++;x.passed+=Number(r.observation.status==='success');
    const family=x.families[r.family]??=[0,0];family[0]++;family[1]+=Number(r.observation.status==='success');
}
writeFileSync(resolve(out,'short-evidence.json'),JSON.stringify({revision,generated:rows.length,count,samples:picked})+'\n');
console.log(JSON.stringify(count));

