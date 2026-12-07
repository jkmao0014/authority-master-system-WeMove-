import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {closeGravityState,gravityModel,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {fitsStock,groundSuccessors,topGrooveModes} from './lib/two-layer-natural-drop.mjs';

const root=resolve(PROJECT_ROOT,'../../output');
const output=resolve(root,'gravity-start-small-exhaustive-v1');
const evidencePath=resolve(PROJECT_ROOT,'output/platform-web/gravity');
const reference=JSON.parse(readFileSync(resolve(root,'gravity-start-gcn-4714-v1/search-comparison.json'),'utf8'));
assert.equal(reference.experiment.physicsRevision,revision);
const rootEvidence=JSON.parse(readFileSync(resolve(evidencePath,reference.rows[0].old.layers[2].searchId,'search-evidence.json'),'utf8'));
const platformRoots=rootEvidence.candidates.slice(0,3);
assert.deepEqual(platformRoots.map(r=>r.opening).sort(),[0,1,2]);
assert(platformRoots.every(row=>row.plan.visits.length===3&&row.plan.visits.at(-1).id==='finish'));
const {WTrack,modelMap}=renderedCatalog();
const checkpoint=resolve(PROJECT_ROOT,'ml/models/gravity-gcn-full-4580.pt');
const checkpointSha256=sha(readFileSync(checkpoint));
assert.equal(checkpointSha256,reference.experiment.checkpoints.old);
const {profile:{ball}}=gravityModel();
const settings={revision,checkpointSha256,gravity_mps2:9.81,ball,area:{cols:12,rows:12},beamWidth:6,
    bulletBudget:72,seeds:[27,28,29],baseStock:['1','4','12','MK'],
    extras:[[],['2'],['5'],['2','5'],['3','8'],['8','10']],
    scope:'two layers, the platform’s three 12-to-4 starts, approved horizontal ground channels, fixed support and upright MK, no reuse, unused pieces allowed'};
const signature=sha(stable(settings));
const models=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const near=(a,b)=>Math.hypot(...a.map((n,i)=>n-b[i]))<.02;
const body=(plan,id)=>plan.entities.find(part=>part.id===id);
const tail=plan=>plan.visits.at(-1);
const pose=part=>[part.model,part.center_mm.map(n=>Math.round(n*1e5)/1e5),part.r];
function layoutKey(plan){
    // Keep absolute orientations and positions distinct so each listed placement is measured.
    return sha(stable([plan.entities.map(pose).map(stable).sort(),
        plan.visits.map(v=>[pose(body(plan,v.id)),v.input,v.output??null])]));
}
const isSuccess=row=>row.observation.status==='success';
const orderedSuccess=(a,b)=>b.observation.time_s-a.observation.time_s||a.layout.localeCompare(b.layout);
const area=settings.area;
mkdirSync(output,{recursive:true});
function save(file,value){
    const path=resolve(output,file);
    writeFileSync(path+'.tmp',JSON.stringify(value,null,2)+'\n');
    renameSync(path+'.tmp',path);
}
function kitOf(inventory){
    const items=Object.entries(inventory).filter(([,quantity])=>quantity>0).map(([model,quantity])=>{
        const id='rendered/'+model;
        return {name:model,quantity,definition:{kind:'catalog',model_id:id,model_sha256:modelMap.get(id).sha256}};
    });
    return WTrack.freezeKit({id:'small-'+sha(stable(inventory)).slice(0,20),name:'小库存穷举对照',version:1,status:'active',
        data:{schema_version:'block-kit@1',capacity:items.reduce((sum,row)=>sum+row.quantity,0),
            description:'固定两层开局，只允许在底层延长。',items}});
}
function roots(inventory){
    return platformRoots.map(row=>({opening:row.opening,inventory,
        entities:row.plan.entities.filter(e=>e.id!=='finish'),visits:row.plan.visits.slice(0,-1)}));
}
function enumerateNext(state){
    const last=tail(state),out=worldPort(body(state,last.id),last.output);
    const result=new Map();
    for(const mode of topGrooveModes()){
        const used=state.entities.filter(part=>part.model===mode.model).length;
        if(used>=state.inventory[mode.model])continue;
        if(!near(mode.inormal,out.normal.map(n=>-n)))continue;
        const raw=out.position_mm.map((v,i)=>v-mode.ip[i]);
        const center_mm=raw.map(v=>24+48*Math.round((v-24)/48));
        const [x,y,z]=center_mm;
        if(!near(center_mm,raw)||z!==24||x<24||x>area.cols*48-24||y> -24||y<24-area.rows*48)continue;
        if(state.entities.some(part=>near(part.center_mm,center_mm)))continue;
        const part={model:mode.model,center_mm,r:mode.r,quaternion_xyzw:mode.quaternion_xyzw};
        const entity={...part,id:'small-'+sha(stable(part)).slice(0,18)};
        const visit={id:entity.id,input:mode.input,output:mode.output,kind:mode.kind,witness:mode.localPoints};
        const child={...state,entities:[...state.entities,entity],visits:[...state.visits,visit]};
        result.set(layoutKey(child),child);
    }
    return result;
}
function exhaust(inventory,kit){
    const traversed=new Set(),finished=new Map();
    function visit(state){
        const key=layoutKey(state);
        if(traversed.has(key))return;
        traversed.add(key);
        const closed=closeGravityState(state,area,kit,key);
        if(closed){
            const {scheme,plan}=closed.geometry,layout=layoutKey(plan);
            const enter=plan.visits.at(-1),previous=plan.visits.at(-2);
            const inlet=worldPort(body(plan,enter.id),enter.input),outlet=worldPort(body(plan,previous.id),previous.output);
            assert(near(inlet.position_mm,outlet.position_mm)&&near(inlet.normal,outlet.normal.map(n=>-n)));
            assert(fitsStock(plan.entities,inventory));
            assert.equal(WTrack.structuralIssues(scheme).length,0);
            finished.set(layout,{layout,opening:state.opening,plan,scheme});
        }
        // Cross-check each unpruned successor set against the production geometry generator.
        const independent=enumerateNext(state);
        const other=new Set(groundSuccessors(state,area).map(layoutKey));
        assert.deepEqual(new Set(independent.keys()),other,'incomplete successor enumeration');
        for(const child of independent.values())visit(child);
    }
    roots(inventory).forEach(visit);
    return {prefixes:traversed.size,schemes:[...finished.values()].sort((a,b)=>a.layout.localeCompare(b.layout))};
}
async function measureAll(schemes){
    let index=0;
    await Promise.all(Array.from({length:Math.min(10,schemes.length)},async()=>{
        while(index<schemes.length){
            const row=schemes[index++];
            row.observation=await measureGravity(row);
            if(isSuccess(row))assert(row.observation.time_s>0&&row.observation.witness.length===row.plan.visits.length-2);
        }
    }));
}
function portfolio(candidates,limit,compare){
    const groups=new Map();
    for(const row of [...candidates].sort(compare)){
        const last=tail(row.state),part=body(row.state,last.id);
        const key=stable([row.state.opening,part.model,worldPort(part,last.output).normal]);
        if(!groups.has(key))groups.set(key,[]);
        groups.get(key).push(row);
    }
    const bins=[...groups.values()],selected=[];
    for(let i=0;selected.length<limit&&bins.some(bin=>bin[i]);i++)
        for(const bin of bins)if(bin[i]&&selected.length<limit)selected.push(bin[i]);
    return selected;
}
async function gcnSearch(inventory,kit,seed,ranker,truth){
    const seen=new Set(),evaluated=[];
    let frontier=roots(inventory),depth=0;
    const tie=(a,b)=>a.tie.localeCompare(b.tie);
    while(frontier.length&&evaluated.length<settings.bulletBudget){
        const candidates=[];
        for(const state of frontier){
            const key=layoutKey(state);
            if(seen.has(key))continue;
            seen.add(key);
            const closed=closeGravityState(state,area,kit,key);
            if(closed)candidates.push({state,layout:layoutKey(closed.geometry.plan),tie:sha(seed+':'+key)});
        }
        let order=tie;
        if(depth>0&&candidates.length){
            const scores=await ranker.score(candidates);
            assert.equal(scores.length,candidates.length);
            candidates.forEach((row,i)=>{row.score=scores[i];});
            order=(a,b)=>b.score-a.score||tie(a,b);
        }
        const selected=portfolio(candidates,Math.min(settings.bulletBudget-evaluated.length,depth===0?3:18),order);
        if(!selected.length)break;
        for(const row of selected){
            // Reuse the Bullet measurement only after the search elects to simulate this layout.
            const match=truth.get(row.layout);
            assert(match,'GCN candidate not found in exhaustive list');
            row.observation=match.observation;
            evaluated.push({layout:row.layout,score:row.score??null,depth,blocks:match.plan.entities.length,observation:row.observation});
        }
        const viability=(a,b)=>Number(isSuccess(b))-Number(isSuccess(a))||
            b.observation.witness.length-a.observation.witness.length||
            (b.observation.time_s??0)-(a.observation.time_s??0)||tie(a,b);
        const viable=selected.filter(row=>row.observation.witness.length===row.state.visits.length-1);
        frontier=portfolio(viable,settings.beamWidth,viability).flatMap(row=>groundSuccessors(row.state,area));
        depth++;
    }
    return {seed,evaluated,successful:evaluated.filter(isSuccess).length,best:evaluated.filter(isSuccess).sort(orderedSuccess)[0]??null};
}
const summary=[];
const ranker=await startGravityRanker(checkpoint);
try{
    for(const extra of settings.extras){
        const inventory=Object.fromEntries(models.map(m=>[m,[...settings.baseStock,...extra].filter(x=>m===x).length]));
        const kit=kitOf(inventory),id=extra.length?'extra-'+extra.join('-'):'base-4';
        const archive=resolve(output,id+'-all-schemes.json');
        let oracle;
        if(existsSync(archive)){
            oracle=JSON.parse(readFileSync(archive,'utf8'));
            assert.equal(oracle.signature,signature);
        }else{
            const result=exhaust(inventory,kit);
            await measureAll(result.schemes);
            oracle={signature,inventory,...result};
            save(id+'-all-schemes.json',oracle);
        }
        const truth=new Map(oracle.schemes.map(row=>[row.layout,row]));
        const passing=oracle.schemes.filter(isSuccess).sort(orderedSuccess);
        assert(passing.length>0);
        const best=passing[0],ties=passing.filter(row=>row.observation.time_s===best.observation.time_s);
        const runs=[];
        for(const seed of settings.seeds){
            const result=await gcnSearch(inventory,kit,seed,ranker,truth);
            const seconds=result.best?.observation.time_s??null;
            runs.push({...result,seconds,gap_s:seconds===null?null:best.observation.time_s-seconds,
                foundOptimum:seconds===best.observation.time_s});
        }
        const replay=await measureGravity({plan:best.plan,scheme:best.scheme});
        assert.equal(replay.status,'success');
        assert.equal(replay.time_s,best.observation.time_s);
        save(id+'-gcn-candidates.json',{signature,inventory,oracle:{seconds:best.observation.time_s,
            winners:ties.map(row=>row.layout)},runs});
        const counts={id,extra,pieces:kit.data.capacity,enumerated:truth.size,passed:passing.length,
            prefixes:oracle.prefixes,best_s:best.observation.time_s,bestBlocks:best.plan.entities.length,tiedBest:ties.length,
            oracleFile:id+'-all-schemes.json',searchFile:id+'-gcn-candidates.json',
            tests:runs.map(({seed,evaluated,successful,seconds,gap_s,foundOptimum})=>
                ({seed,tested:evaluated.length,successful,seconds,gap_s,foundOptimum}))};
        summary.push(counts);
        console.log(JSON.stringify(counts));
    }
}finally{ranker.close();}
save('summary.json',{signature,settings,oracleSimulations:summary.reduce((sum,x)=>sum+x.enumerated,0),
    gcnTrials:summary.flatMap(x=>x.tests).length,foundOptimum:summary.flatMap(x=>x.tests).filter(x=>x.foundOptimum).length,cases:summary});
