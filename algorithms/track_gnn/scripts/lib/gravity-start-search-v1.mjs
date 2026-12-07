import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {runBullet,revision as physicsRevision} from '../../../../packages/marble-physics/bullet.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {I,channelPath,quaternion,worldPort} from './rendered-two-layer-plans-v1.mjs';
import {gate} from './rendered-multilayer-batch-physics-v1.mjs';
import {closeRoute,fitsStock,groundSuccessors} from './two-layer-natural-drop.mjs';
import {searchKit} from './platform-two-layer-v2.mjs';
import {RECEIVER_COVERAGE_VERSION,verifiedReceiverModes,firstReceiverModels} from './verified-gravity-receivers-v1.mjs';
import {PROJECT_ROOT as root,sha,stable} from './platform-simulation.mjs';

export const ARM='stepwise-gravity-start';
export const MODEL_ID='rendered-kit16-gravity-search-v1';
export const VERSION='zero-release-ordered-handoff-v1';
const BALL={radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05};
const HORIZON_S=8;
const LIMIT=12;
const prepare=createRequire(import.meta.url)('../../../../services/geometry-worker/prepare-simulation.cjs');

export const gravityModel=()=>({online:true,modelId:MODEL_ID,modelDisplayName:'零初速 · 重力起点搜索',
    startModels:['12.glb'],defaultStartModel:'12.glb',defaultMaxLayers:2,defaultBudget:72,defaultSeed:20261127,
    fullPose3d:true,profile:{ball:BALL},
    note:'12号从静止出球，4号接球后继续沿整格轨道搜索。支撑计入库存。采用规则搜索和 Bullet 计时。'});

export function gravityInput(input) {
    assert(input.geometryFamily==='rendered','重力起点需要渲染版套装');
    assert(input.maxLayers===2 && input.minimumLayers===2,'重力起点当前需要两层');
    assert(input.lengthMode==='auto','请选择自动块数');
    assert(['auto','12.glb'].includes(input.startModel),'当前重力搜索起点为12号');
    assert(Number.isInteger(input.budget)&&input.budget>=12&&input.budget<=256,'仿真预算最少12，最多256');
    assert(Number.isInteger(input.beamWidth)&&input.beamWidth>=1&&input.beamWidth<=8,'束宽最少1，最多8');
    assert(Number.isSafeInteger(input.seed),'种子必须为整数');
    const stock=input.inventory??{};
    const names=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
    assert.deepEqual(Object.keys(stock).sort(),names.map(x=>x+'.glb').sort(),'套装型号不完整');
    const inventory=Object.fromEntries(names.map(x=>[x,stock[x+'.glb']]));
    assert(Object.values(inventory).every(n=>Number.isInteger(n)&&n>=1)
        && Object.values(inventory).reduce((a,b)=>a+b,0)===16&&inventory['1']===1&&inventory.MK===1,
        '需要1–12号和MK各至少一块的16块套装');
    const area={cols:input.cols,rows:input.rows};
    assert(Object.values(area).every(n=>Number.isInteger(n)&&n>=5&&n<=32),'网格每边允许5–32格');
    return {inventory,area,budget:input.budget,beamWidth:input.beamWidth,seed:input.seed};
}

const entity=(id,model,center_mm,r=I)=>({id,model,center_mm,r,quaternion_xyzw:quaternion(r)});

function openings(inventory,area,expandReceivers=false,uprightSourceOnly=false){
    const col=Math.floor((area.cols-1)/2),row=Math.floor((area.rows-1)/2);
    const x=48*col+24,y=-48*row-24;
    const support=entity('support','1',[x,y,24]);
    const vertical=[[0,1,0],[0,0,1],[1,0,0]];
    // All three source/receiver pairs were observed on the 48 mm lattice in the short-track audit.
    const settings=[
        {sourcePose:I,sourceIn:'z+:1',sourceOut:'x+:1',at:[x+48,y,24],receiverPose:I,inside:'x-:2',out:'x+:2'},
        {sourcePose:vertical,sourceIn:'x+:1',sourceOut:'z+:1',at:[x,y+48,24],
            receiverPose:[[-1,0,0],[0,-1,0],[0,0,1]],inside:'y+:1',out:'y-:1'},
        {sourcePose:vertical,sourceIn:'x+:1',sourceOut:'z+:1',at:[x,y+48,24],
            receiverPose:[[0,-1,0],[1,0,0],[0,0,1]],inside:'x-:2',out:'x+:2'},
    ];
    return settings.flatMap((item,opening)=>{
        if(uprightSourceOnly&&item.sourcePose!==I)return [];
        const original={model:'4',r:item.receiverPose,input:item.inside,output:item.out};
        const alternatives=expandReceivers?verifiedReceiverModes[2][opening]??[]:[];
        return [original,...alternatives].flatMap(mode=>{
            const entities=[support,entity('source','12',[x,y,72],item.sourcePose),
                entity('receiver',mode.model,item.at,mode.r)];
            if(!fitsStock([...entities,{model:'MK'}],inventory))return [];
            return [{opening,inventory,entities,visits:[{id:'source',input:item.sourceIn,output:item.sourceOut},
                {id:'receiver',input:mode.input,output:mode.output,...(mode.briefCatch?{briefCatch:true}:{})}]}];
        });
    });
}

export function distanceToPath(point,path) {
    let best=Infinity;
    for(let i=1;i<path.length;i++) {
        const a=path[i-1],delta=path[i].map((value,k)=>value-a[k]);
        const length=delta.reduce((sum,x)=>sum+x*x,0);
        const along=length?delta.reduce((sum,x,k)=>sum+x*(point[k]-a[k]),0)/length:0;
        const f=Math.max(0,Math.min(1,along));
        best=Math.min(best,Math.hypot(...point.map((x,k)=>x-a[k]-delta[k]*f)));
    }
    return best;
}

export async function measureGravity(entry, {additionalLandingIds=[],verifyVerticalBores=false,inspectDropFrom=null}={}) {
    const {plan,scheme}=entry;
    const {meshes,endpoints}=prepare(scheme);
    const {simulation,observations:trace}=await runBullet(scheme,meshes,endpoints,{observe:true,horizon:HORIZON_S});
    assert.equal(scheme.ball.initial_speed_mps,0);
    assert.deepEqual(simulation.gravity_mps2,[0,0,-9.81]);
    assert.equal(Math.hypot(...trace[0].v,...trace[0].w),0);
    const [first,...remaining]=plan.visits;
    const route=scheme.finish?remaining.slice(0,-1):remaining;
    const receiver=route[0];
    const ground=simulation.first_ground_contact?.t??Infinity;
    const goal=simulation.goal_event;
    const stopAt=Math.min(ground,goal?.t??simulation.elapsed_s);
    const startExit=gate(plan,trace,first.id,first.output,false);
    const witness=[];
    let previous=startExit?.time_s;
    for(const visit of route) {
        if(previous===undefined||previous>=stopAt)break;
        const body=plan.entities.find(e=>e.id===visit.id);
        if(verifyVerticalBores&&visit.closedVertical===true){
            // Free fall inside a certified straight bore can involve no mesh
            // contact. Verify both gates and confinement to the channel.
            const entryPort=worldPort(body,visit.input),exitPort=worldPort(body,visit.output);
            assert.deepEqual(entryPort.normal.map(x=>x||0),[0,0,1]);
            assert.deepEqual(exitPort.normal.map(x=>x||0),[0,0,-1]);
            const path=channelPath(body,visit.input,visit.output);
            assert(path.every(p=>Math.hypot(p[0]-entryPort.position_mm[0],p[1]-entryPort.position_mm[1])<.02));
            const inlet=gate(plan,trace,visit.id,visit.input,true,previous-1/240);
            const exit=inlet&&gate(plan,trace,visit.id,visit.output,false,inlet.time_s);
            if(!inlet||!exit||inlet.time_s<previous-1/240||exit.time_s<=inlet.time_s||exit.time_s>=stopAt)break;
            const transit=trace.filter(f=>f.t>=inlet.time_s&&f.t<=exit.time_s);
            if(!transit.length||!transit.every(f=>distanceToPath(f.p.map(x=>x*1000),path)<=.5))break;
            witness.push({id:visit.id,inlet_s:inlet.time_s,firstContact_s:null,exit_s:exit.time_s,kind:'closed-vertical'});
            previous=exit.time_s;
            continue;
        }
        const isLanding=visit===receiver||additionalLandingIds.includes(visit.id);
        const inlet=isLanding?null:gate(plan,trace,visit.id,visit.input,true,previous-1/240);
        if(!isLanding&&(!inlet||inlet.time_s<previous-1/240))break;
        const start=inlet?.time_s??previous;
        const path=channelPath(body,visit.input,visit.output);
        const contacts=trace.filter(f=>f.t>=start && f.t<stopAt && f.contacts.includes(visit.id)
            && f.p.slice(0,2).every((x,i)=>Math.abs(x*1000-body.center_mm[i])<23)
            && distanceToPath(f.p.map(x=>x*1000),path)<=6);
        if(!contacts.length)break;
        const exit=gate(plan,trace,visit.id,visit.output,false,contacts[0].t);
        if(!exit||exit.time_s>=stopAt)break;
        if(contacts.filter(f=>f.t<exit.time_s).length<2){
            if(visit!==receiver||body.model!=='3'||visit.briefCatch!==true||contacts[0].t>=exit.time_s)break;
            // A short contact is sufficient only when the observed ball stays in the straight groove afterwards.
            const transit=trace.filter(f=>f.t>=contacts[0].t&&f.t<exit.time_s);
            const direction=worldPort(body,visit.output).normal;
            const travel=exit.point_m.reduce((n,x,i)=>n+(x-contacts[0].p[i])*direction[i]*1000,0);
            if(transit.length<3||travel<8||transit.some(f=>distanceToPath(f.p.map(x=>x*1000),path)>2))break;
        }
        witness.push({id:visit.id,inlet_s:inlet?.time_s??null,firstContact_s:contacts[0].t,exit_s:exit.time_s});
        previous=exit.time_s;
    }
    const complete=witness.length===route.length;
    const passed=Boolean(complete&&goal?.kind==='mesh-basin-floor-contact'&&goal.t<ground&&goal.t>previous);
    const status=passed?'success':simulation.outcome==='safety_limit'?'censored':'failure';
    const reason=passed?'ordered-zero-release-to-MK':!startExit?'source-outlet-unverified':
        !complete?'channel-exit-unverified':goal?'ground-before-MK':simulation.outcome;
    let dropPoint_mm=null;
    if(inspectDropFrom){
        const launch=witness.find(x=>x.id===inspectDropFrom);
        const z=.048+scheme.ball.radius_m;
        for(let i=1;launch&&i<trace.length;i++){
            const a=trace[i-1],b=trace[i];
            if(a.t<launch.exit_s-1/240||a.p[2]<z||b.p[2]>=z||b.t>stopAt)continue;
            const f=(a.p[2]-z)/(a.p[2]-b.p[2]);
            dropPoint_mm=a.p.map((x,k)=>(x+(b.p[k]-x)*f)*1000);
            break;
        }
    }
    return {status,reason,time_s:passed?goal.t:null,sourceExit_s:startExit?.time_s??null,witness,
        ...(inspectDropFrom?{dropPoint_mm}:{}),
        candidateGoal_s:goal?.t??null,termination:simulation.termination.cause};
}

const keyFor=state=>sha(stable(state.visits.map(v=>{
    const block=state.entities.find(e=>e.id===v.id);
    return [block.model,block.center_mm,block.r,v.input,v.output];
})));

function takeDiverse(rows,n,rank) {
    const sorted=[...rows].sort(rank), buckets=new Map();
    for(const row of sorted) {
        const last=row.state.visits.at(-1),body=row.state.entities.find(e=>e.id===last.id);
        const exit=worldPort(body,last.output),key=row.state.opening+':'+body.model+':'+exit.normal.join(',');
        if(!buckets.has(key))buckets.set(key,[]);
        buckets.get(key).push(row);
    }
    const selected=[];
    for(let slot=0;selected.length<n;slot++){
        let added=false;
        for(const items of buckets.values()){
            if(!items[slot])continue;
            selected.push(items[slot]);added=true;
            if(selected.length===n)break;
        }
        if(!added)break;
    }
    return selected;
}

export function closeGravityState(state,area,kit,key=keyFor(state)) {
    const receiver=state.entities.find(body=>body.id===state.visits[1].id)?.model??'4';
    const candidate=closeRoute(state,area,kit,{receiverModel:receiver});
    if(!candidate)return null;
    const id='gravity-zero-'+key.slice(0,24);
    const {WTrack}=renderedCatalog();
    const finish=candidate.plan.entities.at(-1);
    const snapped=finish.center_mm.map(x=>24+48*Math.round((x-24)/48));
    if(snapped.some((x,i)=>Math.abs(x-finish.center_mm[i])>.02))return null;
    finish.center_mm=snapped;
    const scheme=WTrack.validate({...candidate.scheme,scheme_id:id,ball:{...BALL},
        instances:candidate.scheme.instances.map(e=>e.id===finish.id?{...e,position_m:snapped.map(x=>x/1000)}:e),
        name:'零初速轨道 · '+candidate.scheme.instances.length+'块',description:`12号从静止出球，经${receiver}号接球并继续进入MK。`});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    return {state,key,id,geometry:{plan:candidate.plan,scheme,gravityStart:true}};
}

export async function designGravity(raw,signal,{
    ranker=null,measure=measureGravity,modelId=MODEL_ID,checkpointSha256=null,expandReceivers=false,deferFinish=false,uprightSourceOnly=false,
    lateRoundTrialLimit=null,
}={}) {
    assert(lateRoundTrialLimit===null||(Number.isSafeInteger(lateRoundTrialLimit)&&lateRoundTrialLimit>0));
    const {inventory,area,budget,beamWidth,seed}=gravityInput(raw);
    const kit=searchKit(inventory),records=[],seen=new Set();
    let frontier=openings(inventory,area,expandReceivers,uprightSourceOnly), depth=0;
    const openingCount=frontier.length;
    const searchVersion=[VERSION,expandReceivers&&RECEIVER_COVERAGE_VERSION,deferFinish&&'deferred-finish-v1',
        uprightSourceOnly&&'upright-source-v1',lateRoundTrialLimit&&`late-round-limit-${lateRoundTrialLimit}-v1`].filter(Boolean).join('+');
    const openingBudget=expandReceivers?Math.max(3,Math.min(8,Math.floor(budget/2))):3;
    const afterUnclosed=new WeakSet();
    const deferred={eligible:0,ranked:0,expanded:0,finished:0,passed:0};
    const stableOrder=(a,b)=>sha(seed+':'+a.key).localeCompare(sha(seed+':'+b.key));
    const score=(a,b)=>(b.observation.status==='success')-(a.observation.status==='success') ||
        b.observation.witness.length-a.observation.witness.length ||
        (b.observation.time_s??0)-(a.observation.time_s??0) || stableOrder(a,b);
    while(frontier.length&&records.length<budget){
        signal.throwIfAborted();
        const available=[],unclosed=[];
        for(const state of frontier){
            const key=keyFor(state);
            if(seen.has(key))continue;
            seen.add(key);
            const candidate=closeGravityState(state,area,kit,key);
            if(candidate){
                available.push(candidate);
            }else if(deferFinish&&state.entities.length<15){
                const successors=groundSuccessors(state,area);
                if(successors.length)unclosed.push({state,key,successors});
            }
        }
        deferred.eligible+=unclosed.length;
        let rank=stableOrder;
        const rankable=unclosed.length?[...available,...unclosed]:available;
        if(ranker&&depth>0&&rankable.length){
            const scores=await ranker.score(rankable);
            if(scores.length!==rankable.length||scores.some(x=>!Number.isFinite(x)))throw Error("重力 GNN 返回无效评分");
            for(const [i,row] of rankable.entries())row.learnedScore=scores[i];
            deferred.ranked+=unclosed.length;
            rank=(a,b)=>b.learnedScore-a.learnedScore||stableOrder(a,b);
        }
        const roundBudget=depth===0?openingBudget:Math.max(12,beamWidth*3);
        const trialLimit=depth>=2?(lateRoundTrialLimit??roundBudget):roundBudget;
        const rows=takeDiverse(available,Math.min(budget-records.length,roundBudget,trialLimit),rank);
        if(!rows.length&&!unclosed.length)break;
        let next=0;
        await Promise.all(Array.from({length:Math.min(6,rows.length)},async()=>{
            while(next<rows.length){
                signal.throwIfAborted();
                const row=rows[next++];
                row.observation=await measure(row.geometry);
            }
        }));
        records.push(...rows);
        for(const row of rows){
            if(!afterUnclosed.has(row.state))continue;
            deferred.finished++;
            if(row.observation.status==='success')deferred.passed++;
        }
        const viable=rows.filter(row=>row.observation.witness.length===row.state.visits.length-1);
        const continuing=unclosed.length
            ?takeDiverse([...viable,...unclosed],beamWidth,rank).filter(row=>row.successors)
            :[];
        deferred.expanded+=continuing.length;
        frontier=[...takeDiverse(viable,beamWidth-continuing.length,score),...continuing].flatMap(row=>{
            if(row.state.entities.length>=15)return [];
            const successors=row.successors??groundSuccessors(row.state,area);
            if(row.successors||afterUnclosed.has(row.state))for(const child of successors)afterUnclosed.add(child);
            return successors;
        });
        depth++;
    }
    const passes=records.filter(row=>row.observation.status==='success');
    const selected=[];
    const add=row=>{if(row&&!selected.includes(row)&&selected.length<LIMIT)selected.push(row);};
    const byTime=[...passes].sort((a,b)=>b.observation.time_s-a.observation.time_s||stableOrder(a,b));
    // Keep the fastest candidate and a witness for each successful physical length.
    add(byTime[0]);
    for(const length of [...new Set(byTime.map(row=>row.state.entities.length))].sort((a,b)=>b-a))
        add(byTime.find(row=>row.state.entities.length===length));
    if(expandReceivers){
        const firstReceiver=row=>row.geometry.plan.entities.find(body=>body.id===row.geometry.plan.visits[1].id).model;
        const represented=new Set(selected.map(firstReceiver));
        for(const row of byTime){
            const model=firstReceiver(row);
            if(represented.has(model))continue;
            add(row);
            represented.add(model);
        }
    }
    byTime.forEach(add);
    if(!selected.length)records.sort(score).slice(0,Math.min(3,LIMIT)).forEach(add);
    const searchId=randomUUID(),environmentHash=sha(stable({version:searchVersion,physicsRevision,ball:BALL,horizon_s:HORIZON_S,...(checkpointSha256?{checkpointSha256}:{})}));
    const entries=selected.map(row=>({candidateId:row.id,environmentHash,static:row.geometry,
        prediction:{kind:'prefix-search',searchMethod:searchVersion,modelId,fullPose3d:true,
            functionalEntities:row.geometry.plan.visits.length,supportEntities:1,
            totalEntities:row.geometry.scheme.instances.length,actualLayers:2,routeLayers:2}}));
    const diagnostics={engine:'Bullet',initialSpeed_mps:0,scoring:ranker?'gnn-plus-Bullet':'rules-plus-Bullet',starter:'12',...(expandReceivers?{receiverModels:firstReceiverModels(2,uprightSourceOnly)}:{receiver:'4'}),...(checkpointSha256?{checkpointSha256}:{}),
        openings:openingCount,depths:depth,budget,physicsRuns:records.length,successfulCandidates:passes.length,
        successfulPhysicalLengths:[...new Set(passes.map(r=>r.geometry.scheme.instances.length))].sort((a,b)=>a-b),
        longestSuccessfulTime_s:byTime[0]?.observation.time_s??null,layerCounts:{1:0,2:entries.length,3:0,4:0},
        ...(deferFinish?{deferredFinish:deferred}:{})};
    const result={searchId,arm:ARM,modelId,completionVersion:searchVersion,geometryFamily:'rendered',environmentHash,entries,diagnostics};
    const rounds=resolve(root,'output/platform-web/v1/designs');
    mkdirSync(rounds,{recursive:true});
    const evidence=resolve(root,'output/platform-web/gravity',searchId);
    mkdirSync(evidence,{recursive:true});
    writeFileSync(resolve(evidence,'search-evidence.json'),JSON.stringify({diagnostics,input:raw,candidates:records.map(
        ({id,state,observation,geometry})=>({id,opening:state.opening,observation,...geometry}))}),{flag:'wx'});
    writeFileSync(resolve(rounds,searchId+'.json'),JSON.stringify({...result,input:raw,evidenceDirectory:evidence}),{flag:'wx'});
    return result;
}

