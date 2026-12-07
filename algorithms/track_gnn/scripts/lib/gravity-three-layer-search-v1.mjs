import assert from 'node:assert/strict';
import {alignedModes} from './rendered-forward-pose3d-v3.mjs';
import {I,quaternion,worldPort,channelPath} from './rendered-two-layer-plans-v1.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {topGrooveModes,supportVariants,naturalDropActions,groundSuccessors,fitsStock} from './two-layer-natural-drop.mjs';
import {closeGravityState,distanceToPath,measureGravity} from './gravity-start-search-v1.mjs';
import {geometryKey} from './gravity-action-graph-v1.mjs';
import {searchKit} from './platform-two-layer-v2.mjs';
import {verifiedReceiverModes} from './verified-gravity-receivers-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const THREE_SEARCH_VERSION='zero-release-three-layer-beam-v1';
const ballSupport=(id,model,center_mm,r=I)=>({id,model,center_mm,r,quaternion_xyzw:quaternion(r)});
const last=state=>state.visits.at(-1);
const find=(state,id)=>state.entities.find(e=>e.id===id);
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0);
const cell=p=>p.join(',');
const same=(a,b)=>a.every((n,i)=>Math.abs(n-b[i])<.02);
const inside=([x,y],{cols,rows})=>x>=24&&x<=cols*48-24&&y>=24-rows*48&&y<=-24;
const modes=()=>topGrooveModes();

function addGroundSupports(state,upper,variants,area){
    const entities=[...state.entities];
    for(const body of upper){
        if(!inside(body.center_mm,area))return null;
        const at=[body.center_mm[0],body.center_mm[1],24];
        const lower=entities.find(e=>cell(e.center_mm)===cell(at));
        if(lower){
            if(!bearing(lower,'top').passed)return null;
            continue;
        }
        const available=variants.filter(v=>fitsStock([...entities,{model:v.model},{model:'MK'}],state.inventory));
        available.sort((a,b)=>entities.filter(e=>e.model===a.model).length-entities.filter(e=>e.model===b.model).length);
        if(!available.length)return null;
        const {model,r}=available[0];
        entities.push(ballSupport('foot-'+entities.length,model,at,r));
    }
    return {...state,entities};
}

export function gravityThreeLayerOpenings(inventory,area,variants=supportVariants(inventory),expandReceivers=false,uprightSourceOnly=false){
    const x=48*Math.floor((area.cols-1)/4)+24,y=-48*Math.floor((area.rows-1)/2)-24;
    const up=ballSupport('source-prop','1',[x,y,72]);
    const lifts=[
        {r:I,inPort:'z+:1',outPort:'x+:1',offset:[48,0]},
        {r:[[0,1,0],[0,0,1],[1,0,0]],inPort:'x+:1',outPort:'z+:1',offset:[0,48]},
    ];
    return lifts.flatMap(({r,inPort,outPort,offset},opening)=>{
        if(uprightSourceOnly&&r!==I)return [];
        const source=ballSupport('source','12',[x,y,120],r);
        const exit=worldPort(source,outPort);
        const inlet=exit.normal.map(v=>-v);
        const original=modes().filter(mode=>mode.model==='4'&&same(mode.inormal,inlet));
        const alternatives=expandReceivers?verifiedReceiverModes[3][opening]??[]:[];
        return [...original,...alternatives].flatMap(mode=>{
            const receiver=ballSupport('receiver',mode.model,[x+offset[0],y+offset[1],72],mode.r);
            const state={opening,inventory,entities:[up,source,receiver],
                visits:[{id:source.id,input:inPort,output:outPort},
                    {id:receiver.id,input:mode.input,output:mode.output,...(mode.briefCatch?{briefCatch:true}:{})}]};
            const supported=addGroundSupports(state,[up,receiver],variants,area);
            return supported?[supported]:[];
        });
    });
}

export function gravityThreeLayerMiddleExtensions({state,midCount},area,supports=supportVariants(state.inventory)){
    return alignedModes(state,modes()).filter(({entity,alreadyPlaced})=>
        !alreadyPlaced&&entity.center_mm[2]===72).flatMap(({entity,visit})=>{
        const placed={...state,entities:[...state.entities,entity],visits:[...state.visits,visit]};
        const supported=addGroundSupports(placed,[entity],supports,area);
        return supported?[{state:supported,midCount:midCount+1}]:[];
    });
}
function straightness(state){
    const tail=last(state),body=find(state,tail.id);
    const input=worldPort(body,tail.input),output=worldPort(body,tail.output);
    return -dot(input.normal,output.normal);
}

function diverse(rows,max,key){
    const groups=new Map(),selected=[];
    for(const row of rows){
        const k=key(row);
        if(!groups.has(k))groups.set(k,[]);
        groups.get(k).push(row);
    }
    for(let i=0;selected.length<max;i++){
        let added=false;
        for(const group of groups.values()){
            if(!group[i])continue;
            selected.push(group[i]);added=true;
            if(selected.length===max)break;
        }
        if(!added)break;
    }
    return selected;
}

function connectionFamily(row){
    const v=last(row.state),body=find(row.state,v.id);
    const entry=worldPort(body,v.input),exit=worldPort(body,v.output);
    return stable([v.kind,entry.normal,exit.normal,entry.position_mm[2],exit.position_mm[2]]);
}

function* prioritizeCoverage(rows,retained){
    const used=new Set(retained);
    const choices=rows.filter(row=>!used.has(row)).map(row=>({row,connection:connectionFamily(row)}));
    const parents=new Map(),connections=new Map();
    const count=(map,key)=>map.get(key)??0;
    function record(row,connection){
        parents.set(row.upperKey,count(parents,row.upperKey)+1);
        connections.set(connection,count(connections,connection)+1);
    }
    for(const row of retained)record(row,connectionFamily(row));
    while(choices.length){
        const priority=({row,connection})=>count(parents,row.upperKey)+count(connections,connection);
        let best=0;
        for(let i=1;i<choices.length;i++)if(priority(choices[i])<priority(choices[best]))best=i;
        const [{row,connection}]=choices.splice(best,1);
        if(yield row)record(row,connection);
    }
}

export async function designGravityThreeLayer({inventory,area,budget,beamWidth,seed},
    {ranker=null,measure=measureGravity,concurrency=4,trace=null,initialStates=null,allowLanding=()=>true,
        landingPolicy='fallback',signal=null,presentationLimit=0,expandReceivers=false,diversifyTransitions=false,
        reserveCandidate=null,recoverAfterSuccess=false,uprightSourceOnly=false,initialLandingTrialLimit=null}={}){
    assert(Number.isInteger(budget)&&budget>=36);
    assert(['mixed','fallback'].includes(landingPolicy));
    assert(initialLandingTrialLimit===null||(Number.isSafeInteger(initialLandingTrialLimit)&&initialLandingTrialLimit>0));
    const recover=landingPolicy==='fallback';
    assert(Number.isInteger(beamWidth)&&beamWidth>=4);
    assert.equal(Object.values(inventory).reduce((a,b)=>a+b,0),16);
    const kit=searchKit(inventory),supports=supportVariants(inventory);
    const all=[],seen=new Set(),phases=[];
    let ranked=0;
    const family=row=>{
        const tail=last(row.state),e=find(row.state,tail.id);
        return stable([row.state.opening,row.midCount,e.model,worldPort(e,tail.output).normal]);
    };
    const order=(a,b)=>b.score-a.score||a.tie.localeCompare(b.tie);
    function replacementCandidate(phase,rows,selected,limit){
        if(!reserveCandidate||limit===0||selected.length!==limit)return null;
        const key=reserveCandidate(phase,{candidates:rows,selected});
        if(!key||selected.some(row=>row.key===key))return null;
        return rows.find(row=>row.key===key)??null;
    }
    function recordSelection(phase,rows,selected,group,extra={}){
        if(!trace)return;
        const chosen=new Map(selected.map((row,i)=>[row.key,i+1]));
        const seenInGroup=new Map();
        trace({phase,...extra,candidates:rows.map((row,i)=>{
            const bucket=group(row),rankInGroup=(seenInGroup.get(bucket)??0)+1;
            seenInGroup.set(bucket,rankInGroup);
            const v=last(row.state),e=find(row.state,v.id);
            return {key:row.key,rank:i+1,score:row.score,bucket,rankInGroup,
                keptAt:chosen.get(row.key)??null,opening:row.state.opening,
                action:{model:e.model,pose:e.r,position_mm:e.center_mm,input:v.input,output:v.output}};
        })});
    }
    async function rank(entries){
        signal?.throwIfAborted();
        const unique=new Map();
        for(const entry of entries){
            const key=geometryKey(entry.state);
            if(!unique.has(key))unique.set(key,{...entry,key,tie:sha(seed+':'+key)});
        }
        const rows=[...unique.values()];
        if(!rows.length)return rows;
        const scores=ranker?await ranker.score(rows):rows.map(({state})=>straightness(state));
        assert.equal(scores.length,rows.length);assert(scores.every(Number.isFinite));
        ranked+=rows.length;
        return rows.map((row,i)=>({...row,score:scores[i]})).sort(order);
    }

    async function probe(entries,limit,phase,broaden=false){
        signal?.throwIfAborted();
        const rows=[],retained=[],rejected=[],attempted=new Set();
        function add(row){
            attempted.add(row);
            const item=closeGravityState(row.state,area,kit,row.key);
            if(!item){
                if(trace)rejected.push({key:row.key,reason:'cannot-close'});
                return false;
            }
            const {plan,scheme}=item.geometry,layout=geometryKey(plan);
            if(seen.has(layout)){
                if(trace)rejected.push({key:row.key,reason:'already-measured'});
                return false;
            }
            seen.add(layout);
            assert(fitsStock(plan.entities,inventory));
            assert.deepEqual([...new Set(plan.entities.map(e=>e.center_mm[2]))].sort((a,b)=>a-b),[24,72,120]);
            rows.push({...row,layout,...item.geometry,scheme:{...scheme,name:'三层零初速 · '+plan.entities.length+'块',
                description:`第三层12号静止释放，第二层${find(plan,plan.visits[1].id).model}号接球，随后落到第一层并进入MK。`}});
            retained.push(row);
            return true;
        }
        const primaryLimit=broaden?Math.ceil(limit/2):limit;
        for(const row of diverse(entries,entries.length,family)){
            if(rows.length>=primaryLimit)break;
            add(row);
        }
        if(broaden&&rows.length<limit){
            const coverage=prioritizeCoverage(entries.filter(row=>!attempted.has(row)),retained);
            for(let step=coverage.next();!step.done&&rows.length<limit;){
                step=coverage.next(add(step.value));
            }
        }
        let replacement=null;
        const reserved=replacementCandidate(phase,entries,rows,limit);
        if(reserved&&!attempted.has(reserved)&&add(reserved)){
            const [displaced]=rows.splice(limit-1,1);
            seen.delete(displaced.layout);
            replacement={kept:reserved.key,displaced:displaced.key};
        }
        let next=0;
        await Promise.all(Array.from({length:Math.min(concurrency,rows.length)},async()=>{
            while(next<rows.length){
                signal?.throwIfAborted();
                const row=rows[next++];
                const options={additionalLandingIds:[row.flight.to]};
                if(recover&&row.upperKey)options.inspectDropFrom=row.flight.from;
                row.observation=await measure(row,options);
            }
        }));
        signal?.throwIfAborted();
        recordSelection(phase,entries,rows,family,{limit,rejected,...(replacement?{replacement}:{})});
        all.push(...rows);
        phases.push({phase,simulated:rows.length,passed:rows.filter(r=>r.observation.status==='success').length});
        return rows;
    }
    const physicallyPromising=(a,b)=>(b.observation.status==='success')-(a.observation.status==='success')
        ||b.observation.witness.length-a.observation.witness.length
        ||(b.observation.time_s??0)-(a.observation.time_s??0)||order(a,b);
    const inCrossing=row=>row.observation.witness.some(v=>v.id===row.flight.to);
    const extensions=(rows)=>rows.flatMap(row=>groundSuccessors(row.state,area).map(state=>
        ({state,flight:row.flight,midCount:row.midCount})));
    function select(phase,rows,max,group,broaden=false){
        const chosen=diverse(rows,broaden?Math.ceil(max/2):max,group);
        if(broaden&&chosen.length<max){
            const coverage=prioritizeCoverage(rows,chosen);
            for(let step=coverage.next();!step.done&&chosen.length<max;step=coverage.next(true))chosen.push(step.value);
        }
        const reserved=replacementCandidate(phase,rows,chosen,max);
        const replacement=reserved?{kept:reserved.key,displaced:chosen.at(-1).key}:null;
        if(reserved)chosen[chosen.length-1]=reserved;
        recordSelection(phase,rows,chosen,group,{limit:max,...(replacement?{replacement}:{})});
        return chosen;
    }
    function goodFrontier(rows,max,phase){
        const eligible=rows.filter(row=>inCrossing(row)
            ||row.observation.witness.length>=Math.max(1,row.state.visits.length-2)).sort(physicallyPromising);
        return select(phase,eligible,max,family);
    }

    const openingGroup=row=>{
        const receiver=find(row.state,last(row.state).id);
        const group=[row.state.opening,worldPort(receiver,last(row.state).output).normal];
        if(expandReceivers)group.push(receiver.model);
        return stable(group);
    };
    let upper=select('opening',await rank((initialStates??gravityThreeLayerOpenings(inventory,area,supports,expandReceivers,uprightSourceOnly)).map(state=>({state,midCount:0}))),
        beamWidth,openingGroup);
    assert(upper.length>0);
    const initialLandingBudget=Math.min(beamWidth*2,initialLandingTrialLimit??beamWidth*2);
    const firstWave=[],curvedLandings=[],remainingLandings=[];
    for(let mid=0;mid<=2&&upper.length;mid++){
        const options=upper.flatMap(row=>naturalDropActions(row.state,area,{entrySpeedMps:1.3})
            .filter(allowLanding).map(step=>({...step,midCount:mid,upperKey:row.key})));
        const primary=options.filter(step=>!recover||last(step.state).kind!=='quarter-arc');
        if(recover)curvedLandings.push(...options.filter(step=>last(step.state).kind==='quarter-arc'));
        const landing=await rank(primary);
        const checked=await probe(landing,Math.min(initialLandingBudget,budget-all.length),'second-drop-mid-'+mid,diversifyTransitions);
        firstWave.push(...checked);
        if(recover){
            const keys=new Set(checked.map(r=>r.key));
            remainingLandings.push(...landing.filter(r=>!keys.has(r.key)));
        }
        if(mid<2){
            const extensions=upper.flatMap(row=>gravityThreeLayerMiddleExtensions(row,area,supports)
                .map(entry=>({...entry,upperKey:row.key})));
            upper=select('middle-'+(mid+1),await rank(extensions),beamWidth,family,diversifyTransitions);
        }
    }

    async function expandLower(initial,tag=''){
        let frontier=goodFrontier(initial,beamWidth,'frontier-'+tag+'after-drop');
        for(let depth=1;frontier.length&&all.length<budget&&depth<=12;depth++){
            const next=await rank(extensions(frontier));
            if(!next.length)break;
            const tried=await probe(next,Math.min(beamWidth*2,budget-all.length),tag+'lower-'+depth);
            if(!tried.length)break;
            frontier=goodFrontier(tried,beamWidth,'frontier-'+tag+'lower-'+depth);
        }
    }
    await expandLower(firstWave);
    const remainingBudget=budget-all.length;
    const alreadyPassed=all.some(r=>r.observation.status==='success');
    if(recover&&remainingBudget>0&&(!alreadyPassed||recoverAfterSuccess)){
        const points=new Map();
        for(const row of firstWave){
            if(row.observation.dropPoint_mm&&!points.has(row.upperKey))points.set(row.upperKey,row.observation.dropPoint_mm);
        }
        const planned=[...curvedLandings,...remainingLandings];
        const ranked=await rank(planned);
        const distance=row=>{
            const point=points.get(row.upperKey);
            if(!point)return Infinity;
            const visit=last(row.state),catcher=find(row.state,visit.id);
            const path=channelPath(catcher,visit.input,visit.output);
            return distanceToPath([point[0],point[1],path[0][2]],path);
        };
        const refined=ranked.map(row=>({row,d:distance(row)}))
            .sort((a,b)=>(a.d===b.d?0:a.d-b.d)||order(a.row,b.row)).map(x=>x.row);
        // Leave room for the successful landing branches to extend downstream.
        const landingBudget=alreadyPassed?Math.ceil(remainingBudget/2):remainingBudget;
        const tried=await probe(refined,Math.min(beamWidth*2,landingBudget),'recovery-second-drop');
        await expandLower(tried,'recovery-');
    }
    assert(all.length<=budget);
    const passes=all.filter(r=>r.observation.status==='success')
        .sort((a,b)=>b.observation.time_s-a.observation.time_s||a.tie.localeCompare(b.tie));
    const best=passes[0];
    const candidates=passes.slice(0,presentationLimit).map(({layout,plan,scheme,flight,observation})=>
        ({layout,plan,scheme,flight,observation}));
    return {ranked,phases,simulations:all.length,passes:passes.length,
        ...(presentationLimit?{candidates}:{}),
        secondCatch:all.filter(inCrossing).length,unresolved:all.filter(r=>r.observation.status==='censored').length,
        best:best?{layout:best.layout,time_s:best.observation.time_s,blocks:best.plan.entities.length,plan:best.plan,
            scheme:best.scheme,flight:best.flight,observation:best.observation}:null,
        evidence:all.map(({layout,plan,flight,observation,score})=>({layout,plan,flight,observation,score}))};
}

