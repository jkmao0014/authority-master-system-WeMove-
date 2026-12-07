// Version isolated: geometry/visit search only. No simulator,inference or labels.
import {stockAndSupport,materializeWalk} from './diverse-static-generation.mjs';
import {posedNode,absoluteWalkKey,rotationIndex} from './diverse-channel-registry.mjs';
import {measuredPortConnection} from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import {sha,stable} from './relative-dataset-lineage.mjs';
export const VERSION='coverage-visit-geometry-generator-v1',SEED=20261028;
const need=(v,m)=>{if(!v)throw Error('coverage-generator: '+m);},dirs=[[1,0],[0,1],[-1,0],[0,-1]],sameCell=(a,b)=>a.col===b.col&&a.row===b.row&&a.layer===b.layer;
export const entitiesOf=nodes=>[...new Map(nodes.map(n=>[n.entity.instanceId,n.entity])).values()];
export const contact=(a,b)=>a.entity.instanceId!==b.entity.instanceId&&measuredPortConnection({...a,placement:a.entity},{...b,placement:b.entity}).ok;
const turn=n=>n.mode.terminal?'M':(n.mode.outputDir-n.mode.inputTravelDir+4)%4===0?'S':(n.mode.outputDir-n.mode.inputTravelDir+4)%4===1?'R':'L';
export function geometryKey(nodes){const first=nodes[0].input;return stable(nodes.map(n=>[n.entity.col-nodes[0].entity.col,n.entity.row-nodes[0].entity.row,n.entity.layer,
    [n.input.x-first.x,n.input.y,n.input.z-first.z].map(x=>Number(x.toFixed(7))),n.output&&[n.output.x-first.x,n.output.y,n.output.z-first.z].map(x=>Number(x.toFixed(7)))]));}
export function structuralBeam(states,width,seed){
    const geometries=new Map();for(const state of states){const k=geometryKey(state.nodes)+'|'+state.transferIndex;if(!geometries.has(k))geometries.set(k,[]);geometries.get(k).push(state);}
    const groups=new Map();let siblingPruned=0;
    for(const xs of geometries.values()){
        const ranked=xs.map(s=>({s,key:sha(seed+'|'+absoluteWalkKey(s.nodes))})).sort((a,b)=>a.key.localeCompare(b.key));xs.splice(0,xs.length,...ranked.map(x=>x.s));siblingPruned+=xs.length-1;
        const s=xs[0],word=s.nodes.map(turn).join(''),e=entitiesOf(s.nodes),w=Math.max(...e.map(x=>x.col))-Math.min(...e.map(x=>x.col))+1,h=Math.max(...e.map(x=>x.row))-Math.min(...e.map(x=>x.row))+1,
            k=[s.transferIndex??'upper',word.slice(-6),Math.floor((word.match(/[RL]/g)?.length??0)/3),w>h?'wide':w<h?'tall':'square',s.nodes.length-e.length].join('|');
        if(!groups.has(k))groups.set(k,[]);groups.get(k).push(s);
    }
    const bins=[...groups.entries()].map(([key,xs])=>({key:sha(seed+'|bin|'+key),xs:xs.map(s=>({s,key:sha(seed+'|retain|'+absoluteWalkKey(s.nodes))})).sort((a,b)=>a.key.localeCompare(b.key)).map(x=>x.s)})).sort((a,b)=>a.key.localeCompare(b.key)).map(x=>x.xs),kept=[];
    for(let r=0;kept.length<width&&bins.some(xs=>xs.length>r);r++)for(const xs of bins){if(xs[r])kept.push(xs[r]);if(kept.length===width)break;}
    return{kept,geometryFamilies:geometries.size,strata:groups.size,siblingPruned};
}
export function validateTask(s){
    need(s&&Number.isInteger(s.target)&&s.target>=6&&s.target<=24,'functional target6..24');
    need(['contact','registered-drop','registered-reuse'].includes(s.kind),'registered kind only');
    need(s.workspace?.layers===2&&['cols','rows'].every(k=>Number.isInteger(s.workspace[k])&&s.workspace[k]>=2&&s.workspace[k]<=18),'two-layer bounded workspace');
    need(s.inventory?.['MK.glb']===1&&Object.values(s.inventory).every(n=>Number.isInteger(n)&&n>=0&&n<=100),'stock');
    need(Number.isInteger(s.budget)&&s.budget>0&&Number.isInteger(s.beamWidth)&&s.beamWidth>0&&Number.isInteger(s.maximumReturned)&&s.maximumReturned>0,'search ceilings');
    need(!['physics','friction','gravity','gravityCells','initialSpeed','initialSpeedCells','restitution','linearDamping','angularDamping','maxTime','captureRadius'].some(k=>Object.hasOwn(s,k)),'physics override forbidden');
    need(s.start&&['2.glb','4.glb'].includes(s.start.modelName)&&[0,1].includes(s.start.layer),'registered release model');
    need((s.allowedDropIndices??[]).every(i=>Number.isInteger(i)&&i>=1&&i<=s.target-3),'drop window');
    if(s.kind==='registered-drop')need(s.start.layer===1&&s.inventory['11.glb']===1&&s.allowedDropIndices.length,'registered drop stock/window');
    if(s.kind==='registered-reuse')need(['7.glb','8.glb'].includes(s.sourceModel)&&Number.isInteger(s.upperCount)&&s.upperCount>=6&&s.upperCount<=20&&s.target-s.upperCount>=2,'registered reuse interface and tail');
    return s;
}
export function appendVisit(state,node,s,{flight=false}={}){
    const last=state.nodes.at(-1),old=entitiesOf(state.nodes),existing=old.find(e=>e.instanceId===node.entity.instanceId);
    const rigid=e=>[e.instanceId,e.modelName,e.col,e.row,e.layer,rotationIndex(e.rotation)];
    if(existing&&stable(rigid(existing))!==stable(rigid(node.entity)))return{rejection:'existing-entity-pose-mutated'};
    if(state.nodes.some(n=>n.physicalKey===node.physicalKey))return{rejection:'same-physical-hole'};
    if(last.entity.instanceId===node.entity.instanceId)return{rejection:'same-entity-immediate-transfer'};
    if(!flight&&!contact(last,node))return{rejection:'port-height-direction'};
    if(flight&&state.transferIndex!==null)return{rejection:'second-base-flight'};
    if(flight){const d=last.mode.outputDir,delta=dirs[d],planar=Math.hypot(last.output.x-node.input.x,last.output.z-node.input.z),
        direct=last.entity.modelName==='11.glb'&&last.mode.ability==='drop'&&d===0&&last.mode.inputTravelDir===0,
        reused=state.nodes.length-old.length>=2&&state.nodes.filter(n=>n.entity.instanceId===last.entity.instanceId).length>=2,
        lower=reused&&((last.mode.id==='7.glb:nonuniform:0:1-0'&&d===0)||(last.mode.id==='8.glb:nonuniform:0:1-2'&&d===2));
        if(!(direct||lower)||last.entity.layer!==1||node.entity.modelName!=='4.glb'||node.mode.entryLane!=='top'||node.mode.inputTravelDir!==d||node.mode.outputDir!==d||node.entity.layer!==0||
            node.entity.col!==last.entity.col+delta[0]||node.entity.row!==last.entity.row+delta[1]||last.output.y<=node.input.y||planar>=1e-7||old.some(e=>e.col===node.entity.col&&e.row===node.entity.row)||contact(last,node))return{rejection:'unregistered-flight'};
    }
    const entities=existing?old:[...old,node.entity];if(!stockAndSupport(entities,s))return{rejection:'stock-bounds-overlap-support'};
    if(entities.length>s.target||state.nodes.length>=32)return{rejection:'functional-or-visit-ceiling'};
    return{state:{...state,nodes:[...state.nodes,node],transferIndex:flight?state.nodes.length-1:state.transferIndex,
        operations:[...(state.operations??[]),{kind:existing?'reuse-existing-channel':'place-new-entity',instanceId:node.entity.instanceId,modeId:node.mode.id}]}};
}
export function expandVisitState(state,s,registry){
    const a=state.nodes.at(-1);if(a.mode.terminal)return[];const out=[],old=entitiesOf(state.nodes),n=old.length;
    if(s.allowReuse!==false)for(const e of old)for(const m of registry.modes.filter(m=>m.modelName===e.modelName&&rotationIndex(m.rotation)===rotationIndex(e.rotation))) {
        const b=posedNode(e,m),result=appendVisit(state,b,s);if(result.state)out.push(result.state);
    }
    if(n>=s.target)return out;
    const top=registry.modes.filter(m=>(m.entryLane==='top'||m.terminal)&&(s.inventory[m.modelName]??0)>0&&(!s.allowedModels||s.allowedModels.includes(m.modelName)));
    for(const m of top){
        if(m.terminal?(n!==s.target-1||s.kind!=='contact'&&state.transferIndex===null):n===s.target-1)continue;
        if(m.modelName==='11.glb'&&(s.kind!=='registered-drop'||state.transferIndex!==null||a.entity.layer!==1||m.inputTravelDir!==0||m.outputDir!==0||!s.allowedDropIndices.includes(state.nodes.length)))continue;
        if(s.kind==='registered-drop'&&state.transferIndex===null&&a.entity.modelName!=='11.glb'&&m.modelName!=='11.glb'&&state.nodes.length>=Math.max(...s.allowedDropIndices))continue;
        const p=m.geometryPorts.input.point,
            position={col:Math.round(a.output.x-.5-p.x),row:Math.round(a.output.z-.5-p.z),layer:Math.round(a.output.y-p.y)},
            e={instanceId:'e'+n,modelName:m.modelName,...position,rotation:m.rotation};
        let flight=false;
        if(a.entity.modelName==='11.glb'&&a.entity.layer===1&&state.transferIndex===null&&m.modelName==='4.glb'&&m.inputTravelDir===0&&m.outputDir===0){
            Object.assign(e,{col:a.entity.col+1,row:a.entity.row,layer:0});flight=true;
            if(old.some(v=>v.col===e.col&&v.row===e.row))continue;
        }
        if(flight&&s.kind!=='registered-drop')continue;
        const result=appendVisit(state,posedNode(e,m),s,{flight});if(result.state)out.push(result.state);
    }
    return out;
}
export function searchVisitRoutes(raw,registry,{initialState=null,exhaustive=false,signal}={}){
    const s=validateTask(raw),firstMode=registry.modes.find(m=>m.modelName===s.start.modelName&&m.entryLane==='top'&&m.inputTravelDir===(s.start.direction??0)&&m.outputDir===(s.start.direction??0)&&(!s.start.rotation||rotationIndex(m.rotation)===rotationIndex(s.start.rotation)));
    need(firstMode,'verified first mode');
    let beam=[initialState??{nodes:[posedNode({instanceId:'e0',modelName:s.start.modelName,col:s.start.col,row:s.start.row,layer:s.start.layer,rotation:firstMode.rotation},firstMode)],transferIndex:null,operations:[]}],expanded=0,budgetExhausted=false,returnLimitHit=false;
    need(stockAndSupport(entitiesOf(beam[0].nodes),s),'first inventory/bounds/support');
    const states=[],perDepth=[],seen=new Set();
    while(beam.length){const next=[];for(const state of beam){if(signal?.aborted)throw Error('coverage-generator: cancelled');
        for(const ns of expandVisitState(state,s,registry)){
            if(expanded>=s.budget){budgetExhausted=true;break;}expanded++;
            if(ns.nodes.at(-1).mode.terminal){const key=absoluteWalkKey(ns.nodes);if(seen.has(key))continue;seen.add(key);states.push(ns);if(!exhaustive&&states.length>=s.maximumReturned){returnLimitHit=true;break;}}
            else next.push(ns);
        }if(budgetExhausted||returnLimitHit)break;}
        const selection=exhaustive?{kept:next,strata:null,siblingPruned:0}:structuralBeam(next,s.beamWidth,s.seed);
        perDepth.push({visits:beam[0].nodes.length,parents:beam.length,available:next.length,kept:selection.kept.length,strata:selection.strata,siblingPruned:selection.siblingPruned,discarded:next.length-selection.kept.length});
        beam=selection.kept;if(budgetExhausted||returnLimitHit)break;
    }
    return{states,diagnostics:{expanded,budget:s.budget,budgetExhausted,returnLimitHit,perDepth,beamTruncated:perDepth.some(p=>p.discarded>0),
        exhaustiveComplete:exhaustive&&!budgetExhausted&&!returnLimitHit,noRouteIsNotProofOfInfeasibility:true,entityVisitsSeparated:true,maximumVisits:32}};
}
// Upper endpoint is fixed by the existing 11 ->4-middle ->7/8-lower interface.
// Interior turns,model choices,upper length,and ground tail are searched independently.
export function searchReuseUpper(raw,registry){
    const s=validateTask(raw),source=s.sourceModel,from=3,to=source==='7.glb'?2:0,
        find=(model,lane,a,b)=>registry.modes.find(m=>m.modelName===model&&m.entryLane===lane&&m.inputTravelDir===a&&m.outputDir===b&&(model!==source||rotationIndex(m.rotation)===0)),
        first=posedNode({instanceId:'e0',modelName:'4.glb',col:s.start.col,row:s.start.row,layer:1,rotation:-Math.PI/2},find('4.glb','top',3,3)),
        secondMode=find(source,'top',from,to),second=posedNode({instanceId:'e1',modelName:source,col:s.start.col,row:s.start.row-1,layer:1,rotation:secondMode.rotation},secondMode),
        middle=posedNode(first.entity,registry.modes.find(m=>m.modelName==='4.glb'&&m.entryLane==='middle'&&rotationIndex(m.rotation)===rotationIndex(first.entity.rotation)&&m.inputTravelDir===3&&m.outputDir===3)),
        lower=posedNode(second.entity,find(source,'lower-high',3,source==='7.glb'?0:2)),goal={col:s.start.col,row:s.start.row+1},reserved={col:second.entity.col+(source==='7.glb'?1:-1),row:second.entity.row};
    need(contact(first,second)&&contact(middle,lower),'registered anchor contacts');
    let beam=[{nodes:[first,second],transferIndex:null,operations:[]}],expanded=0,budgetExhausted=false,returnLimitHit=false;const states=[],perDepth=[],rejects={};
    const pool=registry.modes.filter(m=>m.entryLane==='top'&&m.modelName!=='MK.glb'&&(s.inventory[m.modelName]??0)>0);
    for(let count=2;count<s.upperCount&&beam.length;count++){const next=[];
        for(const state of beam){const a=state.nodes.at(-1);for(const m of pool.filter(m=>m.inputTravelDir===a.mode.outputDir&&(count===s.upperCount-1?m.modelName==='11.glb'&&m.inputTravelDir===3&&m.outputDir===3:m.modelName!=='11.glb'))){
            if(expanded>=s.budget){budgetExhausted=true;break;}expanded++;
            const p=m.geometryPorts.input.point,e={instanceId:'e'+count,modelName:m.modelName,col:Math.round(a.output.x-.5-p.x),row:Math.round(a.output.z-.5-p.z),layer:1,rotation:m.rotation};
            if(e.col===reserved.col&&e.row===reserved.row)continue;
            const remaining=s.upperCount-count-1;if(Math.abs(e.col-goal.col)+Math.abs(e.row-goal.row)>remaining)continue;
            const result=appendVisit(state,posedNode(e,m),s);if(!result.state){rejects[result.rejection]=(rejects[result.rejection]??0)+1;continue;}
            if(count===s.upperCount-1){let closed=result.state;for(const n of [middle,lower]){const r=appendVisit(closed,n,s);if(!r.state){closed=null;break;}closed=r.state;}
                if(closed){states.push(closed);if(states.length>=s.upperReturned){returnLimitHit=true;break;}}}
            else next.push(result.state);
        }if(budgetExhausted||returnLimitHit)break;}
        const selection=structuralBeam(next,s.beamWidth,s.seed);perDepth.push({functionalCount:count+1,available:next.length,kept:selection.kept.length,strata:selection.strata,discarded:next.length-selection.kept.length});beam=selection.kept;
        if(budgetExhausted||returnLimitHit)break;
    }
    return{states,diagnostics:{expanded,budget:s.budget,budgetExhausted,returnLimitHit,perDepth,rejections:rejects,exhaustiveComplete:false,
        noRouteIsNotProofOfInfeasibility:true,interface:'unchanged 11-contact-4-middle-7/8-lower-high to adjacent ground4',upperCount:s.upperCount}};
}
export function generateCoverageTask(task,registry,args){
    validateTask(task);const errors=[],entries=[],searches=[];let states=[];
    if(task.kind!=='registered-reuse'){const r=searchVisitRoutes(task,registry);states=r.states;searches.push(r.diagnostics);}
    else{const upper=searchReuseUpper(task,registry);searches.push({phase:'upper-with-reuse',...upper.diagnostics});
        for(const prefix of upper.states){const a=prefix.nodes.at(-1),d=a.mode.outputDir,m=registry.modes.find(m=>m.modelName==='4.glb'&&m.entryLane==='top'&&m.inputTravelDir===d&&m.outputDir===d),
            e={instanceId:'e'+entitiesOf(prefix.nodes).length,modelName:'4.glb',col:a.entity.col+dirs[d][0],row:a.entity.row+dirs[d][1],layer:0,rotation:m.rotation};
            if(entitiesOf(prefix.nodes).some(x=>x.col===e.col&&x.row===e.row))continue;
            const r=appendVisit(prefix,posedNode(e,m),task,{flight:true});if(!r.state)continue;
            const tail=searchVisitRoutes({...task,maximumReturned:task.tailReturned},registry,{initialState:r.state});states.push(...tail.states);searches.push({phase:'ground-tail',...tail.diagnostics});
            if(states.length>=task.maximumReturned)break;
        }}
    for(const state of states)try{
        const entry=materializeWalk(state.nodes,args,{inventory:task.inventory,workspace:task.workspace,taskId:task.taskId,transferIndex:state.transferIndex,lowerLanding:task.kind==='registered-reuse',
            recipe:{kind:VERSION,profile:task.profile,seed:task.seed,budget:task.budget,beamWidth:task.beamWidth,target:task.target,upperCount:task.upperCount??null,sourceModel:task.sourceModel??null,
                allowedDropIndices:task.allowedDropIndices??[],workspace:task.workspace,upperReturned:task.upperReturned??null,tailReturned:task.tailReturned??null,operations:state.operations}});
        entry.row.provenance={...entry.row.provenance,generatorVersion:VERSION,physicalExecutionAuthorized:false};
        entry.generationContext={version:VERSION,taskId:task.taskId,operations:state.operations};entries.push(entry);
    }catch(error){if(!/^(P51-geometry:initial-release-pending|P51-observer:|illegal-port-connection)/.test(error.message))throw error;errors.push({walkSHA256:sha(absoluteWalkKey(state.nodes)),reason:error.message});}
    return{entries,diagnostics:{searches,materialized:entries.length,contractRejections:errors,exhaustiveComplete:false,newPhysicalTrials:0,trainingRuns:0,inferenceCalls:0}};
}
export function coverageTasks(){
    const tasks=[],lengths=[6,8,10,12,16,20,24],make=(target,kind,profile,variant,extra={})=>{
        const inventory=Object.fromEntries(['1.glb','2.glb','3.glb','4.glb','5.glb','6.glb','7.glb','8.glb','9.glb','10.glb','11.glb','MK.glb'].map(m=>[m,0]));
        inventory['MK.glb']=1;inventory['1.glb']=kind==='contact'?0:target;
        const sets=[['2.glb','3.glb','5.glb','6.glb'],['2.glb','4.glb','5.glb','6.glb','9.glb'],['2.glb','3.glb','5.glb','6.glb','8.glb','10.glb'],['2.glb','4.glb','5.glb','6.glb','7.glb','8.glb','9.glb','10.glb']];
        for(const m of sets[variant%4])inventory[m]=m==='2.glb'?Math.max(1,target-2-variant):/^(5|6|7|8)\./.test(m)?Math.max(2,Math.ceil(target/(variant%2?2:3))):Math.max(2,Math.ceil(target/3));
        if(kind!=='contact'){inventory['11.glb']=1;inventory['4.glb']=Math.max(3,inventory['4.glb']);}
        if(kind==='registered-reuse'){inventory[extra.sourceModel]=Math.max(2,inventory[extra.sourceModel]);inventory['4.glb']=Math.max(4,Math.ceil(target/3));}
        const workspace={cols:kind==='registered-reuse'?16:[10,12,14,16][variant%4],rows:kind==='registered-reuse'?14:[14,10,16,12][variant%4],layers:2},
            start=kind==='registered-reuse'?{modelName:'4.glb',col:7,row:6,layer:1,direction:3,rotation:-Math.PI/2}:{modelName:'2.glb',col:2,row:2,layer:kind==='contact'?0:1},
            spec={target,kind,profile,inventory,workspace,start,seed:SEED,budget:60000,beamWidth:96,maximumReturned:12,allowReuse:true,...extra};
        return{...spec,taskId:'coverage-task-'+sha(stable(spec)).slice(0,20)};
    };
    for(const n of lengths)for(let v=0;v<4;v++)tasks.push(make(n,'contact',['straight-rich','straight-curve','mixed-channel','turn-rich'][v],v));
    for(const n of lengths)for(let phase=0;phase<3;phase++){const allowedDropIndices=Array.from({length:n-3},(_,i)=>i+1).filter(i=>Math.min(2,Math.floor(i/(n-1)*3))===phase);
        if(allowedDropIndices.length)tasks.push(make(n,'registered-drop',['early-drop','middle-drop','late-drop'][phase],phase+1,{allowedDropIndices}));}
    for(const [target,counts]of [[12,[8,10]],[16,[8,10,12,14]],[20,[8,12,14,16]],[24,[10,14,18,20]]])for(const upperCount of counts)for(const sourceModel of ['7.glb','8.glb'])
        tasks.push(make(target,'registered-reuse','reuse-'+sourceModel+'-upper'+upperCount,upperCount/2,{upperCount,sourceModel,upperReturned:6,tailReturned:3}));
    return tasks;
}
export function enumerateVisitWalks(graph,startId,{targetChannelId,maximumVisits=32,maximumStates=100000}={}){
    const modes=graph.nodes.map(n=>posedNode(n.placement,n.mode)),by=new Map(graph.nodes.map((n,i)=>[n.channelId,modes[i]])),routes=[];
    let expanded=0,truncated=false;const start=by.get(startId);need(start,'fixed-layout start');
    function dfs(path){if(expanded>=maximumStates){truncated=true;return;}expanded++;const last=path.at(-1);
        if(targetChannelId?last===by.get(targetChannelId):last.mode.terminal){routes.push(path.map(n=>graph.nodes[modes.indexOf(n)].channelId));return;}
        if(path.length>=maximumVisits||last.mode.terminal)return;
        for(const n of modes){if(truncated)return;if(path.some(v=>v.physicalKey===n.physicalKey)||!contact(last,n))continue;dfs([...path,n]);}}
    dfs([start]);return{routes,expanded,exhaustiveComplete:!truncated,budgetExhausted:truncated,maximumVisits,universe:'declared fixed layout contact walks with nonrepeated physical holes;not arbitrary layouts/flights'};
}
