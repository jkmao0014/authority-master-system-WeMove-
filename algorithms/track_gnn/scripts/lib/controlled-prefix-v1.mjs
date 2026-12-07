// Outcomes-blind continuations under a fixed legal-state expansion allowance.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {posedNode,rotationIndex,absoluteWalkKey} from './diverse-channel-registry.mjs';
import {appendReuseVisit,initialReuseState,expandReuseState,uniqueEntities,reuseFeatures,reuseFlightRegion,materializeReuseState} from './multilevel-channel-reuse.mjs';
import {materializeProgressive} from './platform-progressive-generation.mjs';
import {staticTrainingInput,assertStaticOnly} from './platform-dataset-labels.mjs';

export const VERSION='controlled-prefix-completions-v1';
export const BUDGET=Object.freeze({seed:20261102,prefixes:32,actionsPerPrefix:4,expandedStatesPerAction:256,physicsSlotsPerAction:4,
    maximumPhysicsRuns:512,extraVisits:4,maximumVisitsPerEntity:4});
const near=(p,q)=>p===null||q===null?p===q:['x','y','z'].every(k=>Math.abs(p[k]-q[k])<1e-7);
export const stateKey=s=>absoluteWalkKey(s.nodes);
export const actionKey=s=>sha(stable({entity:s.nodes.at(-1).entity,mode:s.nodes.at(-1).mode.id,flight:s.flights.some(f=>f.toIndex===s.nodes.length-1)}));
export function decisionAction(s){
    const b=s.nodes.at(-1),a=s.nodes.at(-2),e=b.entity,flight=s.flights.some(f=>f.toIndex===s.nodes.length-1);
    assert(!b.mode.terminal,'pilot prefixes leave at least two unplaced entities');
    return{kind:s.operations.at(-1).kind,entity:{id:e.instanceId,modelName:e.modelName,col:e.col,row:e.row,layer:e.layer,rotationQuarter:rotationIndex(e.rotation)},
        visit:{entityId:e.instanceId,modelName:e.modelName,input:b.input,output:b.output,inputDir:b.mode.inputTravelDir,outputDir:b.mode.outputDir,terminal:false},
        transition:{type:flight?'registered-passive-flight':'measured-port-contact',requireAirborneThenReceiverContact:flight,flightRegion:flight?reuseFlightRegion(a,b):null}};
}
export function restorePrefix(input,registry){
    assertStaticOnly(input);
    const t=input.task,task={taskId:VERSION,target:t.targetFunctionalEntities,inventory:t.inventory,workspace:t.workspace,
        maximumVisits:Math.min(40,t.targetFunctionalEntities+BUDGET.extraVisits),maximumVisitsPerEntity:BUDGET.maximumVisitsPerEntity,allowReuse:true};
    assert(input.visits.length<task.maximumVisits,'prefix exceeds visit scope');
    let state=initialReuseState();
    for(let i=0;i<input.visits.length;i++){
        const v=input.visits[i],p=input.placed.find(e=>e.id===v.entityId);assert(p,'missing entity');
        const e={instanceId:p.id,modelName:p.modelName,col:p.col,row:p.row,layer:p.layer,rotation:p.rotationQuarter*Math.PI/2};
        const matches=registry.modes.filter(m=>m.modelName===e.modelName&&rotationIndex(m.rotation)===p.rotationQuarter
            &&m.inputTravelDir===v.inputDir&&(m.terminal?null:m.outputDir)===v.outputDir&&Boolean(m.terminal)===v.terminal)
            .map(m=>posedNode({...e,rotation:m.rotation},m)).filter(n=>near(n.input,v.input)&&near(n.output,v.output));
        assert(matches.length,'source channel not in frozen registry');
        const r=appendReuseVisit(state,matches[0],task,{flight:i>0&&input.transitions[i-1].requireAirborneThenReceiverContact});
        assert(r.state,r.rejection);state=r.state;
    }
    assert.equal(uniqueEntities(state.nodes).length,input.placed.length);
    return{state,task};
}
export function selectActions(state,task,registry,seed=BUDGET.seed){
    const unique=new Map();
    for(const s of expandReuseState(state,task,registry)){
        const key=stateKey(s);if(!unique.has(key))unique.set(key,s);
    }
    const groups=new Map();
    for(const s of unique.values()){
        const n=s.nodes.at(-1),k=s.operations.at(-1).kind+':'+n.entity.modelName;
        if(!groups.has(k))groups.set(k,[]);groups.get(k).push(s);
    }
    const keys=[...groups.keys()].sort((a,b)=>Number(b.startsWith('reuse'))-Number(a.startsWith('reuse'))||sha(seed+a).localeCompare(sha(seed+b)));
    for(const xs of groups.values())xs.sort((a,b)=>sha(seed+stateKey(a)).localeCompare(sha(seed+stateKey(b))));
    const selected=[];
    for(let i=0;selected.length<BUDGET.actionsPerPrefix&&keys.some(k=>groups.get(k)[i]);i++)for(const k of keys){
        if(groups.get(k)[i]&&selected.length<BUDGET.actionsPerPrefix)selected.push(groups.get(k)[i]);
    }
    return{selected,legalRegisteredActions:unique.size,enumeratedActionKeys:[...unique.values()].map(actionKey).sort(),allGeometricActionsEnumerated:false};
}
export function completeAction(initial,task,registry,{seed=BUDGET.seed,expandedStates=BUDGET.expandedStatesPerAction,slots=BUDGET.physicsSlotsPerAction}={}){
    const stack=[initial],seen=new Set(),completed=new Map();let expanded=0,generated=0;
    while(stack.length&&expanded<expandedStates){
        const s=stack.pop(),key=stateKey(s);if(seen.has(key))continue;seen.add(key);expanded++;
        if(s.nodes.at(-1).mode.terminal){completed.set(key,s);continue;}
        const children=expandReuseState(s,task,registry);generated+=children.length;
        children.sort((a,b)=>sha(seed+stateKey(b)).localeCompare(sha(seed+stateKey(a))));
        for(const child of children)if(!seen.has(stateKey(child)))stack.push(child);
    }
    const ordered=[...completed].sort(([a],[b])=>sha(seed+a).localeCompare(sha(seed+b)));
    return{states:ordered.slice(0,slots).map(([,s])=>s),diagnostics:{expanded,generated,completeFound:completed.size,selected:Math.min(slots,completed.size),
        expansionAllowance:expandedStates,physicsAllowance:slots,budgetExhausted:stack.length>0,searchExhausted:stack.length===0,
        allCompletionsEnumerated:stack.length===0,noCompletionIsNotInfeasibility:true}};
}
export function materializeCompletion(s,task,input,args,runtime){
    const features=reuseFeatures(s),entry=features.reusedEntities?materializeReuseState(s,task,args,runtime.profile,{motifHash:'controlled-prefix'}):
        materializeProgressive(s,{...task,descents:s.flights.length},args,runtime.profile,{arm:VERSION});
    // Keep each already-declared prefix flight observation window exactly as it was.
    for(let i=0;i<input.transitions.length;i++)Object.assign(entry.row.static.transitions[i],structuredClone(input.transitions[i]));
    const normalized=staticTrainingInput(entry.row.static,runtime,entry.row.candidateId).static;
    assertStaticOnly(normalized);return{static:normalized,features};
}
