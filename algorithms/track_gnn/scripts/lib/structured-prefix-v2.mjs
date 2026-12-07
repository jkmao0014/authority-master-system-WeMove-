// Versioned static admission. No historical or current physics outcomes consulted.
import {sha,stable} from './platform-simulation.mjs';
import {absoluteWalkKey} from './diverse-channel-registry.mjs';
import {expandReuseState} from './multilevel-channel-reuse.mjs';
import {actionKey} from './controlled-prefix-v1.mjs';
export const VERSION='structured-prefix-completion-v2';
export const BUDGET=Object.freeze({seed:20261103,prefixes:32,actionsPerPrefix:4,expandedStatesPerAction:256,physicsSlotsPerAction:4,
    maximumPhysicsRuns:512,extraVisits:4,maximumVisitsPerEntity:4,maximumPrefixProbes:96,maximumActionProbesPerPrefix:12,representativesPerGeometry:2});
export function geometryKey(s){
    const n=s.nodes.at(-1),a=s.nodes.at(-2),q=p=>p&&Object.fromEntries(['x','y','z'].map(k=>[k,Number((p[k]-a.output[k]).toFixed(7))]));
    return stable({operation:s.operations.at(-1).kind,position:[n.entity.col,n.entity.row,n.entity.layer],input:q(n.input),output:q(n.output),
        inputDir:n.mode.inputTravelDir,outputDir:n.mode.outputDir??null,flight:s.flights.some(f=>f.toIndex===s.nodes.length-1)});
}
export function structuredActions(state,task,registry,seed=BUDGET.seed){
    const groups=new Map(),seen=new Set();let legal=0;
    for(const s of expandReuseState(state,task,registry)){
        const key=absoluteWalkKey(s.nodes);if(seen.has(key))continue;seen.add(key);legal++;
        const geom=geometryKey(s);if(!groups.has(geom))groups.set(geom,[]);
        groups.get(geom).push({state:s,key:actionKey(s),priority:sha(seed+key)});
    }
    for(const xs of groups.values())xs.sort((a,b)=>a.priority.localeCompare(b.priority));
    const ordered=[...groups].map(([geometry,variants])=>({geometry,variants,priority:sha(seed+geometry)})).sort((a,b)=>
        Number(b.variants[0].state.operations.at(-1).kind==='reuse-existing-channel')-Number(a.variants[0].state.operations.at(-1).kind==='reuse-existing-channel')||a.priority.localeCompare(b.priority));
    const probes=[];
    // First cover different geometries; only then consider a second model with identical ports.
    for(let i=0;i<BUDGET.representativesPerGeometry;i++)for(const g of ordered)if(g.variants[i]&&probes.length<BUDGET.maximumActionProbesPerPrefix)
        probes.push({...g.variants[i],geometry:g.geometry});
    return{probes,legalRegisteredActions:legal,geometryGroups:groups.size,allGeometricActionsEnumerated:false};
}
export function completeCached(initial,task,registry,{seed=BUDGET.seed,expandedStates=BUDGET.expandedStatesPerAction,slots=BUDGET.physicsSlotsPerAction}={}){
    const pack=s=>({state:s,key:absoluteWalkKey(s.nodes)}),stack=[pack(initial)],seen=new Set(),completed=new Map();let expanded=0,generated=0;
    while(stack.length&&expanded<expandedStates){
        const{state:s,key}=stack.pop();if(seen.has(key))continue;seen.add(key);expanded++;
        if(s.nodes.at(-1).mode.terminal){completed.set(key,s);continue;}
        const children=expandReuseState(s,task,registry).map(pack);generated+=children.length;
        for(const c of children)c.priority=sha(seed+c.key);
        children.sort((a,b)=>b.priority.localeCompare(a.priority));
        for(const child of children)if(!seen.has(child.key))stack.push(child);
    }
    const ordered=[...completed].map(([key,state])=>({state,priority:sha(seed+key)})).sort((a,b)=>a.priority.localeCompare(b.priority));
    return{states:ordered.slice(0,slots).map(s=>s.state),diagnostics:{expanded,generated,completeFound:completed.size,selected:Math.min(slots,completed.size),
        expansionAllowance:expandedStates,physicsAllowance:slots,budgetExhausted:stack.length>0,searchExhausted:stack.length===0,
        allCompletionsEnumerated:stack.length===0,noCompletionIsNotInfeasibility:true}};
}
export function admitDistinct(rows,slots=BUDGET.physicsSlotsPerAction){
    const seen=new Set(),kept=[];
    for(const row of rows)if(row.materialized.length===slots&&!seen.has(row.geometry)){seen.add(row.geometry);kept.push(row);}
    return kept.slice(0,BUDGET.actionsPerPrefix);
}
