import {sha} from './platform-simulation.mjs';
import {absoluteWalkKey,posedNode,rotationIndex} from './diverse-channel-registry.mjs';
import {expandReuseState as rawExpand,uniqueEntities,holeKey} from './multilevel-channel-reuse.mjs';
import {completeCached} from './structured-prefix-v2.mjs';

export const VERSION='late-layer-gap-prefix-v5';
export const BUDGET=Object.freeze({seed:20261105,prefixes:32,actionsPerPrefix:4,expandedStatesPerAction:384,
    genericExpansions:256,reuseExpansions:128,reuseBeamWidth:48,retainedPerArm:16,physicsSlotsPerAction:4,
    maximumPhysicsRuns:512,maximumPrefixProbes:64,maximumActionProbesPerPrefix:8,extraVisits:4,maximumVisitsPerEntity:4});
// Reserve the final unused functional slot for MK. A nonterminal final body
// can never reach the declared terminal without violating the exact body count.
export function expandReserved(state,task,registry){
    return rawExpand(state,task,registry).filter(s=>s.nodes.at(-1).mode.terminal||uniqueEntities(s.nodes).length<task.target);
}
function expandReuseState(state,task,registry){return expandReserved(state,task,registry);}
function completeReserved(initial,task,registry,{seed,expandedStates,slots}){
    const pack=state=>({state,key:absoluteWalkKey(state.nodes)}),stack=[pack(initial)],seen=new Set(),completed=new Map();let expanded=0,generated=0;
    while(stack.length&&expanded<expandedStates){const{state:s,key}=stack.pop();if(seen.has(key))continue;seen.add(key);expanded++;
        if(s.nodes.at(-1).mode.terminal){completed.set(key,s);continue;}
        const children=expandReserved(s,task,registry).map(pack);generated+=children.length;
        for(const c of children)c.rank=sha(seed+c.key);children.sort((a,b)=>b.rank.localeCompare(a.rank));
        for(const c of children)if(!seen.has(c.key))stack.push(c);
    }
    const ordered=[...completed].map(([key,state])=>({state,rank:sha(seed+key)})).sort((a,b)=>a.rank.localeCompare(b.rank));
    return{states:ordered.slice(0,slots).map(r=>r.state),diagnostics:{expanded,generated,completeFound:completed.size,selected:Math.min(slots,ordered.length),
        expansionAllowance:expandedStates,physicsAllowance:slots,budgetExhausted:stack.length>0,searchExhausted:!stack.length,
        allCompletionsEnumerated:!stack.length,noCompletionIsNotInfeasibility:true}};
}
export function futurePrefixReuse(state,prefix){
    const ids=new Set(uniqueEntities(prefix.nodes).map(e=>e.instanceId));
    return state.nodes.slice(prefix.nodes.length).filter(n=>ids.has(n.entity.instanceId)).length;
}
export function unusedTargets(prefix,registry){
    const used=new Set(prefix.nodes.map(holeKey)),seen=new Set(),out=[];
    for(const e of uniqueEntities(prefix.nodes))for(const m of registry.modes.filter(m=>!m.terminal&&m.modelName===e.modelName&&rotationIndex(m.rotation)===rotationIndex(e.rotation))){
        const n=posedNode(e,m),key=holeKey(n);if(used.has(key)||seen.has(key))continue;seen.add(key);out.push(n);}
    return out;
}
export function completeTowardReuse(initial,prefix,task,registry,{seed=BUDGET.seed,expandedStates=BUDGET.reuseExpansions,slots=BUDGET.retainedPerArm}={}){
    const targets=unusedTargets(prefix,registry),seen=new Set(),completed=new Map();let expanded=0,generated=0,pruned=0;
    function pack(state){const key=absoluteWalkKey(state.nodes),last=state.nodes.at(-1),reused=futurePrefixReuse(state,prefix)>0;
        const distance=last.output&&targets.length?Math.min(...targets.map(t=>Math.abs(t.input.x-last.output.x)+Math.abs(t.input.z-last.output.z)+2*Math.abs(t.input.y-last.output.y)
            +.15*Number(t.mode.inputTravelDir!==last.mode.outputDir))):100;
        const remaining=task.target-uniqueEntities(state.nodes).length;
        return{state,key,priority:reused?-1000+remaining*2+last.entity.layer*3+.01*state.nodes.length:distance+.05*remaining+.01*state.nodes.length,tie:sha(seed+key)};}
    let queue=targets.length?[pack(initial)]:[];
    while(queue.length&&expanded<expandedStates){
        queue.sort((a,b)=>a.priority-b.priority||a.tie.localeCompare(b.tie));const{state:s,key}=queue.shift();if(seen.has(key))continue;seen.add(key);expanded++;
        if(s.nodes.at(-1).mode.terminal){if(futurePrefixReuse(s,prefix)>0)completed.set(key,s);continue;}
        const children=expandReuseState(s,task,registry);generated+=children.length;
        for(const s of children){const p=pack(s);if(!seen.has(p.key))queue.push(p);}
        queue.sort((a,b)=>a.priority-b.priority||a.tie.localeCompare(b.tie));if(queue.length>BUDGET.reuseBeamWidth){pruned+=queue.length-BUDGET.reuseBeamWidth;queue.length=BUDGET.reuseBeamWidth;}
    }
    const rows=[...completed].map(([key,state])=>({state,rank:sha(seed+key)})).sort((a,b)=>a.rank.localeCompare(b.rank));
    return{states:rows.slice(0,slots).map(r=>r.state),diagnostics:{expanded,generated,completeFound:completed.size,beamPruned:pruned,targets:targets.length,retained:Math.min(slots,rows.length)}};
}
export function completeBalanced(initial,prefix,task,registry){
    const generic=completeReserved(initial,task,registry,{seed:BUDGET.seed,expandedStates:BUDGET.genericExpansions,slots:BUDGET.retainedPerArm});
    const reuse=completeTowardReuse(initial,prefix,task,registry);const seen=new Map();
    for(const s of [...generic.states,...reuse.states])seen.set(absoluteWalkKey(s.nodes),s);
    const states=[...seen].map(([key,state])=>({state,rank:sha(BUDGET.seed+key)})).sort((a,b)=>a.rank.localeCompare(b.rank)).map(r=>r.state);
    return{states,diagnostics:{expanded:generic.diagnostics.expanded+reuse.diagnostics.expanded,generated:generic.diagnostics.generated+reuse.diagnostics.generated,
        completeFound:generic.diagnostics.completeFound+reuse.diagnostics.completeFound,selected:Math.min(4,states.length),expansionAllowance:BUDGET.expandedStatesPerAction,
        physicsAllowance:4,budgetExhausted:true,searchExhausted:false,allCompletionsEnumerated:false,noCompletionIsNotInfeasibility:true,
        generic:generic.diagnostics,reuse:reuse.diagnostics}};
}
