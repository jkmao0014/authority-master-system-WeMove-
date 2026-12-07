// Variable termination; stock, geometry and measured channels stay authoritative.
import assert from 'node:assert/strict';
import {expandReuseState,uniqueEntities,appendReuseVisit,initialReuseState} from './multilevel-channel-reuse.mjs';
import {sha} from './platform-simulation.mjs';

export function expandAutomaticCount(state,task,registry){
    if(state.nodes.at(-1)?.mode.terminal)return [];
    const used=uniqueEntities(state.nodes).length;
    const nonterminalModels=[...new Set(registry.modes.filter(m=>!m.terminal).map(m=>m.modelName))];
    const continuing=expandReuseState(state,task,registry,{allowedModels:nonterminalModels})
        .filter(s=>uniqueEntities(s.nodes).length<task.target);
    // Only the terminal probe has an exact target equal to this possible finish.
    // Continue expanding the same parent as well: finding MK never stops the search.
    const finishing=used<task.target?expandReuseState(state,{...task,target:used+1},registry,{allowedModels:['MK.glb']})
        .filter(s=>s.nodes.at(-1).mode.terminal):[];
    return [...continuing,...finishing];
}

export function lengthDiverseCompletions(rows,seed){
    const buckets=new Map();
    for(const row of rows){const n=uniqueEntities(row[1].nodes).length;if(!buckets.has(n))buckets.set(n,[]);buckets.get(n).push(row);}
    const counts=[...buckets.keys()].sort((a,b)=>a-b);
    const order=counts.length<2?counts:[counts[0],counts.at(-1),...counts.slice(1,-1).sort((a,b)=>sha(seed+':length:'+a).localeCompare(sha(seed+':length:'+b)))];
    for(const xs of buckets.values())xs.sort(([a],[b])=>sha(seed+a).localeCompare(sha(seed+b)));
    const result=[];
    for(let rank=0;result.length<rows.length;rank++)for(const n of order)if(buckets.get(n)[rank])result.push(buckets.get(n)[rank]);
    return result;
}

export function validateAutomaticCompletion(state,task){
    const entities=uniqueEntities(state.nodes),stock=Object.entries(task.inventory).reduce((n,[m,v])=>n+(m==='1.glb'?0:v),0);
    assert(entities.length>=2&&entities.length===task.target&&entities.length<=stock);
    assert(task.target<=task.workspace.cols*task.workspace.rows*task.workspace.layers);
    assert(state.nodes.at(-1).mode.terminal&&state.nodes.at(-1).entity.modelName==='MK.glb');
    assert(state.nodes.at(-1).entity.layer===0&&entities.filter(e=>e.modelName==='MK.glb').length===1);
    assert(Number.isInteger(task.maximumVisitsPerEntity)&&task.maximumVisitsPerEntity>=1&&task.maximumVisitsPerEntity<=4);
    assert(state.nodes.length<=task.maximumVisits&&task.maximumVisits<=4*(task.target-1)+1);
    let replay=initialReuseState();
    for(let i=0;i<state.nodes.length;i++){
        const flight=state.flights.some(f=>f.toIndex===i);
        const next=appendReuseVisit(replay,state.nodes[i],task,{flight});
        assert(next.state,next.rejection);replay=next.state;
    }
    return entities;
}
