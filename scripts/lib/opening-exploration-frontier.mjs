import assert from 'node:assert/strict';
import {sha} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {functionalCount} from '../../algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs';

// Preserve all second-piece options. Opening choice is stratified and seeded;
// scores only select among later prefixes. No future route/physical label enters.
export function openingExplorationFrontier(beam,seed){
    assert(Number.isInteger(beam)&&beam>0);let forceOpening=false,openingAttempts=0;
    const expandedByCount={};
    const order=(a,b)=>b.priority-a.priority||a.key.localeCompare(b.key);
    function retain(nodes){
        const groups=new Map();for(const node of nodes){const n=functionalCount(node.state);
            if(!groups.has(n))groups.set(n,[]);groups.get(n).push(node);}
        return [...groups.entries()].sort(([a],[b])=>b-a).flatMap(([n,rows])=>
            n===2?[...rows].sort(order):[...rows].sort(order).slice(0,beam));
    }
    function take(nodes){
        assert(nodes.length);let selected;
        const openings=nodes.filter(node=>functionalCount(node.state)===2);
        const maximum=Math.max(...nodes.map(node=>functionalCount(node.state)));
        if(openings.length&&(forceOpening||maximum===2)){
            const groups=new Map();for(const node of openings){const group=node.openingGroup??'all';
                if(!groups.has(group))groups.set(group,[]);groups.get(group).push(node);}
            const salt=seed+':opening:'+openingAttempts++;
            const group=[...groups].sort(([a],[b])=>sha(salt+':group:'+a).localeCompare(sha(salt+':group:'+b)))[0][1];
            selected=[...group].sort((a,b)=>sha(salt+':member:'+a.key).localeCompare(sha(salt+':member:'+b.key)))[0];
            forceOpening=false;
        }else selected=nodes.filter(node=>functionalCount(node.state)===maximum).sort(order)[0];
        const n=functionalCount(selected.state);expandedByCount[n]=(expandedByCount[n]??0)+1;
        return nodes.splice(nodes.indexOf(selected),1)[0];
    }
    return {retain,take,beginOpeningProbe(){forceOpening=true;},summary(nodes){return {
        beamForLaterCounts:beam,unprunedOpeningOptions:nodes.filter(node=>functionalCount(node.state)===2).length,
        openingAttempts,expandedByCount:{...expandedByCount},openingScoresUsedForSelection:false};}};
}
