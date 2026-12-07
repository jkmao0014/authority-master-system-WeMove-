// Every round expands partial tracks and ranks siblings. Raw scores never compare different parents.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {rotationIndex,absoluteWalkKey} from './diverse-channel-registry.mjs';
import {uniqueEntities,reuseFlightRegion} from './multilevel-channel-reuse.mjs';
import {expandReserved} from './layer-gap-prefix-v5.mjs';
import {decisionAction} from './controlled-prefix-v1.mjs';
export const SPEC=Object.freeze({version:'stepwise-prefix-search-v1',methods:['gnn','mlp','rule','random'],seed:20261110,
    maximumPops:128,beamWidth:4,maximumActionsPerParent:24,maximumCompletions:4,maximumPhysicsPerTrial:4,
    maximumTasks:6,maximumTrials:24,maximumPhysicsRuns:96,
    selection:'sibling score order; round-robin parent quotas; terminal MK not scored; visit up to128 partial states then retain4 completed walks by outcome-blind seeded hash',
    comparison:'same allowed caps, actual expansions/physics may differ; no global-optimum or infeasibility claim'});
const MODELS=['1.glb',...Array.from({length:10},(_,i)=>(i+2)+'.glb'),'MK.glb'];
const round=v=>v===null?v:Array.isArray(v)?v.map(round):typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,round(x)])):typeof v==='number'?Math.round(v*1e8)/1e8:v;
export const walkKey=s=>sha(absoluteWalkKey(s.nodes));
export function stateInput(state,root){
    const placed=uniqueEntities(state.nodes).map(e=>({id:e.instanceId,modelName:e.modelName,col:e.col,row:e.row,layer:e.layer,rotationQuarter:rotationIndex(e.rotation)}));
    const cells=new Set(placed.map(e=>[e.col,e.row,e.layer].join(','))),supports=[];
    for(const e of placed)for(let layer=0;layer<e.layer;layer++){
        const key=[e.col,e.row,layer].join(',');if(cells.has(key))continue;cells.add(key);
        supports.push({id:'s'+key,modelName:'1.glb',col:e.col,row:e.row,layer,rotationQuarter:0});}
    supports.sort((a,b)=>a.col-b.col||a.row-b.row||a.layer-b.layer);
    const remainingInventory=Object.fromEntries(MODELS.map(m=>[m,(root.task.inventory[m]??0)-[...placed,...supports].filter(e=>e.modelName===m).length]));
    assert(Object.values(remainingInventory).every(n=>n>=0));
    const visits=state.nodes.map(n=>({entityId:n.entity.instanceId,modelName:n.entity.modelName,input:n.input,output:n.output,
        inputDir:n.mode.inputTravelDir,outputDir:n.mode.outputDir??null,terminal:Boolean(n.mode.terminal)}));
    const transitions=state.nodes.slice(1).map((b,j)=>j<root.transitions.length?structuredClone(root.transitions[j]):
        ({type:state.flights.some(f=>f.toIndex===j+1)?'registered-passive-flight':'measured-port-contact',
            requireAirborneThenReceiverContact:state.flights.some(f=>f.toIndex===j+1),
            flightRegion:state.flights.some(f=>f.toIndex===j+1)?reuseFlightRegion(state.nodes[j],b):null}));
    return round({task:root.task,placed,supports,visits,transitions,remainingInventory,remainingFunctionalEntities:root.task.targetFunctionalEntities-placed.length});
}
export function rankSiblings(rows,scores){
    assert.equal(rows.length,scores.length);assert(scores.every(Number.isFinite));
    return rows.map((r,i)=>({...r,score:scores[i]})).sort((a,b)=>b.score-a.score||a.tie.localeCompare(b.tie));
}
export function quotaBeam(parents,width=SPEC.beamWidth){
    const selected=[],seen=new Set();
    for(let rank=0;selected.length<width&&parents.some(p=>p.children[rank]);rank++)for(const p of parents){
        const c=p.children[rank];if(c&&!seen.has(c.key)&&selected.length<width){selected.push(c.state);seen.add(c.key);}}
    return selected;
}
export async function stepSearch(initial,task,registry,root,score,admit,{spec=SPEC,signal}={}){
    assert.equal(stable(stateInput(initial,root)),stable(round(root)),'root wire-state mismatch');
    let frontier=[initial],pops=0,generated=0,scored=0,rounds=0,actionCandidatesDropped=0;const seen=new Set(),completed=new Map(),completions=[],trace=[];
    while(frontier.length&&pops<spec.maximumPops){
        if(signal?.aborted)throw Error('search cancelled');
        frontier.sort((a,b)=>sha(spec.seed+walkKey(a)).localeCompare(sha(spec.seed+walkKey(b))));
        const parents=[];
        for(const parent of frontier){
            if(pops>=spec.maximumPops)break;const key=walkKey(parent);if(seen.has(key))continue;seen.add(key);pops++;
            const children=expandReserved(parent,task,registry),unique=new Map();generated+=children.length;
            for(const child of children){const ck=walkKey(child);if(!unique.has(ck))unique.set(ck,child);}
            const ordered=[...unique].map(([key,state])=>({key,state,tie:sha(spec.seed+key)})).sort((a,b)=>a.tie.localeCompare(b.tie));
            const nonterminal=[];
            for(const c of ordered){
                if(c.state.nodes.at(-1).mode.terminal){
                    completed.set(c.key,c.state);
                }else if(nonterminal.length<spec.maximumActionsPerParent)nonterminal.push({...c,action:decisionAction(c.state)});
            }
            const legalNonterminalActions=ordered.filter(c=>!c.state.nodes.at(-1).mode.terminal).length;
            actionCandidatesDropped+=legalNonterminalActions-nonterminal.length;
            parents.push({key,state:parent,children:nonterminal,legalNonterminalActions});
        }
        if(!parents.length)break;
        const request={parents:parents.map(p=>({key:p.key,state:stateInput(p.state,root),legalNonterminalActions:p.legalNonterminalActions,actions:p.children.map(c=>({key:c.key,action:round(c.action),tie:c.tie}))}))};
        const reply=await score(request);assert.equal(reply.scores.length,parents.length);
        for(let i=0;i<parents.length;i++)parents[i].children=rankSiblings(parents[i].children,reply.scores[i]);
        scored+=parents.reduce((n,p)=>n+p.children.length,0);frontier=quotaBeam(parents,spec.beamWidth);rounds++;
        trace.push({round:rounds,request,reply,selected:frontier.map(walkKey),pops});
    }
    const order=[...completed].sort(([a],[b])=>sha(spec.seed+a).localeCompare(sha(spec.seed+b)));
    for(const[key,state]of order){if(completions.length>=spec.maximumCompletions)break;const admitted=await admit(state);if(admitted)completions.push({...admitted,walkKey:key});}
    return{completions,trace,counts:{pops,generated,scored,rounds,completeFound:completed.size,actionCandidatesDropped},stop:pops>=spec.maximumPops?'expansion-cap':'frontier-exhausted',
        allRoutesEnumerated:false,noCompletionIsNotInfeasibility:true};
}
