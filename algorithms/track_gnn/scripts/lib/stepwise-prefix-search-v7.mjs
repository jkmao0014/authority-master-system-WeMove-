// Every round expands partial tracks and ranks siblings. Raw scores never compare different parents.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {rotationIndex,absoluteWalkKey} from './diverse-channel-registry.mjs';
import {uniqueEntities,reuseFlightRegion} from './multilevel-channel-reuse.mjs';
import {expandReserved} from './layer-gap-prefix-v5.mjs';
import {decisionAction} from './controlled-prefix-v1.mjs';
import {geometryKey} from './structured-prefix-v2.mjs';
import {walkKey,stateInput,rankSiblings,quotaBeam} from './stepwise-prefix-search-v1.mjs';
export {walkKey,stateInput,rankSiblings,quotaBeam};
export const SPEC=Object.freeze({version:'stepwise-prefix-search-v7',methods:['gnn','gnn-guard-descent','gnn-paired-descent','rule-paired-descent'],seed:20261110,
    maximumPops:128,beamWidth:4,maximumActionsPerParent:24,maximumCompletions:4,maximumPhysicsPerTrial:4,
    maximumTasks:6,maximumTrials:24,maximumPhysicsRuns:96,maximumDeferredStates:3072,
    selection:'paired variants prioritize registered airborne receivers on the next lower body layer immediately after an internal channel drop; same-layer lower ports are not a completed descent; all variants inspect legal descent actions at overdue and internal-drop states with cached two-step geometry lookahead, max256 auxiliary expansions beyond128 popped states; base ignores guard, guard prunes proven two-step dead ends, guard-descent also prioritizes remaining downward actions; unknown never dead',
    comparison:'fixed v3 weights, original20/24-body start tasks and late controls; no reference suffix or physics outcome to search; development ablation, not independent acceptance',refreshEveryPops:16,descentFlatCells:4,maximumAuxiliaryExpansions:256});
export function diverseSiblings(rows,scores){
    const ordered=rankSiblings(rows,scores),groups=new Map();
    for(const row of ordered){if(!groups.has(row.geometry))groups.set(row.geometry,[]);groups.get(row.geometry).push(row);}
    const result=[];for(let i=0;result.length<ordered.length;i++)for(const group of groups.values())if(group[i])result.push(group[i]);
    return result;
}
export function resumeDeferred(deferred,seen,width){
    for(const k of deferred.keys())if(seen.has(k))deferred.delete(k);
    const rows=[...deferred.values()].sort((a,b)=>b.depth-a.depth||a.ordinal-b.ordinal||a.tie.localeCompare(b.tie));
    const selected=rows.slice(0,width);for(const r of selected)deferred.delete(r.key);return selected.map(r=>r.state);
}
export const baseMethod=method=>method.startsWith('rule')?'rule':'gnn';
export const policyFor=method=>method.endsWith('-paired-descent')?'guard-paired-descent':method.endsWith('-guard-descent')?'guard-descent':'base';
export function flatDistance(state){
    let result=0;for(let i=state.visits.length-1;i>=0;i--){const v=state.visits[i];if(!v.output||v.output.y<v.input.y-1e-5)break;
        result+=Math.hypot(v.output.x-v.input.x,v.output.z-v.input.z);}return result;
}
export function wantsDescent(state){
    const last=state.placed.find(e=>e.id===state.visits.at(-1).entityId);
    return last.layer>0&&(flatDistance(state)>=SPEC.descentFlatCells-1e-7||state.remainingFunctionalEntities<=2*last.layer+2);
}
export function isDescending(state,action){return Boolean(action.visit.output&&action.visit.output.y<state.visits.at(-1).output.y-1e-5);}
export function internalDrop(state){const v=state.visits.at(-1);return Boolean(v.output&&v.input.y>v.output.y+1e-5);}
export function lowerReceiver(state,action){const last=state.placed.find(e=>e.id===state.visits.at(-1).entityId);return action.transition.requireAirborneThenReceiverContact&&action.entity.layer<last.layer;}
export function policySiblings(rows,scores,state,policy){
    const ordered=diverseSiblings(rows,scores).filter(r=>!policy.startsWith('guard')||r.guard!=='dead');
    if(policy==='guard-paired-descent'&&internalDrop(state))return ordered.filter(r=>lowerReceiver(state,r.action)).concat(ordered.filter(r=>!lowerReceiver(state,r.action)));
    return policy.endsWith('descent')&&wantsDescent(state)?ordered.filter(r=>isDescending(state,r.action)).concat(ordered.filter(r=>!isDescending(state,r.action))):ordered;
}
export function takeShallow(deferred,seen){
    for(const k of deferred.keys())if(seen.has(k))deferred.delete(k);
    const r=[...deferred.values()].sort((a,b)=>a.depth-b.depth||a.ordinal-b.ordinal||a.tie.localeCompare(b.tie))[0];
    if(r)deferred.delete(r.key);return r??null;
}
export function createInspector(task,registry,root,spec=SPEC,rawExpand=expandReserved){
    const cache=new Map(),guards=new Map();
    const proof=s=>({visits:s.nodes.map(n=>({entity:n.entity,modeId:n.mode.id})),flightToIndices:s.flights.map(f=>f.toIndex)});let auxiliary=0,mainFresh=0,hits=0;
    function expand(state,kind='main'){
        const k=walkKey(state);if(cache.has(k)){hits++;return cache.get(k);}
        if(kind==='auxiliary'&&auxiliary>=spec.maximumAuxiliaryExpansions)return null;
        const rows=rawExpand(state,task,registry);cache.set(k,rows);if(kind==='auxiliary')auxiliary++;else mainFresh++;return rows;
    }
    function inspect(state){
        const k=walkKey(state);if(guards.has(k))return guards.get(k).status;
        const probes=[],next=expand(state,'auxiliary');let status='dead',terminalWitness=null;
        probes.push({key:k,state:stateInput(state,root),proof:proof(state),children:next===null?null:next.map(walkKey)});
        if(next===null)status='unknown';
        else if(next.some(n=>n.nodes.at(-1).mode.terminal)){status='live';terminalWitness=walkKey(next.find(n=>n.nodes.at(-1).mode.terminal));}
        else for(const n of next){
            const more=expand(n,'auxiliary');probes.push({key:walkKey(n),state:stateInput(n,root),proof:proof(n),children:more===null?null:more.map(walkKey)});
            if(more===null)status='unknown';else if(more.length){status='live';break;}
        }
        guards.set(k,{key:k,status,probes,terminalWitness});return status;
    }
    return {expand,inspect,records:()=>[...guards.values()],counts:()=>({auxiliaryExpansions:auxiliary,mainFreshExpansions:mainFresh,expansionCacheHits:hits,guardedActions:guards.size})};
}
export async function stepSearch(initial,task,registry,root,score,admit,{spec=SPEC,signal,expand=expandReserved,policy='base'}={}){
    assert.equal(stable(stateInput(initial,root)),stable(root),'root wire-state mismatch');
    let frontier=[initial],pops=0,generated=0,scored=0,rounds=0,actionCandidatesDropped=0,resumptions=0,deferredDropped=0,refreshes=0,nextRefresh=spec.refreshEveryPops;
    const seen=new Set(),completed=new Map(),completions=[],trace=[],deferred=new Map(),inspector=createInspector(task,registry,root,spec,expand);
    while(frontier.length&&pops<spec.maximumPops){
        if(signal?.aborted)throw Error('search cancelled');
        frontier.sort((a,b)=>sha(spec.seed+walkKey(a)).localeCompare(sha(spec.seed+walkKey(b))));
        const parents=[];
        for(const parent of frontier){
            if(pops>=spec.maximumPops)break;const key=walkKey(parent);if(seen.has(key))continue;seen.add(key);deferred.delete(key);pops++;
            const children=inspector.expand(parent,'main'),unique=new Map();generated+=children.length;
            for(const child of children){const ck=walkKey(child);if(!unique.has(ck))unique.set(ck,child);}
            const ordered=[...unique].map(([key,state])=>({key,state,tie:sha(spec.seed+key)})).sort((a,b)=>a.tie.localeCompare(b.tie));
            const nonterminal=[];
            for(const c of ordered){
                if(c.state.nodes.at(-1).mode.terminal)completed.set(c.key,c.state);
                else if(nonterminal.length<spec.maximumActionsPerParent)nonterminal.push({...c,action:decisionAction(c.state),geometry:geometryKey(c.state)});
            }
            const legalNonterminalActions=ordered.filter(c=>!c.state.nodes.at(-1).mode.terminal).length;
            actionCandidatesDropped+=legalNonterminalActions-nonterminal.length;
            parents.push({key,state:parent,children:nonterminal,legalNonterminalActions});
        }
        if(!parents.length)break;
        for(const p of parents){const wire=stateInput(p.state,root);for(const c of p.children)c.guard=(wantsDescent(wire)||internalDrop(wire))&&isDescending(wire,c.action)?inspector.inspect(c.state):null;}
        const request={parents:parents.map(p=>({key:p.key,state:stateInput(p.state,root),legalNonterminalActions:p.legalNonterminalActions,
            actions:p.children.map(c=>({key:c.key,action:JSON.parse(JSON.stringify(c.action,(k,v)=>typeof v==='number'?Math.round(v*1e8)/1e8:v)),geometry:c.geometry,guard:c.guard,tie:c.tie}))}))};
        const reply=await score(request);assert.equal(reply.scores.length,parents.length);
        for(let i=0;i<parents.length;i++)parents[i].children=policySiblings(parents[i].children,reply.scores[i],request.parents[i].state,policy);
        scored+=request.parents.reduce((n,p)=>n+p.actions.length,0);
        const available=parents.map(p=>({...p,children:p.children.filter(c=>!seen.has(c.key))}));
        frontier=quotaBeam(available,spec.beamWidth);const active=new Set(frontier.map(walkKey));
        for(const p of available)for(let ordinal=0;ordinal<p.children.length;ordinal++){
            const c=p.children[ordinal];if(!active.has(c.key)&&!deferred.has(c.key)){
                if(deferred.size<spec.maximumDeferredStates)deferred.set(c.key,{...c,ordinal,depth:c.state.nodes.length});else deferredDropped++;
            }
        }
        for(const k of active)deferred.delete(k);
        let refreshed=null;
        if(policy==='fair'&&pops>=nextRefresh&&pops<spec.maximumPops){
            nextRefresh=(Math.floor(pops/spec.refreshEveryPops)+1)*spec.refreshEveryPops;
            if(frontier.length){const alternative=takeShallow(deferred,seen);
                if(alternative){
                    if(frontier.length>=spec.beamWidth){const evicted=frontier.pop(),ek=walkKey(evicted),parent=available.find(p=>p.children.some(c=>c.key===ek)),ordinal=parent.children.findIndex(c=>c.key===ek),c=parent.children[ordinal];
                        deferred.set(ek,{...c,ordinal,depth:c.state.nodes.length});}
                    frontier.push(alternative.state);refreshed=alternative.key;refreshes++;
                }
            }
        }
        let resumed=false;if(!frontier.length&&pops<spec.maximumPops){frontier=resumeDeferred(deferred,seen,spec.beamWidth);resumed=frontier.length>0;if(resumed)resumptions++;}
        rounds++;trace.push({round:rounds,request,reply,selected:frontier.map(walkKey),resumed,refreshed,deferred:deferred.size,pops});
    }
    const order=[...completed].sort(([a],[b])=>sha(spec.seed+a).localeCompare(sha(spec.seed+b)));
    for(const[key,state]of order){if(completions.length>=spec.maximumCompletions)break;const admitted=await admit(state);if(admitted)completions.push({...admitted,walkKey:key});}
    return{completions,trace,guards:inspector.records(),counts:{...inspector.counts(),pops,generated,scored,rounds,completeFound:completed.size,actionCandidatesDropped,resumptions,refreshes,deferredDropped,deferredRemaining:deferred.size},
        stop:pops>=spec.maximumPops?'expansion-cap':'frontier-exhausted',allRoutesEnumerated:false,noCompletionIsNotInfeasibility:true};
}
