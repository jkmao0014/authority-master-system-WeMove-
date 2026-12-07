// v7 sibling scoring and descent guards, with outcome-blind length-diverse completion retention.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {expandReserved} from './layer-gap-prefix-v5.mjs';
import {decisionAction} from './controlled-prefix-v1.mjs';
import {geometryKey} from './structured-prefix-v2.mjs';
import {SPEC,walkKey,stateInput,wantsDescent,internalDrop,isDescending,createInspector,policySiblings,quotaBeam,resumeDeferred,takeShallow} from './stepwise-prefix-search-v7.mjs';
export async function stepSearch(initial,task,registry,root,score,admit,{spec=SPEC,signal,expand=expandReserved,policy='base',orderCompletions=null}={}){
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
    const order=orderCompletions?orderCompletions([...completed],spec.seed):[...completed].sort(([a],[b])=>sha(spec.seed+a).localeCompare(sha(spec.seed+b)));
    assert.equal(order.length,completed.size);assert.equal(new Set(order.map(([k])=>k)).size,completed.size);assert(order.every(([k,s])=>completed.get(k)===s));
    for(const[key,state]of order){if(completions.length>=spec.maximumCompletions)break;const admitted=await admit(state);if(admitted)completions.push({...admitted,walkKey:key});}
    return{completions,trace,guards:inspector.records(),counts:{...inspector.counts(),pops,generated,scored,rounds,completeFound:completed.size,actionCandidatesDropped,resumptions,refreshes,deferredDropped,deferredRemaining:deferred.size},
        stop:pops>=spec.maximumPops?'expansion-cap':'frontier-exhausted',allRoutesEnumerated:false,noCompletionIsNotInfeasibility:true};
}
