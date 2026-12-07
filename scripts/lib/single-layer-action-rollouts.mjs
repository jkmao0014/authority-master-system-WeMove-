// Counterfactuals hold the complete placed prefix and first chosen action fixed.
// Only current stock, original channel modes and seeded future search are visible here.
import assert from 'node:assert/strict';
import {surfaceModes,surfaceProposals,randomSource,pathFamily} from './single-layer-long-sampler.mjs';
import {appendForwardVariants} from '../../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {validatePose3dInput,nativeKit,finishWebCandidate,candidateStock} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {createGravityPolicy} from '../../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {staticRoute,curriculum} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {sha,stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
export const VERSION='single-layer-fixed-action-rollouts-v1';
export function prefixState(plan,depth,inventory){
    assert(Number.isInteger(depth)&&depth>=1&&depth<plan.visits.length);
    const visits=structuredClone(plan.visits.slice(0,depth)),ids=new Set(visits.map(v=>v.id));
    return {inventory:{...inventory},entities:structuredClone(plan.entities.filter(e=>ids.has(e.id))),visits};
}
export function canonicalState(state){
    const input=staticRoute({plan:{entities:state.entities,visits:state.visits}},state.inventory);
    input.task.maxLayers=1;return input;
}
export function fixedPrefix(plan,state){
    assert.equal(stable(plan.visits.slice(0,state.visits.length)),stable(state.visits),'Prefix visit history was changed');
    for(const entity of state.entities)assert.equal(stable(plan.entities.find(e=>e.id===entity.id)),stable(entity),'Placed prefix body was changed');
}
export function actionRecord(before,after){
    const input=canonicalState(after),step=curriculum(input).steps.at(-1),state=canonicalState(before);
    assert(step);assert.equal(step.stateKey,sha(stable(state)));
    return {...step,geometryStateKey:physicalKey(state),geometryActionKey:physicalKey(input)};
}
export function createActionRollouts(raw,{samplingWeights={}}={}){
    const single={...raw,minimumLayers:1,maxLayers:1},input=validatePose3dInput(single),kit=nativeKit(single);
    const inventory=input.nativeInventory,area={cols:input.cols,rows:input.rows,maxLayers:1},modes=surfaceModes(),policy=createGravityPolicy();
    function finish(state){
        const candidate=finishWebCandidate(state,kit,area,policy);if(!candidate)return null;
        fixedPrefix(candidate.plan,state);
        const counts=candidateStock(candidate);assert(counts.totalEntities<=16&&counts.supportEntities===0);
        assert(candidate.plan.entities.every(e=>e.center_mm[2]===24));
        candidate.scheme.name='单层动作对照 · '+counts.totalEntities+'块';
        candidate.scheme.description='固定已搭前缀与指定下一步，后续由相同预算的独立搜索产生；原始几何与物理参数不变。';
        return {candidate,counts,physicalKey:physicalKey(staticRoute(candidate,inventory)),familyKey:pathFamily(candidate.plan,inventory)};
    }
    function append(state,proposal){
        if(!policy.joint([...state.entities,...(proposal.alreadyPlaced?[]:[proposal.entity])],state.visits.at(-1),proposal.visit).passed)return null;
        return appendForwardVariants(state,proposal,modes,{maximumVariants:1,maximumSupportPops:1})[0]??null;
    }
    function order(proposals,state,random){
        const groups=new Map();for(const p of proposals){const key=p.entity.model+':'+p.alreadyPlaced;groups.set(key,(groups.get(key)??0)+1);}
        return proposals.map(proposal=>{
            const m=proposal.entity.model,phase=state.visits.length<3?'early':'late';
            const remaining=inventory[m]-state.entities.filter(e=>e.model===m).length;
            const guide=['straight','quarter-arc'].includes(proposal.visit.kind)?1:.15;
            const weight=guide*Math.max(.01,samplingWeights[m+':'+proposal.visit.kind+':'+phase]??1)
                *(proposal.alreadyPlaced ? .25 : Math.max(1,remaining))/groups.get(m+':'+proposal.alreadyPlaced);
            return {proposal,priority:-Math.log(Math.max(Number.MIN_VALUE,random()))/weight};
        }).sort((a,b)=>a.priority-b.priority||a.proposal.modeId.localeCompare(b.proposal.modeId)).map(row=>row.proposal);
    }
    function longCompletion(fixedChild,{seed,desiredBodies=12,maximumAttempts=128,maximumVisits=32}={}){
        assert(desiredBodies>=2&&desiredBodies<=15);const random=randomSource(seed);
        const stack=[{state:fixedChild,choices:null,index:0,finished:false}];let attempts=0,best=null;
        while(stack.length&&attempts<maximumAttempts){
            const frame=stack.at(-1),state=frame.state;
            if(!frame.finished){
                frame.finished=true;const completed=finish(state);
                if(completed){
                    fixedPrefix(completed.candidate.plan,fixedChild);
                    if(!best||completed.counts.functionalEntities>best.counts.functionalEntities)best=completed;
                    if(completed.counts.functionalEntities>=desiredBodies)return {...completed,attempts,desiredBodies,targetReached:true};
                }
            }
            if(state.visits.length>=maximumVisits){stack.pop();continue;}
            frame.choices??=order(surfaceProposals(state,area,modes),state,random);
            if(frame.index>=frame.choices.length){stack.pop();continue;}
            const proposal=frame.choices[frame.index++];attempts++;
            const next=append(state,proposal);if(!next)continue;
            stack.push({state:next.state,choices:null,index:0,finished:false});
        }
        return best?{...best,attempts,desiredBodies,targetReached:false,budgetFallback:true}
            :{candidate:null,attempts,desiredBodies,targetReached:false,reason:'bounded-search-no-completion-witness'};
    }
    return {inventory,area,modes,policy,proposals:state=>surfaceProposals(state,area,modes),append,finish,longCompletion,version:VERSION};
}
