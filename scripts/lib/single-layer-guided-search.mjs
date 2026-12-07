// Matched single-layer planning: both checkpoints see exactly the same original surface primitives and limits.
import assert from 'node:assert/strict';
import {surfaceModes,surfaceProposals} from './single-layer-long-sampler.mjs';
import {validatePose3dInput,nativeKit,seedPortfolio,candidateStock,finishWebCandidate,LIMITS} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {pointWorld,worldPort,certifyLayoutPath} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {createGravityPolicy} from '../../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {createSearchSession} from '../../algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs';
import {createFunctionalFrontier,selectFunctionalCandidates} from '../../algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs';
import {advanceFairRoots} from './gnn-fair-root-search.mjs';
import {sha,stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
export const VERSION='single-layer-matched-ground-search-v1';
export function appendGround(state,proposal,area,policy){
    const entities=proposal.alreadyPlaced?[...state.entities]:[...state.entities,proposal.entity],visits=[...state.visits,proposal.visit];
    if(entities.length>16||new Set(entities.map(e=>e.center_mm.join(','))).size!==entities.length)return null;
    if(entities.some(({center_mm:[x,y,z]})=>z!==24||x<24||x>area.cols*48-24||y>-24||y<-area.rows*48+24))return null;
    const used={};for(const entity of entities)used[entity.model]=(used[entity.model]??0)+1;
    if(Object.entries(used).some(([m,n])=>n>(state.inventory[m]??0)))return null;
    if(!policy.joint(entities,state.visits.at(-1),proposal.visit).passed)return null;
    const first=visits[0],start=worldPort(entities.find(e=>e.id===first.id),first.input);
    const path=[start.position_mm.map((x,i)=>x+start.normal[i]*-12.8)];
    for(const visit of visits)path.push(...visit.witness.map(point=>pointWorld(entities.find(e=>e.id===visit.id),point)));
    // Ground-only specialization: one complete identical .2mm raw-mesh clearance proof replaces
    // duplicate proofs in the generic bearing routine. No support variants exist at z24.
    const proof=certifyLayoutPath(entities,path,{step:.2});if(!proof.passed)return null;
    const alreadyVisited=state.visits.some(v=>v.id===proposal.entity.id);
    return {passed:true,state:{...state,entities,visits},modeId:proposal.modeId,
        action:{kind:alreadyVisited?'reuse-visited-entity':proposal.alreadyPlaced?'visit-preplaced-entity':'place-with-bearing-prerequisites',
            newEntities:entities.filter(e=>!state.entities.some(old=>old.id===e.id)),visit:proposal.visit},
        evidence:{method:'single-ground-full-clearance-proof',partialPathLowerBound_mm:proof.continuousLowerBound_mm}};
}
export function groundSearchContext(raw){
    const input=validatePose3dInput({...raw,minimumLayers:1,maxLayers:1}),modes=surfaceModes(),kit=nativeKit({...raw,minimumLayers:1,maxLayers:1}),policy=createGravityPolicy();
    const area={cols:input.cols,rows:input.rows,maxLayers:1};
    const portfolio=seedPortfolio({...raw,minimumLayers:1,maxLayers:1},1,modes),appendCache=new Map(),finishCache=new Map();
    const key=state=>sha(stable(state));
    return {input,modes,kit,policy,area,portfolio,
        append(state,proposal){const id=key(state)+':'+proposal.modeId;if(appendCache.has(id))return appendCache.get(id);
            const child=appendGround(state,proposal,area,policy);if(appendCache.size>=8000)appendCache.clear();appendCache.set(id,child);return child;},
        finish(state){const id=key(state);if(finishCache.has(id))return finishCache.get(id);
            const candidate=finishWebCandidate(state,kit,area,policy);if(finishCache.size>=8000)finishCache.clear();finishCache.set(id,candidate);return candidate;}};
}
export async function searchGroundGuided(raw,{score,context=groundSearchContext(raw),progress=()=>{}}){
    const {input,modes,kit,area,portfolio}=context,sessions=[];
    for(const [index,root] of portfolio.roots.entries()){
        const seed={...root,index,layers:1};
        const dependencies={frontierPolicy:createFunctionalFrontier(input.beamWidth),selectModes:proposals=>proposals,
            align:state=>surfaceProposals(state,area,modes),append:(state,proposal)=>{const result=context.append(state,proposal);return result?[result]:[];},
            finish:state=>context.finish(state)};
        const session=createSearchSession(seed.state,kit,modes,{arm:'gnn',score,
            budget:{...LIMITS,expansions:input.budget,beam:input.beamWidth,candidateLimit:6},dependencies});
        sessions.push({seed,session});
    }
    const allocation=await advanceFairRoots(sessions,input.budget,progress),completed=new Map(),counts=[];
    for(const row of sessions){const result=await row.session.result();counts.push({root:row.seed.modeId,...result.counts});
        for(const candidate of result.candidates)if(!completed.has(candidate.key))completed.set(candidate.key,{...candidate,...candidateStock(candidate.candidate)});}
    const selected=selectFunctionalCandidates([...completed.values()],6);
    assert(allocation.expanded<=raw.budget);
    return {entries:selected,diagnostics:{version:VERSION,fromEmptyScene:true,teacherSeedsUsed:false,trainingExamplesUsedForPlanning:false,
        requestedBudget:input.budget,expanded:allocation.expanded,beamPerFunctionalCount:input.beamWidth,rootModes:portfolio.roots.map(root=>root.modeId),
        allSurfaceModes:modes.length,rootCount:sessions.length,candidateCap:6,completedCandidates:completed.size,
        retainedFunctionalCounts:selected.map(candidate=>candidate.functionalEntities),perRoot:counts,allocation}};
}
