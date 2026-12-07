import assert from 'node:assert/strict';
import {createSingleLayerSampler,surfaceProposals} from './single-layer-long-sampler.mjs';
import {groundSearchContext} from './single-layer-guided-search.mjs';
import {openingExplorationFrontier} from './opening-exploration-frontier.mjs';
import {createSearchSession} from '../../algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs';
import {candidateStock,LIMITS} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {selectFunctionalCandidates} from '../../algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs';
import {sha,stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
export const VERSION='single-layer-native-channel-openings-v2';
export function openingRootContext(raw){
    const context=groundSearchContext(raw),sampler=createSingleLayerSampler(raw),seen=new Set(),groups=new Map();
    // All channels face the same release direction. This removes global yaw
    // duplicates while retaining native body pose, local ports and witness.
    for(const root of sampler.roots){const entity=root.state.entities[0],visit=root.state.visits[0];
        const key=stable([entity.model,entity.r,visit.input,visit.output,visit.witness]);
        if(seen.has(key))continue;seen.add(key);
        const group=entity.model+':'+visit.kind;
        if(!groups.has(group))groups.set(group,[]);groups.get(group).push(root);}
    const salt=raw.seed+':native-opening-root-v2';
    const buckets=[...groups].sort(([a],[b])=>sha(salt+':group:'+a).localeCompare(sha(salt+':group:'+b)))
        .map(([group,rows])=>rows.sort((a,b)=>sha(salt+':'+a.modeId).localeCompare(sha(salt+':'+b.modeId))));
    const roots=[];for(let round=0;buckets.some(rows=>rows[round]);round++)for(const rows of buckets)if(rows[round])roots.push(rows[round]);
    return {...context,roots,modeMap:new Map(context.modes.map(mode=>[mode.id,mode])),rootAudit:{
        method:'All legal original surface modes with world input -Y; dedup keeps model, body pose, native ports and witness.',
        attempted:sampler.stats.rootAttempts,staticallyRejected:sampler.stats.rootRejected,retained:roots.length,
        fixedRootCapApplied:false,usesTrainingLayouts:false,usesPhysicalLabels:false}};
}
export async function searchOpeningAware(raw,{score,context=openingRootContext(raw),progress=()=>{}}){
    const {input,roots,modes,kit,area}=context,sessions=[];
    for(const root of roots){
        const frontier=openingExplorationFrontier(input.beamWidth,raw.seed+':'+root.modeId);
        const dependencies={frontierPolicy:frontier,selectModes:proposals=>proposals,
            align:state=>surfaceProposals(state,area,modes),
            append:(state,proposal)=>{const child=context.append(state,proposal);if(!child)return [];
                return [{...child,openingGroup:stable([proposal.entity.model,proposal.visit.kind,context.modeMap.get(proposal.modeId).onormal])}];},
            finish:state=>context.finish(state)};
        const session=createSearchSession(root.state,kit,modes,{arm:'gnn',score,
            budget:{...LIMITS,expansions:input.budget,beam:input.beamWidth,candidateLimit:6},dependencies});
        sessions.push({root,session,frontier});
    }
    let expanded=0;
    // Breadth at the first action, then bounded depth-oriented probes. Both
    // phases consume the SAME explicit node budget; enumeration isn't expansion.
    for(const row of sessions){if(expanded>=input.budget)break;await row.session.advance(1);expanded++;
        if(expanded%8===0)progress({phase:'opening-screen',expanded,budget:input.budget});}
    let rounds=0;
    while(expanded<input.budget&&sessions.some(row=>row.session.hasFrontier())){
        rounds++;
        for(const row of sessions){if(expanded>=input.budget)break;if(!row.session.hasFrontier())continue;
            row.frontier.beginOpeningProbe();const before=row.session.expanded();
            await row.session.advance(Math.min(16,input.budget-expanded));expanded+=row.session.expanded()-before;
            progress({phase:'depth-probe',expanded,budget:input.budget,rootModeId:row.root.modeId});}
    }
    const completed=new Map(),evidence=[];
    for(const row of sessions){const result=await row.session.result();
        evidence.push({rootModeId:row.root.modeId,rootState:row.root.state,...result});
        for(const candidate of result.candidates)if(!completed.has(candidate.key))completed.set(candidate.key,
            {...candidate,...candidateStock(candidate.candidate)});}
    const entries=selectFunctionalCandidates([...completed.values()],6);assert(expanded<=input.budget);
    return {entries,evidence,diagnostics:{version:VERSION,fromEmptyScene:true,teacherSeedsUsed:false,
        trainingExamplesUsedForPlanning:false,rootAudit:context.rootAudit,rootCount:roots.length,
        rootModes:roots.map(root=>root.modeId),expanded,requestedBudget:input.budget,continuationChunk:16,
        expandedRootCount:sessions.filter(row=>row.session.expanded()>0).length,
        deepProbedRootCount:sessions.filter(row=>row.session.expanded()>1).length,
        rootAllocation:sessions.map(row=>({modeId:row.root.modeId,expanded:row.session.expanded()})),
        allSurfaceModes:modes.length,candidateCap:6,completedCandidates:completed.size,
        candidateSelectionUnchanged:true,frontier:'All second-piece states retained; later beam per count, depth-first probes.',
        scope:'Single-layer development search. Finite budget and root probes do not exhaust all legal routes or guarantee success.'}};
}
