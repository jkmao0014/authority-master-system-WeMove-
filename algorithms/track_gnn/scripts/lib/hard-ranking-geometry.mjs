// P54-AF: bounded geometry only, never observed outcome selection or physics execution.
import {supportedChannelModes} from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import {buildNonuniformPhysicalGraph} from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import {createHorizonContract,DIAGNOSTIC_PHYSICS} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import {developmentEntry,returnCandidate,dropCandidate,inventoryProfile} from './long-matched-geometry.mjs';
import {enumerateLongReturns,enumerateLongDrops} from './long-matched-programs.mjs';
import {extendedFacts} from './extended-scope-geometry.mjs';
import {rawGlobalVector,spatialWalkFingerprint} from './matched-time-geometry.mjs';
import {stable,fingerprint,componentsFor,factAliases,finite} from './extended-scope-data-protocol.mjs';
import {physicalLayoutSignature} from './multilayer-batch-candidates.mjs';
import {resourceFingerprint} from './matched-time-data-protocol.mjs';
export const VERSION='hard-ranking-matched-geometry-p54af-v1',SEED=20261024;
export const LIMITS=Object.freeze({perSlotGraphAttempts:512,candidatesPerPool:4,trainSlots:12,validationSlots:6,
    returnEnumeration:{upperLengths:[10,12,14,16,18,20],maximumExpanded:600000,maximumPaths:18000,maximumPerShape:48},
    dropEnumeration:{maximumDropPrograms:40000,maximumPerShape:48}});
export const need=(value,why)=>{if(!value)throw Error('P54AF-'+why);};
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],rotations=[0,Math.PI/2,Math.PI,-Math.PI/2],cmp=(a,b)=>a<b?-1:a>b?1:0,
    rank=value=>fingerprint([SEED,value]),permutations=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
const modeCache=new Map();
function topMode(model,from,to){const key=[model,from,to].join(':');if(!modeCache.has(key))modeCache.set(key,
    rotations.flatMap(rotation=>supportedChannelModes({modelName:model,rotation})).find(m=>m.entryLane==='top'&&m.inputTravelDir===from&&m.outputDir===to));return modeCache.get(key);}
export function wrapCandidate(candidate,extra={}){const{version,candidateId,...body}=candidate,
    saved=JSON.parse(JSON.stringify({...body,...extra,generationPurpose:'unlabelled-matched-geometry-coverage-only',trainingEligible:false,formalTrainingEligible:false}));
    return{version:VERSION,candidateId:'p54af-'+fingerprint(saved).slice(0,20),...saved};}
export function entryFor(candidate,args,role){
    const{version,candidateId,...body}=candidate;need(version===VERSION&&candidateId==='p54af-'+fingerprint(body).slice(0,20),'candidate-content-hash');
    const e=developmentEntry(candidate,args),contract=createHorizonContract(candidate,args.basinEvidence);
    e.row={...e.row,reservedRole:role,static:{...e.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...e.row.provenance,generatorVersion:VERSION,protocolVersion:VERSION,diagnosticOnly:true}};
    e.expectedGlobalRaw=rawGlobalVector(e.row.static);e.globalRaw=e.expectedGlobalRaw;e.facts=extendedFacts(e);
    e.spatialWalkFingerprint=spatialWalkFingerprint(e.row.static);e.contractSHA256=fingerprint(contract.semanticInput);
    e.dataPurpose='unlabelled-geometry-coverage-not-admitted-training';e.componentId=null;
    need(e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null&&e.row.label.executionError===null,'prelabel-only');
    return e;
}

// Three-cell contact windows may commute straight/left/right pieces while preserving the endpoint.
// Models, entity counts, start pose, reused entities and registered transfers remain fixed.
export function editRecipes(candidate){
    const nodes=candidate.walk.map(id=>candidate.graph.nodes.find(n=>n.channelId===id)),uses=new Map();
    for(const n of nodes)uses.set(n.instanceId,(uses.get(n.instanceId)??0)+1);
    const locked=new Set(nodes.slice(0,2).map(n=>n.instanceId));
    for(const t of [...(candidate.intermediateTransfers??[]),...(candidate.proposedFlight?[candidate.proposedFlight]:[])])
        for(const id of [t.from,t.to]){const n=candidate.graph.nodes.find(n=>n.channelId===id);if(n)locked.add(n.instanceId);}
    if(candidate.terminalTransfer?.type==='passive-flight')locked.add(nodes.at(-1).instanceId);
    const result=[];
    for(let index=2;index+2<nodes.length;index++){
        const window=nodes.slice(index,index+3),last=window[2],end={col:last.placement.col+dirs[last.mode.outputDir][0],row:last.placement.row+dirs[last.mode.outputDir][1],direction:last.mode.outputDir};
        if(window.some(n=>uses.get(n.instanceId)!==1||locked.has(n.instanceId)||n.mode.entryLane!=='top'||!['2.glb','4.glb','5.glb','6.glb','7.glb','8.glb'].includes(n.modelName))
                ||new Set(window.map(n=>n.placement.layer)).size!==1||window.slice(1).some((n,i)=>!candidate.graph.edges.some(e=>e.from===window[i].channelId&&e.to===n.channelId)))continue;
        for(const permutation of permutations.slice(1)){
            let col=window[0].placement.col,row=window[0].placement.row,direction=window[0].mode.inputTravelDir;const placements=[];
            for(const k of permutation){const n=window[k],delta=(n.mode.outputDir-n.mode.inputTravelDir+4)%4,to=(direction+delta)%4,m=topMode(n.modelName,direction,to);
                if(!m)break;placements.push({instanceId:n.instanceId,modelName:n.modelName,col,row,layer:n.placement.layer,rotation:m.rotation,from:direction,to});
                col+=dirs[to][0];row+=dirs[to][1];direction=to;}
            if(placements.length===3&&col===end.col&&row===end.row&&direction===end.direction)result.push({index,permutation,placements});
        }
    }
    return result.sort((a,b)=>cmp(rank([candidate.candidateId,a]),rank([candidate.candidateId,b])));
}
export function applyEdit(candidate,recipe,anchorId,args){
    const changed=new Map(recipe.placements.map(p=>[p.instanceId,p])),functional=candidate.graph.entities.filter(e=>e.modelName!=='1.glb').map(e=>{
        if(!changed.has(e.instanceId))return e;const{from,to,...placement}=changed.get(e.instanceId);return placement;});
    const supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row))
        .map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0}));
    const graph=buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory:candidate.graph.inventory,workspace:candidate.graph.workspace},args.evidence),
        old=candidate.walk.map(id=>candidate.graph.nodes.find(n=>n.channelId===id)),nodes=[...old];
    for(let j=0;j<3;j++){const p=recipe.placements[j];nodes[recipe.index+j]=graph.nodes.find(n=>n.instanceId===p.instanceId&&n.mode.entryLane==='top'&&n.mode.inputTravelDir===p.from&&n.mode.outputDir===p.to);}
    need(nodes.every(Boolean),'edited-channel-unavailable');
    return wrapCandidate(candidate,{graph,walk:nodes.map(n=>n.channelId),ancestry:{candidateId:anchorId,relationship:'same-input-spatial-contact-window-permutation'},
        recipe:{rootSeed:SEED,anchorCandidateId:anchorId,kind:'same-global-three-cell-window-permutations',edits:[...(candidate.recipe?.edits??[]),{index:recipe.index,permutation:recipe.permutation}]}});
}

const expectedRejection=error=>/^(P54AF-(edited-channel-unavailable|same-global-mismatch|old-or-duplicate-layout|unintended-alias|no-spatial-difference)$|P52-recipe:|P51-geometry:initial-release-pending$|P23-observer:|P25-observer:|P33-observer:|P51-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(String(error.message??error));
export function chooseQuartet(entries){
    const sorted=[...entries].sort((a,b)=>cmp(rank(a.facts.layoutHash),rank(b.facts.layoutHash))),unique=[...new Map(sorted.map(e=>[e.facts.layoutHash,e])).values()];
    if(unique.length<4||new Set(unique.map(e=>e.spatialWalkFingerprint)).size<2)return null;
    const result=[unique[0],unique.find(e=>e.spatialWalkFingerprint!==unique[0].spatialWalkFingerprint)];
    for(const e of unique)if(!result.includes(e)&&result.length<4)result.push(e);
    return result.sort((a,b)=>cmp(a.row.candidateId,b.row.candidateId));
}
export function generateTrainSlot(slot,parents,args,exclusion){
    const queue=parents.map(e=>({candidate:e.candidate,anchorId:e.row.candidateId})),known=new Set(queue.map(e=>physicalLayoutSignature(e.candidate))),valid=[],rejections=[];
    const allowed=exclusion.components.find(c=>c.componentId===slot.inheritedTrainComponentId);need(allowed,'anchor-component-missing');
    let attempts=0;
    for(let index=0;index<queue.length&&attempts<LIMITS.perSlotGraphAttempts&&!chooseQuartet(valid);index++){
        const source=queue[index];
        for(const recipe of editRecipes(source.candidate)){
            if(attempts>=LIMITS.perSlotGraphAttempts||chooseQuartet(valid))break;attempts++;
            try{
                const candidate=applyEdit(source.candidate,recipe,source.anchorId,args),e=entryFor(candidate,args,'train-new');
                need(stable(e.expectedGlobalRaw)===stable(exclusion.globalByAnchor.get(source.anchorId)),'same-global-mismatch');
                const aliases=factAliases(e.facts);need(!aliases.some(a=>exclusion.oldAliases.has(a)&&!allowed.aliases.includes(a)),'unintended-alias');
                const signature=physicalLayoutSignature(candidate);
                need(!known.has(signature)&&!exclusion.oldSignatures.has(signature)&&!exclusion.oldLayouts.has(e.facts.layoutHash),'old-or-duplicate-layout');
                need(!parents.some(p=>p.spatialWalkFingerprint===e.spatialWalkFingerprint),'no-spatial-difference');
                known.add(signature);e.slotId=slot.slotId;e.anchorCandidateId=source.anchorId;valid.push(e);queue.push({candidate,anchorId:source.anchorId});
            }catch(error){if(!expectedRejection(error))throw error;rejections.push({attempt:attempts,anchorCandidateId:source.anchorId,recipeSHA256:fingerprint(recipe),reason:String(error.message??error),physicalLabel:null});}
        }
    }
    return{slotId:slot.slotId,mechanism:slot.mechanism,role:'train-new',attempts,valid,selected:chooseQuartet(valid)??[],rejections,
        searchExhausted:attempts>=LIMITS.perSlotGraphAttempts?'graph-attempt-budget':'finite-window-neighbourhood-exhausted'};
}

export function enumerateFresh(){return{returns:enumerateLongReturns(LIMITS.returnEnumeration),drops:enumerateLongDrops(LIMITS.dropEnumeration)};}
export function generateFreshSlot(slot,args,exclusion,enumeration,allocatedAliases){
    const isDrop=slot.mechanism==='registered-drop-to-ground-receiver',groups=isDrop?enumeration.drops.groups:enumeration.returns.groups,
        profiles=Array.from({length:240},(_,i)=>i).sort((a,b)=>cmp(rank(['physical-stock',a]),rank(['physical-stock',b]))),
        rejections=[],valid=[],byGlobal=new Map();let attempts=0;let selected=[];
    const firstMode=topMode('4.glb',isDrop?0:3,isDrop?0:3),profile=profiles.find(index=>{
        const alias='resource:'+resourceFingerprint({inventory:inventoryProfile(index),workspace:{cols:18,rows:18,layers:2},startModel:'4.glb',startMode:firstMode.id});
        return !exclusion.oldAliases.has(alias)&&!allocatedAliases.has(alias);});
    if(profile===undefined)return{slotId:slot.slotId,mechanism:slot.mechanism,role:'validation-new',attempts,valid,selected,rejections,searchExhausted:'no-novel-physical-stock-profile'};
    outer:for(const[shape,programs]of groups){
        // Geometry is generated from scratch; no parent route is renamed as independent validation.
        const rootId='p54af-root-'+fingerprint({mechanism:slot.mechanism,canonicalProgramShape:shape}).slice(0,16);
        for(const currentProfile of [profile]){
            let profileBlocked=false;
            for(const program of programs){
                const swaps=isDrop?[0,1,2]:program.flatMap((p,i)=>i>1&&p.from!==p.to?[i]:[]).slice(0,3);
                for(const swap of swaps){
                    if(attempts>=LIMITS.perSlotGraphAttempts)break outer;attempts++;
                    try{
                        const base=isDrop?dropCandidate(program,swap,inventoryProfile(profile),rootId,args):returnCandidate(program,swap,slot.mechanism,inventoryProfile(profile),rootId,args),
                            candidate=wrapCandidate(base,{recipe:{...base.recipe,newRootSeed:SEED,kind:'fresh-registered-geometry-before-labels',profile}}),
                            e=entryFor(candidate,args,'validation-new'),aliases=factAliases(e.facts),signature=physicalLayoutSignature(candidate);
                        const resource='resource:'+e.facts.resourceHash;
                        if(exclusion.oldAliases.has(resource)||allocatedAliases.has(resource)){profileBlocked=true;throw Error('P54AF-unintended-alias');}
                        need(!aliases.some(a=>exclusion.oldAliases.has(a)||allocatedAliases.has(a)),'unintended-alias');
                        need(!exclusion.oldLayouts.has(e.facts.layoutHash)&&!exclusion.oldSignatures.has(signature)&&!valid.some(v=>v.facts.layoutHash===e.facts.layoutHash),'old-or-duplicate-layout');
                        e.slotId=slot.slotId;valid.push(e);const k=stable(e.expectedGlobalRaw);if(!byGlobal.has(k))byGlobal.set(k,[]);byGlobal.get(k).push(e);
                        selected=chooseQuartet(byGlobal.get(k))??[];if(selected.length)break outer;
                    }catch(error){if(!expectedRejection(error))throw error;rejections.push({attempt:attempts,shape,profile,recipeSHA256:fingerprint({program,swap}),reason:String(error.message??error),physicalLabel:null});}
                    if(profileBlocked)break;
                }
                if(profileBlocked)break;
            }
        }
    }
    return{slotId:slot.slotId,mechanism:slot.mechanism,role:'validation-new',attempts,valid,selected,rejections,
        searchExhausted:attempts>=LIMITS.perSlotGraphAttempts?'graph-attempt-budget':'finite-from-scratch-programs-exhausted'};
}

export function auditPool(entries,slot){
    need(entries.length===4&&new Set(entries.map(e=>e.row.candidateId)).size===4,'pool-four-unique');
    need(new Set(entries.map(e=>stable(e.expectedGlobalRaw))).size===1,'pool-global-parity');
    need(new Set(entries.map(e=>e.facts.layoutHash)).size===4&&new Set(entries.map(e=>e.spatialWalkFingerprint)).size>=2,'pool-spatial-layouts');
    for(const e of entries){need(e.slotId===slot.slotId&&e.row.mechanism===slot.mechanism,'pool-slot-binding');
        need(e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null,'pool-no-physical-label');}
    return{slotId:slot.slotId,mechanism:slot.mechanism,role:entries[0].row.reservedRole,candidateIds:entries.map(e=>e.row.candidateId),
        globalRawSHA256:fingerprint(entries[0].expectedGlobalRaw),layoutHashes:entries.map(e=>e.facts.layoutHash),
        distinctSpatialWalks:new Set(entries.map(e=>e.spatialWalkFingerprint)).size,geometryOnly:true,formalTrainingEligible:false};
}
export function auditClosure(oldFacts,allNew,selected,components,oldHistoryAliases){
    const combined=componentsFor([...oldFacts,...allNew.map(e=>e.facts)]),byId=new Map(combined.flatMap(c=>c.candidateIds.map(id=>[id,c]))),
        oldOwners=new Map(components.flatMap(c=>c.candidateIds.map(id=>[id,c.componentId]))),selectedRoles=new Map();
    for(const e of selected){const c=byId.get(e.row.candidateId),oldIds=c.candidateIds.filter(id=>oldOwners.has(id));
        if(e.row.reservedRole==='validation-new')need(oldIds.length===0&&!c.aliases.some(a=>oldHistoryAliases.has(a)),'fresh-validation-old-overlap');
        if(!selectedRoles.has(c.componentId))selectedRoles.set(c.componentId,new Set());selectedRoles.get(c.componentId).add(e.row.reservedRole);e.componentId=c.componentId;}
    need([...selectedRoles.values()].every(roles=>roles.size===1),'new-role-closure-leakage');
    finite(combined);return{allOldFacts:oldFacts.length,allOldComponents:components.length,allGeneratedValidFacts:allNew.length,
        selectedComponents:[...new Set(selected.map(e=>e.componentId))],components:combined.filter(c=>c.candidateIds.some(id=>allNew.some(e=>e.row.candidateId===id))),
        ancestorResourceShapeClosureApplied:true,selectedRolesDoNotMix:true,independenceIsConservativeMetadataNotStatisticalProof:true,physicalLabelsUsed:false};
}
