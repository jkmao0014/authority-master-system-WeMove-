// P54-L: fixed-prefix lower-tail geometry controls; no physics worlds or outcomes.
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createHorizonContract,DIAGNOSTIC_PHYSICS } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { developmentEntry } from './long-matched-geometry.mjs';
import { extendedFacts } from './extended-scope-geometry.mjs';
import { rawGlobalVector } from './matched-time-geometry.mjs';
import { stable,fingerprint,hardPairs,normalizedInventory,factAliases,finite } from './extended-scope-data-protocol.mjs';
export const VERSION='fixed-prefix-receiver-tail-geometry-control-p54l-v1';
export const LIMITS=Object.freeze({seed:20261023,parentFamilies:6,newCandidatesMaximum:12,handednessChoices:['RL','LR'],maximumPairAttempts:12});
export const need=(ok,why)=>{if(!ok)throw Error('P54L-'+why);};
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],angles=[0,Math.PI/2,Math.PI,-Math.PI/2];
const use=entry=>entry.row.static.entities.reduce((out,e)=>(out[e.modelName]=(out[e.modelName]??0)+1,out),{});
function mode(model,from,to){
    const m=angles.flatMap(rotation=>supportedChannelModes({modelName:model,rotation})).find(m=>(m.entryLane==='top'||m.terminal)
        &&m.inputTravelDir===from&&(to===null?m.terminal:m.outputDir===to));
    need(m,'registered-mode-required');return m;
}
export function tailWord(arm,handedness){
    need(['first-turn','straight-first'].includes(arm),'unknown-arm');need(['RL','LR'].includes(handedness),'unknown-handedness');
    return arm==='first-turn'?handedness+'S':'S'+handedness;
}
export function replaceTail(parent,args,{arm,handedness}){
    need(parent.row.reservedRole==='train-new'&&parent.row.label.runStatus==='not-run','parent-train-prelabel-only');
    const contract=createHorizonContract(parent.candidate,args.basinEvidence),receiverIndex=contract.intermediate?.index+1,
        receiver=contract.nodes[receiverIndex],prefixNodes=contract.nodes.slice(0,receiverIndex+1),suffix=contract.nodes.slice(receiverIndex+1),
        word=tailWord(arm,handedness);
    need(receiver?.modelName==='4.glb'&&receiver.placement.layer===0&&suffix.length===3,'three-slot-ground-tail-required');
    need(suffix.every(n=>n.placement.layer===0&&n.mode.ability==='straight'),'parent-tail-three-straights');
    const straightModel=parent.row.mechanism==='reuse-before-lower-ground-receiver'?'2.glb':'4.glb',
        prefixIds=new Set(prefixNodes.map(n=>n.instanceId)),functional=parent.candidate.graph.entities.filter(e=>e.modelName!=='1.glb'&&prefixIds.has(e.instanceId)),
        d0=receiver.mode.outputDir;
    let col=receiver.placement.col+dirs[d0][0],row=receiver.placement.row+dirs[d0][1],direction=d0;
    const wanted=[];
    for(const [i,c]of [...word].entries()){
        const to=(direction+(c==='S'?0:c==='R'?1:3))%4,model=c==='S'?straightModel:'7.glb',m=mode(model,direction,to),id='receiver-tail-'+i;
        functional.push({instanceId:id,modelName:model,col,row,layer:0,rotation:m.rotation});wanted.push({id,from:direction,to});
        direction=to;col+=dirs[to][0];row+=dirs[to][1];
    }
    const mkMode=mode('MK.glb',direction,null),mkId=contract.end.instanceId;
    functional.push({instanceId:mkId,modelName:'MK.glb',col,row,layer:0,rotation:mkMode.rotation});
    const upper=functional.filter(e=>e.layer===1),ground=functional.filter(e=>e.layer===0);
    need(ground.every(g=>!upper.some(e=>e.col===g.col&&e.row===g.row)),'upper-obstructs-ground-tail');
    const supports=upper.map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0})),
        graph=buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory:parent.candidate.graph.inventory,workspace:parent.candidate.graph.workspace},args.evidence),
        tail=wanted.map(w=>graph.nodes.find(n=>n.instanceId===w.id&&n.mode.entryLane==='top'&&n.mode.inputTravelDir===w.from&&n.mode.outputDir===w.to)),
        end=graph.nodes.find(n=>n.instanceId===mkId&&n.terminal&&n.mode.inputTravelDir===direction);
    need(tail.every(Boolean)&&end,'tail-channels');
    const {version,candidateId,...body}=parent.candidate,value={...body,graph,
        walk:[...prefixNodes.map(n=>n.channelId),...tail.map(n=>n.channelId)],endChannelId:end.channelId,
        poolId:parent.row.poolId+':receiver-tail-control',ancestry:{candidateId:parent.row.candidateId,relationship:'same-prefix-through-receiver-lower-tail-layout-control'},
        recipe:{rootSeed:LIMITS.seed,parentCandidateId:parent.row.candidateId,kind:'fixed-prefix-receiver-tail-control',arm,handedness,tailWord:word},
        generationPurpose:'TRAIN-only-static-receiver-tail-diagnostic-control',trainingEligible:false,formalTrainingEligible:false},
        saved=JSON.parse(JSON.stringify(value));
    return{version:VERSION,candidateId:'p54l-'+fingerprint(saved).slice(0,20),...saved};
}
export function buildEntry(candidate,args){
    const {version,candidateId,...body}=candidate;need(version===VERSION&&candidateId==='p54l-'+fingerprint(body).slice(0,20),'candidate-hash');
    const entry=developmentEntry(candidate,args);createHorizonContract(candidate,args.basinEvidence);
    entry.row={...entry.row,reservedRole:'train-new',static:{...entry.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...entry.row.provenance,generatorVersion:VERSION,protocolVersion:VERSION,diagnosticOnly:true}};
    entry.expectedGlobalRaw=rawGlobalVector(entry.row.static);entry.globalRaw=entry.expectedGlobalRaw;entry.facts=extendedFacts(entry);
    entry.dataPurpose='TRAIN-only-fixed-prefix-tail-controls-not-admitted-training';return entry;
}
export function auditPair(a,b,parent){
    const visits=parent.row.static.visits,receiverIndex=visits.findIndex(v=>v.index>0&&parent.row.static.transitions.some(t=>t.toIndex===v.index&&t.requireAirborneThenReceiverContact));
    need(receiverIndex>=0,'receiver-index');
    for(const e of [a,b]){
        need(e.row.reservedRole==='train-new'&&e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null,'prelabel-train-only');
        need(e.facts.parentCandidateId===parent.row.candidateId&&e.row.routeFamilyId===parent.row.routeFamilyId
            &&e.row.routeLineageId===parent.row.routeLineageId&&e.row.structuralRootId===parent.row.structuralRootId,'ancestry-not-renamed');
        need(stable(e.row.static.visits.slice(0,receiverIndex+1))===stable(visits.slice(0,receiverIndex+1)),'prefix-through-receiver-changed');
        const ids=new Set(visits.slice(0,receiverIndex+1).map(v=>v.instanceId));
        need(stable(parent.row.static.entities.filter(p=>ids.has(p.instanceId)))===stable(e.row.static.entities.filter(p=>ids.has(p.instanceId))),'prefix-physical-entities-changed');
        need(e.facts.functionalEntities===parent.facts.functionalEntities&&e.facts.orderedVisits===parent.facts.orderedVisits,'parent-total-count-changed');
        need(stable(e.row.static.physics)===stable(parent.row.static.physics)&&stable(e.row.static.initialPosition)===stable(parent.row.static.initialPosition),'initialization-or-physics-changed');
    }
    need(a.candidate.recipe.arm==='first-turn'&&b.candidate.recipe.arm==='straight-first','arm-order');
    need(stable(normalizedInventory(use(a)))===stable(normalizedInventory(use(b))),'pair-used-inventory');
    need(stable(a.row.static.inventory)===stable(b.row.static.inventory),'pair-available-inventory');
    need(stable(a.row.static.visits.at(-1))===stable(b.row.static.visits.at(-1)),'pair-MK-endpoint');
    need(a.facts.turnWord===b.facts.turnWord,'pair-ordered-turn-word');
    need(stable(a.expectedGlobalRaw)===stable(b.expectedGlobalRaw),'pair-global136');
    const hard=hardPairs([a.facts,b.facts]);need(hard.length===1&&a.spatialWalkFingerprint!==b.spatialWalkFingerprint,'strict-spatial-hard-pair');
    const before=use(parent),after=use(a),models=[...new Set([...Object.keys(before),...Object.keys(after)])].sort(),
        delta=Object.fromEntries(models.map(m=>[m,(after[m]??0)-(before[m]??0)]).filter(([,n])=>n!==0));
    return{pairId:'p54l-pair-'+fingerprint([parent.row.candidateId,a.candidate.recipe.handedness]).slice(0,16),parentCandidateId:parent.row.candidateId,
        mechanism:parent.row.mechanism,firstTurnCandidateId:a.row.candidateId,straightFirstCandidateId:b.row.candidateId,
        receiverIndex,fixedPrefixVisitCount:receiverIndex+1,functionalEntities:a.facts.functionalEntities,orderedVisits:a.facts.orderedVisits,
        handedness:a.candidate.recipe.handedness,tailWords:{firstTurn:a.candidate.recipe.tailWord,straightFirst:b.candidate.recipe.tailWord},
        allUsedInventory:after,usageDeltaFromHistoricalParent:delta,global136ExactlyEqual:true,strictSpatialHardPair:hard[0],
        sameMKInput:a.row.static.visits.at(-1).input,sameOrderedTurnWord:a.facts.turnWord,
        scope:'new pair matched to each other; parent retained only as historical diagnostic reference with disclosed model-usage delta',
        physicalStatus:'not-run',causalOrIndependentGeneralizationClaim:false,formalTrainingEligible:false};
}
export function generate(parents,args,{blockedAliases,oldLayouts}){
    need(parents.length===6&&new Set(parents.map(e=>e.row.candidateId)).size===6,'six-fixed-parents');
    const entries=[],pairs=[],rejections=[],deficits=[],seen=new Set();let attempts=0;
    for(const parent of parents){let accepted=false;
        for(const handedness of LIMITS.handednessChoices){attempts++;
            try{
                const a=buildEntry(replaceTail(parent,args,{arm:'first-turn',handedness}),args),
                    b=buildEntry(replaceTail(parent,args,{arm:'straight-first',handedness}),args),audit=auditPair(a,b,parent);
                need(![a,b].some(e=>factAliases(e.facts).some(alias=>blockedAliases.has(alias))),'heldout-component-overlap');
                need(![a,b].some(e=>oldLayouts.has(e.facts.layoutHash)||seen.has(e.facts.layoutHash)),'historical-or-duplicate-layout');
                entries.push(a,b);pairs.push(audit);for(const e of [a,b])seen.add(e.facts.layoutHash);accepted=true;break;
            }catch(error){const reason=String(error.message??error);
                if(!/^(P54L-(upper-obstructs-ground-tail|heldout-component-overlap|historical-or-duplicate-layout)$|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(reason))throw error;
                rejections.push({parentCandidateId:parent.row.candidateId,handedness,reason,physicalLabel:null});
            }
        }
        if(!accepted)deficits.push({parentCandidateId:parent.row.candidateId,reason:'both predeclared handedness choices rejected by geometry or component safeguards'});
    }
    finite({entries,pairs,rejections,deficits});return{version:VERSION,limits:LIMITS,entries,pairs,rejections,deficits,attempts,
        parentCandidateIds:parents.map(e=>e.row.candidateId),geometryCapacityComplete:pairs.length===6&&entries.length===12,
        outcomeFieldsUsedForSelection:false,gnnInvoked:false,physicalRuns:0,trainingRuns:0,testOpened:false,formalTrainingEligible:false};
}
