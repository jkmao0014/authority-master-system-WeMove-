// P54-O: bounded unlabelled 23-entity routes, shorter upper loop and longer lower tail.
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createHorizonContract,DIAGNOSTIC_PHYSICS } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { returnCandidate,developmentEntry } from './long-matched-geometry.mjs';
import { enumerateLongReturns } from './long-matched-programs.mjs';
import { extendedFacts } from './extended-scope-geometry.mjs';
import { rawGlobalVector } from './matched-time-geometry.mjs';
import { STOCK } from './descent-controlled-geometry.mjs';
import { fingerprint,stable,canonicalTurns,hardPairs,factAliases,finite } from './extended-scope-data-protocol.mjs';
export { STOCK };
export const VERSION='short-upper-prefix-matched23-reuse-geometry-p54o-v1';
export const LIMITS=Object.freeze({seed:20261023,upperLengths:[10,12,14],pairsPerLength:2,maximumNewCandidates:12,
    upperExpandedPerLength:60000,upperPathsPerLength:1000,upperShapesRetained:8,maximumUpperPathsTriedPerLength:64,
    suffixExpandedPerUpper:2048,suffixProgramsPerUpper:24,maximumPairBuildAttemptsPerLength:128,
    functionalEntities:23,orderedVisits:25,workspace:{cols:18,rows:18,layers:2}});
export const need=(ok,why)=>{if(!ok)throw Error('P54O-'+why);};
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],angles=[0,Math.PI/2,Math.PI,3*Math.PI/2],inside=(x,z)=>x>=1&&x<=16&&z>=1&&z<=16;
function mode(model,from,to){const m=angles.flatMap(rotation=>supportedChannelModes({modelName:model,rotation})).find(m=>(m.entryLane==='top'||m.terminal)
    &&m.inputTravelDir===from&&(to===null?m.terminal:m.outputDir===to));need(m,'registered-mode');return m;}
export const wordFor=path=>path.filter(p=>p.from!==p.to).map(p=>['','R','U','L'][(p.to-p.from+4)%4]).join('');
export function walkWord(word,col=10,row=7,incoming=0){
    need(/^[SRL]*$/.test(word),'word-grammar');const nodes=[];let d=incoming;
    for(const c of word){const to=(d+(c==='S'?0:c==='R'?1:3))%4;nodes.push({col,row,from:d,to});col+=dirs[to][0];row+=dirs[to][1];d=to;}
    return{nodes,end:{col,row,from:d,to:null}};
}
export function upperPrograms(length){
    need(LIMITS.upperLengths.includes(length),'upper-length');const e=enumerateLongReturns({upperLengths:[length],maximumExpanded:LIMITS.upperExpandedPerLength,
        maximumPaths:LIMITS.upperPathsPerLength,maximumPerShape:LIMITS.upperShapesRetained});
    return{paths:e.groups.flatMap(([,paths])=>paths).slice(0,LIMITS.maximumUpperPathsTriedPerLength),
        evidence:{length,expanded:e.expanded,pathsFound:e.paths,shapes:e.groups.length,budgetExhausted:e.budgetExhausted}};
}
export function pairedTailPrograms(path){
    const count=LIMITS.functionalEntities-path.length-2,commonCount=count-3;
    need(LIMITS.upperLengths.includes(path.length)&&commonCount>=0,'tail-count');
    const a=walkWord('RLS'),b=walkWord('SRL');need(stable(a.end)===stable(b.end),'symbolic-tail-endpoint');
    const upper=new Set(path.map(p=>p.col+','+p.row)),blocked=new Set([...upper,'9,7']),initial=[...a.nodes,...b.nodes];
    if(initial.some(p=>!inside(p.col,p.row)||blocked.has(p.col+','+p.row)))return{programs:[],expanded:0,reason:'upper-obstructs-variable-tail'};
    initial.forEach(p=>blocked.add(p.col+','+p.row));const programs=[];let expanded=0;
    function visit(x,z,d,left,word){
        if(expanded>=LIMITS.suffixExpandedPerUpper||programs.length>=LIMITS.suffixProgramsPerUpper)return;expanded++;
        if(!inside(x,z)||blocked.has(x+','+z))return;
        if(left===0){programs.push({firstTurn:'RLS'+word,straightFirst:'SRL'+word});return;}
        blocked.add(x+','+z);
        const choices=[0,1,3].map(delta=>({delta,key:fingerprint([LIMITS.seed,path,word,delta])})).sort((a,b)=>a.key<b.key?-1:1);
        for(const{delta}of choices){const to=(d+delta)%4;visit(x+dirs[to][0],z+dirs[to][1],to,left-1,word+(delta===0?'S':delta===1?'R':'L'));}
        blocked.delete(x+','+z);
    }
    visit(a.end.col,a.end.row,a.end.from,commonCount,'');
    return{programs,expanded,reason:programs.length?null:'no-bounded-common-tail'};
}
export function candidateFor(path,words,arm,args){
    need(['first-turn','straight-first'].includes(arm),'arm');const word=words[arm==='first-turn'?'firstTurn':'straightFirst'],
        recipe={seed:LIMITS.seed,upperPath:path,lowerPrograms:words},rootId='p54o-root-'+fingerprint(recipe).slice(0,16),
        swap=path.findIndex((p,i)=>i>1&&p.from!==p.to),base=returnCandidate(path,swap,'reuse-before-lower-ground-receiver',STOCK,rootId,args),
        contract=createHorizonContract(base,args.basinEvidence),receiverIndex=contract.intermediate.index+1,
        prefix=contract.nodes.slice(0,receiverIndex+1),ids=new Set(prefix.map(n=>n.instanceId)),
        functional=base.graph.entities.filter(e=>e.modelName!=='1.glb'&&ids.has(e.instanceId)),tail=walkWord(word),wanted=[];
    need(tail.nodes.length===23-path.length-2,'exact23-tail');
    for(const[p,i]of tail.nodes.map((p,i)=>[p,i])){
        const model=p.from===p.to?'2.glb':'7.glb',m=mode(model,p.from,p.to),id='p54o-tail-'+i;
        functional.push({instanceId:id,modelName:model,col:p.col,row:p.row,layer:0,rotation:m.rotation});wanted.push({id,...p});
    }
    const end=tail.end,mk=mode('MK.glb',end.from,null);functional.push({instanceId:'mk',modelName:'MK.glb',col:end.col,row:end.row,layer:0,rotation:mk.rotation});
    const upper=functional.filter(e=>e.layer===1),ground=functional.filter(e=>e.layer===0);
    need(ground.every(g=>!upper.some(e=>e.col===g.col&&e.row===g.row)),'upper-obstructs-lower');
    const supports=upper.map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0})),
        graph=buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory:STOCK,workspace:LIMITS.workspace},args.evidence),
        nodes=wanted.map(w=>graph.nodes.find(n=>n.instanceId===w.id&&n.mode.entryLane==='top'&&n.mode.inputTravelDir===w.from&&n.mode.outputDir===w.to)),
        terminal=graph.nodes.find(n=>n.instanceId==='mk'&&n.terminal&&n.mode.inputTravelDir===end.from);
    need(nodes.every(Boolean)&&terminal,'registered-tail-channels');
    const{candidateId,version,...body}=base,saved=JSON.parse(JSON.stringify({...body,graph,walk:[...prefix.map(n=>n.channelId),...nodes.map(n=>n.channelId)],endChannelId:terminal.channelId,
        ancestry:null,recipe:{rootSeed:LIMITS.seed,kind:'fresh-short-prefix-matched23-reuse-layout',...recipe,arm,lowerWord:word},
        generationPurpose:'TRAIN-only-geometry-capacity-before-labels-not-independent-of-shared-resource',trainingEligible:false,formalTrainingEligible:false}));
    return{version:VERSION,candidateId:'p54o-'+fingerprint(saved).slice(0,20),...saved};
}
export function buildEntry(candidate,args){
    const{candidateId,version,...body}=candidate;need(version===VERSION&&candidateId==='p54o-'+fingerprint(body).slice(0,20),'candidate-hash');
    const e=developmentEntry(candidate,args);createHorizonContract(candidate,args.basinEvidence);
    e.row={...e.row,reservedRole:'train-new',static:{...e.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...e.row.provenance,generatorVersion:VERSION,protocolVersion:VERSION,diagnosticOnly:true}};
    e.expectedGlobalRaw=rawGlobalVector(e.row.static);e.globalRaw=e.expectedGlobalRaw;e.facts=extendedFacts(e);
    e.dataPurpose='TRAIN-only-unlabelled-short-prefix-reuse-capacity';return e;
}
export function pairAudit(a,b){
    need(a.candidate.recipe.arm==='first-turn'&&b.candidate.recipe.arm==='straight-first','arm-order');
    const upper=a.candidate.recipe.upperPath.length,receiverIndex=upper+2;
    for(const e of[a,b]){
        need(e.row.reservedRole==='train-new'&&e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null,'prelabel-only');
        need(e.facts.functionalEntities===23&&e.facts.orderedVisits===25&&e.facts.plannedReusedEntities===2,'count-and-reuse');
        need(e.facts.supportEntities===upper&&e.row.static.entities.filter(x=>x.layer===1).length===upper,'support-and-upper-count');
        need(e.row.static.visits.find(v=>v.output&&v.output.y<v.input.y-1e-6)?.index===upper-1,'shorter-first-descent');
        need(stable(e.row.static.physics)===stable(DIAGNOSTIC_PHYSICS),'physics');
        need(e.row.static.visits.at(-1).modelName==='MK.glb'&&e.row.static.entities.filter(x=>x.modelName==='MK.glb').length===1,'unique-MK');
    }
    need(a.row.structuralRootId===b.row.structuralRootId&&a.row.taskId===b.row.taskId,'real-task-and-lineage');
    need(stable(a.row.static.visits.slice(0,receiverIndex+1))===stable(b.row.static.visits.slice(0,receiverIndex+1)),'same-prefix-through-receiver');
    const prefixIds=new Set(a.row.static.visits.slice(0,receiverIndex+1).map(v=>v.instanceId));
    need(stable(a.row.static.entities.filter(e=>prefixIds.has(e.instanceId)))===stable(b.row.static.entities.filter(e=>prefixIds.has(e.instanceId))),'same-prefix-colliders');
    need(stable(a.row.static.visits.at(-1))===stable(b.row.static.visits.at(-1)),'same-MK');
    need(stable(a.expectedGlobalRaw)===stable(b.expectedGlobalRaw)&&a.expectedGlobalRaw.length===136,'global136');
    need(a.facts.turnWord===b.facts.turnWord,'same-turn-word');
    const pairs=hardPairs([a.facts,b.facts]);need(pairs.length===1&&a.spatialWalkFingerprint!==b.spatialWalkFingerprint,'strict-spatial-pair');
    return{pairId:a.row.structuralRootId,firstTurnCandidateId:a.row.candidateId,straightFirstCandidateId:b.row.candidateId,
        mechanism:a.row.mechanism,upperEntities:upper,firstDescentIndex:upper-1,receiverIndex,fixedPrefixVisitCount:receiverIndex+1,
        functionalEntities:23,orderedVisits:25,plannedReusedEntities:2,supportEntities:upper,lowerEntitiesIncludingMK:23-upper,
        lowerPrograms:a.candidate.recipe.lowerPrograms,usedInventory:a.facts.usedInventory,turnWord:a.facts.turnWord,
        global136ExactlyEqual:true,sameMKInput:a.row.static.visits.at(-1).input,strictSpatialHardPair:pairs[0],
        physicalStatus:'not-run',independentTaskClaim:false,formalTrainingEligible:false};
}
export function generate(args,{blockedAliases,oldLayouts,oldLegacyLayouts=new Set(),resourceHash,reuseTurnWord,log=()=>{}}){
    const entries=[],pairs=[],working=new Map(),rejections=[],deficits=[],enumerations=[];let attempts=0,filteredRecipes=0;
    for(const length of LIMITS.upperLengths){
        const enumeration=upperPrograms(length);enumerations.push(enumeration.evidence);let local=0,accepted=0;
        outer:for(const path of enumeration.paths){
            const tails=pairedTailPrograms(path);
            if(!tails.programs.length){rejections.push({upperSHA256:fingerprint(path),reason:tails.reason,physicalLabel:null});continue;}
            for(const words of tails.programs){
                if(accepted===LIMITS.pairsPerLength||local===LIMITS.maximumPairBuildAttemptsPerLength)break outer;
                const previewWord=wordFor(path)+reuseTurnWord+words.firstTurn.replaceAll('S',''),shape='shape:'+canonicalTurns(previewWord),recipeSHA256=fingerprint({path,words});
                if(blockedAliases.has(shape)||blockedAliases.has('resource:'+resourceHash)){
                    filteredRecipes++;rejections.push({recipeSHA256,reason:'preconstruction-heldout-alias',physicalLabel:null});continue;
                }
                attempts++;local++;
                try{
                    const built=[];for(const arm of['first-turn','straight-first']){
                        const e=buildEntry(candidateFor(path,words,arm,args),args);
                        need(e.facts.turnWord===previewWord&&e.facts.resourceHash===resourceHash,'symbolic-alias-parity');
                        working.set(e.row.candidateId,e);built.push(e);
                    }
                    const[a,b]=built;
                    const audit=pairAudit(a,b);
                    need(![a,b].some(e=>factAliases(e.facts).some(alias=>blockedAliases.has(alias))),'heldout-alias-after-build');
                    need(![a,b].some(e=>oldLayouts.has(e.facts.layoutHash)||oldLegacyLayouts.has(e.legacyRotationTranslationSignature)
                        ||entries.some(x=>x.facts.layoutHash===e.facts.layoutHash)),'historical-or-duplicate-layout');
                    entries.push(a,b);pairs.push(audit);accepted++;log('23块复用几何配对 '+pairs.length+'/6；上层'+length+'块');
                }catch(error){const reason=String(error.message??error);
                    if(!/^(P54O-(upper-obstructs-lower|heldout-alias-after-build|historical-or-duplicate-layout)$|P52-recipe:|P51-geometry:initial-release-pending$|P23-observer:|P25-observer:|P33-observer:|P51-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(reason))throw error;
                    rejections.push({recipeSHA256,reason,physicalLabel:null});
                }
            }
        }
        deficits.push({upperEntities:length,targetPairs:2,actualPairs:accepted,missingPairs:2-accepted,pairBuildAttempts:local});
    }
    const result={version:VERSION,limits:LIMITS,entries,pairs,workingEntries:[...working.values()],rejections,deficits,enumerations,
        pairBuildAttempts:attempts,preconstructionFilteredRecipes:filteredRecipes,geometryCapacityComplete:pairs.length===6&&entries.length===12,
        sourceParentage:'from-scratch symbolic recipes; no old ID renamed; resource/shape ancestry closure still enforced',
        selectionUsesPhysicalLabels:false,gnnInvoked:false,physicalRuns:0,trainingRuns:0,testOpened:false,formalTrainingEligible:false};
    finite(result);return result;
}
