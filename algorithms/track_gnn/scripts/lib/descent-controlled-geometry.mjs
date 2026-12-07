// P54-I: geometry-only, same functional stock/usage/count controls; no physics world or labels.
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { createHorizonContract,DIAGNOSTIC_PHYSICS } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { returnCandidate,dropCandidate,developmentEntry } from './long-matched-geometry.mjs';
import { enumerateLongReturns } from './long-matched-programs.mjs';
import { extendedFacts } from './extended-scope-geometry.mjs';
import { rawGlobalVector } from './matched-time-geometry.mjs';
import { stable,fingerprint,factAliases,finite } from './extended-scope-data-protocol.mjs';
export const VERSION='same-functional-stock-descent-control-p54i-v1';
export const STOCK=Object.freeze({'1.glb':24,'2.glb':10,'4.glb':24,'5.glb':0,'6.glb':4,'7.glb':24,'8.glb':24,'11.glb':2,'MK.glb':1});
export const LIMITS=Object.freeze({seed:20261023,maximumOpenPrograms:6000,maximumGraphPairs:240,pairsPerMechanism:3,maximumAcceptedCandidates:12});
export const need=(ok,why)=>{if(!ok)throw Error('P54I-'+why);};
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],angles=[0,Math.PI/2,Math.PI,-Math.PI/2];
const turnWord=path=>path.filter(v=>v.from!==v.to).map(v=>(v.to-v.from+4)%4===1?'R':'L').join('');
const counts=models=>models.reduce((out,m)=>(out[m]=(out[m]??0)+1,out),{});
const functionalUsage=entry=>counts(entry.row.static.entities.filter(e=>e.modelName!=='1.glb').map(e=>e.modelName));
function rng(seed){let n=seed>>>0;return()=>{n^=n<<13;n^=n>>>17;n^=n<<5;return(n>>>0)/4294967296;};}
export function openPrograms(){
    const random=rng(LIMITS.seed),values=new Map();
    for(let attempt=0;attempt<LIMITS.maximumOpenPrograms;attempt++){
        let col=9,row=8,d=0,word='',ok=true;const occupied=new Set(['8,8']);
        for(let i=0;i<18;i++){
            const choices=(i>=16?[0]:[0,1,3]).map(delta=>({delta,rank:random()})).sort((a,b)=>a.rank-b.rank);
            const choice=choices.find(({delta})=>{const to=(d+delta)%4,x=col+dirs[to][0],z=row+dirs[to][1];
                return col>=1&&row>=1&&col<=16&&row<=16&&!occupied.has(col+','+row)&&x>=1&&x<=16&&z>=1&&z<=16&&!occupied.has(x+','+z);});
            if(!choice){ok=false;break;}occupied.add(col+','+row);word+=choice.delta===0?'S':choice.delta===1?'R':'L';
            d=(d+choice.delta)%4;col+=dirs[d][0];row+=dirs[d][1];
        }
        if(ok&&d===0&&word.endsWith('SS'))values.set(word,{upperWord:word,lowerWord:''});
    }
    return[...values.values()].sort((a,b)=>fingerprint(a)<fingerprint(b)?-1:1);
}
export function transferStraightProgram(program){
    need(program.upperWord.length===18&&program.upperWord.endsWith('SS')&&program.lowerWord==='','open-program-shape');
    return{upperWord:program.upperWord.slice(0,-2),lowerWord:'SS'};
}
export function matchedReturnPrograms(){
    const enumeration=enumerateLongReturns(),byWord=new Map();
    for(const [,paths]of enumeration.groups)for(const path of paths){const key=turnWord(path);
        if(!byWord.has(key))byWord.set(key,{early:[],late:[]});byWord.get(key)[path.length===18?'early':'late'].push(path);}
    return{enumeration:{expanded:enumeration.expanded,paths:enumeration.paths,groups:enumeration.groups.length},
        programs:[...byWord].filter(([,v])=>v.early.length&&v.late.length).sort(([a],[b])=>fingerprint(a)<fingerprint(b)?-1:1)
            .flatMap(([word,v])=>v.early.slice(0,2).flatMap(early=>v.late.slice(0,4).map(late=>({word,early,late}))))};
}
function reseal(base,recipe,pairId,arm){
    const {version,candidateId,...body}=base;
    const value={...body,structuralRootId:pairId,routeFamilyId:pairId+'-family',routeLineageId:pairId+'-lineage',
        poolId:pairId+':'+base.mechanism,ancestry:null,recipe:{rootSeed:LIMITS.seed,purpose:'descent-allocation-control-no-outcomes',...recipe,arm},
        generationPurpose:'training-only-controlled-geometry-pilot-before-labels',trainingEligible:false,formalTrainingEligible:false};
    const saved=JSON.parse(JSON.stringify(value));return{version:VERSION,candidateId:'p54i-'+fingerprint(saved).slice(0,20),...saved};
}
function addTwoGroundStraights(base,args){
    const oldEnd=base.graph.nodes.find(n=>n.channelId===base.endChannelId),d=oldEnd.mode.inputTravelDir,[dx,dz]=dirs[d],
        placement=oldEnd.placement,others=base.graph.entities.filter(e=>!['1.glb','MK.glb'].includes(e.modelName)),
        mode=angles.flatMap(rotation=>supportedChannelModes({modelName:'4.glb',rotation})).find(m=>m.entryLane==='top'&&m.inputTravelDir===d&&m.outputDir===d);
    need(mode,'ground-straight-mode');
    const extra=[0,1].map(i=>({instanceId:'control-ground-'+i,modelName:'4.glb',col:placement.col+dx*i,row:placement.row+dz*i,layer:0,rotation:mode.rotation})),
        mk={...base.graph.entities.find(e=>e.instanceId===oldEnd.instanceId),col:placement.col+dx*2,row:placement.row+dz*2};
    need([...extra,mk].every(t=>!others.some(e=>e.layer===1&&e.col===t.col&&e.row===t.row)),'upper-obstructs-new-ground-tail');
    const functional=[...others,...extra,mk],supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row))
        .map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0})),
        graph=buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory:base.graph.inventory,workspace:base.graph.workspace},args.evidence),
        added=extra.map(e=>graph.nodes.find(n=>n.instanceId===e.instanceId&&n.mode.entryLane==='top'&&n.mode.inputTravelDir===d&&n.mode.outputDir===d)),
        end=graph.nodes.find(n=>n.instanceId===oldEnd.instanceId&&n.terminal&&n.mode.inputTravelDir===d);
    need(added.every(Boolean)&&end,'tail-channels');return{...base,graph,walk:[...base.walk,...added.map(n=>n.channelId)],endChannelId:end.channelId};
}
export function buildEntry(candidate,args){
    const {version,candidateId,...body}=candidate;need(version===VERSION&&candidateId==='p54i-'+fingerprint(body).slice(0,20),'candidate-hash');
    const entry=developmentEntry(candidate,args);createHorizonContract(candidate,args.basinEvidence);
    entry.row={...entry.row,reservedRole:'train-new',static:{...entry.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...entry.row.provenance,generatorVersion:VERSION,protocolVersion:VERSION,diagnosticOnly:true}};
    entry.expectedGlobalRaw=rawGlobalVector(entry.row.static);entry.globalRaw=entry.expectedGlobalRaw;entry.facts=extendedFacts(entry);
    entry.dataPurpose='train-only-diagnostic-control-not-admitted-training';return entry;
}
export function pairAudit(early,late){
    const descent=e=>e.row.static.visits.find(v=>v.output&&v.output.y<v.input.y-1e-6)?.index;
    for(const e of [early,late])need(e.row.reservedRole==='train-new'&&e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null,'prelabel-train-only');
    need(stable(early.row.static.inventory)===stable(late.row.static.inventory),'available-stock');
    need(stable(Object.entries(functionalUsage(early)).sort())===stable(Object.entries(functionalUsage(late)).sort()),'used-functional-stock');
    need(early.facts.functionalEntities===late.facts.functionalEntities&&early.facts.orderedVisits===late.facts.orderedVisits,'entity-or-visit-count');
    need(early.facts.turnWord===late.facts.turnWord,'ordered-turn-word');
    need(early.facts.plannedReusedEntities===late.facts.plannedReusedEntities,'reuse-count');
    need(stable(early.row.static.physics)===stable(late.row.static.physics),'physics');
    need(stable(early.row.static.initialPosition)===stable(late.row.static.initialPosition),'initial-position');
    need(stable(early.row.static.visits[0])===stable(late.row.static.visits[0]),'start-channel');
    need(early.row.mechanism===late.row.mechanism&&early.row.taskId===late.row.taskId,'mechanism-task');
    need(descent(early)===17&&descent(late)===19,'planned-descent17-vs19');
    need(early.facts.layoutHash!==late.facts.layoutHash,'different-layout');
    const a=early.row.static.visits.at(-1),b=late.row.static.visits.at(-1);
    return{pairId:early.row.structuralRootId,mechanism:early.row.mechanism,earlyCandidateId:early.row.candidateId,lateCandidateId:late.row.candidateId,
        functionalEntities:early.facts.functionalEntities,orderedVisits:early.facts.orderedVisits,descentIndices:{early:17,late:19},
        usedFunctionalInventory:functionalUsage(early),matchedInitialPosition:early.row.static.initialPosition,
        orderedTurnWord:early.facts.turnWord,plannedReusedEntities:early.facts.plannedReusedEntities,
        residualDifferences:{supportEntities:{early:early.facts.supportEntities,late:late.facts.supportEntities},
            terminalInput:{early:a.input,late:b.input},terminalInputEqual:stable(a.input)===stable(b.input),
            totalPortChord:{early:early.facts.portChordProxyCells,late:late.facts.portChordProxyCells},
            upperLayoutAndTurnSpacingMayDiffer:true},strictSingleVariableCausalExperiment:false,
        globalTensorEqualityClaimed:false,physicalStatus:'not-run',formalTrainingEligible:false};
}
export function admitPair(early,late,{blockedAliases,oldLayouts,selectedLayouts=new Set()}){
    need(![early,late].some(e=>factAliases(e.facts).some(alias=>blockedAliases.has(alias))),'heldout-or-quarantined-component');
    need(![early,late].some(e=>oldLayouts.has(e.facts.layoutHash)||selectedLayouts.has(e.facts.layoutHash)),'historical-or-selected-layout');
    return true;
}
export function generateControlledPairs(args,{blockedAliases,oldLayouts,log=()=>{}}){
    const entries=[],pairs=[],rejections=[],seen=new Set(),returns=matchedReturnPrograms(),open=openPrograms();let attempts=0;
    const attempt=(recipe,factory)=>{
        if(attempts>=LIMITS.maximumGraphPairs)return false;attempts++;
        try{const [a,b]=factory(),early=buildEntry(a,args),late=buildEntry(b,args),audit=pairAudit(early,late);
            admitPair(early,late,{blockedAliases,oldLayouts,selectedLayouts:seen});
            for(const e of [early,late]){seen.add(e.facts.layoutHash);entries.push(e);}pairs.push(audit);
            log('固定几何配对 '+pairs.length+'/6 '+audit.mechanism);return true;
        }catch(error){const message=String(error.message??error);
            // Known geometry/port/registered-interface failures are rejection, never physical negatives.
            if(!/^(P54I-(upper-obstructs-new-ground-tail|heldout-or-quarantined-component|historical-or-selected-layout)$|P52-recipe:|P51-geometry:initial-release-pending$|P23-observer:|P25-observer:|P33-observer:|P51-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(message))throw error;
            rejections.push({recipeSHA256:fingerprint(recipe),reason:message,physicalLabel:null});return false;}
    };
    for(const program of returns.programs){if(pairs.filter(p=>p.mechanism==='reuse-before-lower-ground-receiver').length===3||attempts>=120)break;
        const recipe={kind:'paired-loop-with-two-upper-straights-reallocated-to-ground',...program},pairId='p54i-root-'+fingerprint(recipe).slice(0,16),
            factory=path=>returnCandidate(path,path.findIndex((p,i)=>i>1&&p.from!==p.to),'reuse-before-lower-ground-receiver',STOCK,pairId,args);
        attempt(recipe,()=>[reseal(addTwoGroundStraights(factory(program.early),args),recipe,pairId,'early'),reseal(factory(program.late),recipe,pairId,'late')]);
    }
    for(const program of open){if(pairs.filter(p=>p.mechanism==='registered-drop-to-ground-receiver').length===3||attempts>=LIMITS.maximumGraphPairs)break;
        const recipe={kind:'transfer-last-two-upper-straights-to-lower-path',late:program,early:transferStraightProgram(program)},
            pairId='p54i-root-'+fingerprint(recipe).slice(0,16);
        attempt(recipe,()=>[reseal(dropCandidate(recipe.early,0,STOCK,pairId,args),recipe,pairId,'early'),
            reseal(dropCandidate(recipe.late,0,STOCK,pairId,args),recipe,pairId,'late')]);
    }
    finite({entries,pairs,rejections});return{version:VERSION,limits:LIMITS,attempts,entries,pairs,rejections,
        enumeration:{returns:returns.enumeration,matchedReturnRecipes:returns.programs.length,openPrograms:open.length},
        geometryCapacityComplete:pairs.length===6&&entries.length===12,physicalTrials:0,trainingRuns:0,testOpened:false,formalTrainingEligible:false};
}
