// P52: bounded 6-24 entity matched geometry. No Rapier world or model invocation.
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { LOWER_LANDING_INTERFACE } from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import { canonicalLoopTurns } from './structural-coverage-pilot.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';
import { fingerprint, stable,
    componentsFor, hardPairs, auditReservation, buildProtocol, MECHANISMS, SEED, finite } from './extended-scope-data-protocol.mjs';

import { resourceFingerprint } from './matched-time-data-protocol.mjs';
import { extendedRow,extendedFacts } from './extended-scope-geometry.mjs';
import { enumerateLongReturns,enumerateLongDrops,SEARCH_LIMITS } from './long-matched-programs.mjs';
export const VERSION = 'long-matched-real-geometry-p52-v1';
export const LIMITS = Object.freeze({workspace:{cols:18,rows:18,layers:2},maxFunctional:24,rootSeed:SEED});
const dirs = [[1,0],[0,1],[-1,0],[0,-1]], rotations = [0, Math.PI/2, Math.PI, -Math.PI/2];
const cmp = (a,b) => a < b ? -1 : a > b ? 1 : 0;
const requireValid = (ok, reason) => { if (!ok) throw Error('P52-recipe:' + reason); };
const modeCache = new Map();
function mode(model, from, to) {
    const key = [model,from,to].join(':');
    if (!modeCache.has(key)) modeCache.set(key, rotations.flatMap(rotation => supportedChannelModes({ modelName:model,rotation }))
        .find(m => (m.entryLane === 'top' || m.terminal) && m.inputTravelDir === from && (to === null ? m.terminal : m.outputDir === to)));
    requireValid(modeCache.get(key), 'missing-registered-mode'); return modeCache.get(key);
}
export function inventoryProfile(index) {
    requireValid(Number.isInteger(index) && index >= 0 && index < 240, 'inventory-profile-index');
    // Actual available quantities, fixed before labels/roles; not an ID/split salt.
    return { '1.glb':24,'2.glb':8+index%6,'4.glb':24,'5.glb':Math.floor(index/6),'6.glb':4,
        '7.glb':24,'8.glb':24,'11.glb':2,'MK.glb':1 };
}
function graphFor(functional, inventory, args) {
    const supports = functional.filter(e => e.layer === 1 && !functional.some(f => f.layer === 0 && f.col === e.col && f.row === e.row))
        .map(e => ({ instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0 }));
    return buildNonuniformPhysicalGraph({ entities:[...functional,...supports], inventory, workspace:LIMITS.workspace },args.evidence);
}
const selected = (g,id,from,to) => g.nodes.find(n => n.instanceId === id && (to === null ? n.terminal
    : n.mode.entryLane === 'top' && n.mode.inputTravelDir === from && n.mode.outputDir === to));
function entity(id,model,col,row,layer,from,to) { return { instanceId:id,modelName:model,col,row,layer,rotation:mode(model,from,to).rotation }; }
const counts = items => items.reduce((out,k) => { out[k]=(out[k]??0)+1; return out; },{});


function makeCandidate(graph,nodes,end,{poolId,rootId,mechanism,recipe},intermediateAt=null) {
    const flight=(a,b)=>({from:a.channelId,to:b.channelId,type:'passive-flight-candidate',geometryStatus:'requires-rapier',hardConstraintPassed:null});
    const taskFamilyId='p48-task-'+resourceFingerprint({inventory:graph.inventory,workspace:graph.workspace,startModel:nodes[0].modelName,startMode:nodes[0].modeId}).slice(0,20);
    const body={graph,walk:nodes.map(n=>n.channelId),endChannelId:end.channelId,mechanism,poolId,structuralRootId:rootId,
        taskFamilyId,taskId:taskFamilyId+'-development',
        routeFamilyId:rootId+'-family',routeLineageId:rootId+'-lineage',ancestry:null,
        terminalTransfer:{type:intermediateAt===null?'passive-flight':'contact'},
        ...(intermediateAt===null?{proposedFlight:flight(nodes.at(-1),end)}:{intermediateTransfers:[{...flight(nodes[intermediateAt],nodes[intermediateAt+1]),
            ...(mechanism==='reuse-before-lower-ground-receiver'?{interfaceVersion:LOWER_LANDING_INTERFACE}:{})}]}),
        recipe:{rootSeed:SEED,...recipe},generationPurpose:'real-geometry-feasibility-only-no-role-or-physical-label',
        trainingEligible:false,formalTrainingEligible:false};
    // The graph builder exposes optional JS properties with undefined values.
    // Match the repository's persisted JSON representation before content hashing.
    finite(body); const saved=JSON.parse(JSON.stringify(body));
    return {version:VERSION,candidateId:'p52-'+fingerprint(saved).slice(0,20),...saved};
}

export function returnCandidate(path,swap,mechanism,inventory,rootId,args) {
    const curveIndices=path.flatMap((p,i)=>p.from!==p.to&&i>1?[i]:[]);
    requireValid(swap===null||curveIndices.includes(swap),'swap-eligibility');
    const functional=path.map((p,i)=>entity('e'+i,i===0?'4.glb':i===1?'7.glb':p.drop?'11.glb':p.from===p.to?'4.glb':i===swap?'8.glb':'7.glb',p.col,p.row,1,p.from,p.to));
    const graph=graphFor(functional,inventory,args), upper=path.map((p,i)=>selected(graph,'e'+i,p.from,p.to));
    requireValid(upper.every(Boolean),'missing-upper');
    const lower4=graph.nodes.find(n=>n.instanceId==='e0'&&n.mode.entryLane==='middle'&&measuredPortConnection(upper.at(-1),n).ok);
    const lowerCurve=graph.nodes.find(n=>n.instanceId==='e1'&&n.mode.entryLane==='lower-high'&&lower4&&measuredPortConnection(lower4,n).ok);
    requireValid(lower4&&lowerCurve,'missing-reuse-ports');
    const source=lowerCurve,direction=source.mode.outputDir,[dx,dz]=dirs[direction];
    const landing=mechanism==='reuse-before-lower-ground-receiver';
    const tail=(landing?[[1,'receiver','4.glb'],[2,'ground-straight','2.glb'],[3,'mk','MK.glb']]:[[1,'mk','MK.glb']])
        .map(([offset,id,model])=>entity(id,model,source.placement.col+dx*offset,source.placement.row+dz*offset,0,direction,model==='MK.glb'?null:direction));
    requireValid(functional.length+tail.length<=24,'functional-scope');
    // Frozen interfaces forbid upper entities obstructing the receiver/MK column.
    requireValid(tail.every(t=>!functional.some(e=>e.col===t.col&&e.row===t.row)),'occupied-transfer-column');
    const completed=graphFor([...functional,...tail],inventory,args), nodes=[...upper,lower4,lowerCurve];
    if(landing) nodes.push(selected(completed,'receiver',direction,direction),selected(completed,'ground-straight',direction,direction));
    return makeCandidate(completed,nodes,selected(completed,'mk',direction,null),{poolId:rootId+':'+mechanism,rootId,mechanism,
        recipe:{kind:'from-scratch-bounded-return-geometry',path,swap,legacyStructuralRootRetained:true}},landing?nodes.length-3:null);
}

export function dropCandidate(program,swap,inventory,rootId,args) {
    const {upperWord,lowerWord}=program, functional=[],wanted=[]; let col=8,row=8,direction=0,curve=0;
    const add=(model,layer,to)=>{
        const id='e'+functional.length; functional.push(entity(id,model,col,row,layer,direction,model==='MK.glb'?null:to));
        wanted.push({id,from:direction,to,terminal:model==='MK.glb'}); direction=to;col+=dirs[to][0];row+=dirs[to][1];
    };
    const turns=(word,layer)=>{ for(const c of word) add(c==='S'?'4.glb':curve++===swap?'8.glb':'7.glb',layer,(direction+(c==='S'?0:c==='R'?1:3))%4); };
    add('4.glb',1,0);turns(upperWord,1); requireValid(direction===0,'drop-east-only');
    add('11.glb',1,0);const intermediateAt=functional.length-1;
    add('4.glb',0,0);turns(lowerWord,0);add('4.glb',0,direction);add('MK.glb',0,direction);
    requireValid(functional.length<=24,'functional-scope');
    const receiver=functional[intermediateAt+1];
    requireValid(!functional.some(e=>e.layer===1&&e.col===receiver.col&&e.row===receiver.row),'occupied-transfer-column');
    const graph=graphFor(functional,inventory,args), nodes=wanted.map(w=>selected(graph,w.id,w.from,w.terminal?null:w.to));
    requireValid(nodes.every(Boolean),'missing-drop-channel');
    return makeCandidate(graph,nodes.slice(0,-1),nodes.at(-1),{poolId:rootId+':registered-drop-to-ground-receiver',rootId,
        mechanism:'registered-drop-to-ground-receiver',recipe:{kind:'from-scratch-registered-upper-lower-program',...program,swap}},intermediateAt);
}


export function structuralHardPairs(entries) {
    const byId=new Map(entries.map(e=>[e.facts.candidateId,e]));
    return hardPairs(entries.map(e=>e.facts)).filter(([a,b])=>byId.get(a).spatialWalkFingerprint!==byId.get(b).spatialWalkFingerprint);
}
export function selectQuartet(entries) {
    const sorted=[...entries].sort((a,b)=>cmp(fingerprint([SEED,a.facts.candidateId]),fingerprint([SEED,b.facts.candidateId])));
    const unique=new Map();for(const e of sorted)if(!unique.has(e.facts.layoutHash))unique.set(e.facts.layoutHash,e);
    const values=[...unique.values()]; if(values.length<4)return null;
    const pair=structuralHardPairs(values)[0];if(!pair)return null;
    const chosen=pair.map(id=>values.find(e=>e.facts.candidateId===id));
    for(const e of values)if(!chosen.includes(e)&&chosen.length<4)chosen.push(e);
    return chosen.sort((a,b)=>cmp(a.facts.candidateId,b.facts.candidateId));
}

export function capacityReservation(entries,historicalAliases,allFacts=entries.map(e=>e.facts)) {
    const components=componentsFor(allFacts), history=new Set(historicalAliases), byId=new Map(entries.map(e=>[e.facts.candidateId,e]));
    const eligible=components.map(c=>{
        const rows=c.candidateIds.map(id=>byId.get(id)).filter(Boolean), pools=new Map();
        for(const e of rows){if(!pools.has(e.facts.poolId))pools.set(e.facts.poolId,[]);pools.get(e.facts.poolId).push(e);}
        return {...c,historicallyExposed:c.aliases.some(a=>history.has(a)),pools:[...pools].map(([poolId,values])=>({poolId,mechanism:values[0].facts.mechanism,candidateIds:values.map(e=>e.facts.candidateId)}))};
    });
    const protocol=buildProtocol(), slots=[];
    for(const role of ['test-sealed-new','validation-new','train-new'])for(const mechanism of MECHANISMS)
        for(let i=0;i<protocol.targetsNotActualCounts.primaryMechanismComponentsByRole[role];i++)slots.push({role,mechanism,index:i});
    const owners=new Map(),matches=new Map();
    function augment(slot,seen){for(const c of eligible){if(seen.has(c.componentId)||slot.role!=='train-new'&&c.historicallyExposed||!c.pools.some(p=>p.mechanism===slot.mechanism))continue;
        seen.add(c.componentId);const prior=owners.get(c.componentId);if(!prior||augment(prior,seen)){owners.set(c.componentId,slot);matches.set(slot,c);return true;}}return false;}
    for(const slot of slots)augment(slot,new Set());
    const deficits=slots.filter(s=>!matches.has(s)).map(s=>({...s,reason:'no-distinct-eligible-conservative-component-in-current-bounded-pool'}));
    const proposals=slots.filter(s=>matches.has(s)).map(s=>{const c=matches.get(s),pool=[...c.pools].filter(p=>p.mechanism===s.mechanism).sort((a,b)=>cmp(fingerprint(a.poolId),fingerprint(b.poolId)))[0];return{...s,componentId:c.componentId,poolId:pool.poolId,candidateIds:pool.candidateIds,provisionalOnly:deficits.length>0};});
    const assignments={},selectedIds=[];
    if(!deficits.length)for(const p of proposals)for(const id of p.candidateIds){assignments[id]=p.role;selectedIds.push(id);}
    const audit=deficits.length?null:auditReservation(selectedIds.map(id=>byId.get(id).facts),assignments,historicalAliases);
    requireValid(!audit||audit.targetCountsMet,'reservation-target-arithmetic');
    return {components:eligible,byMechanism:Object.fromEntries(MECHANISMS.map(m=>[m,{availableComponents:eligible.filter(c=>c.pools.some(p=>p.mechanism===m)).length,
        novelComponents:eligible.filter(c=>!c.historicallyExposed&&c.pools.some(p=>p.mechanism===m)).length,requiredNovelComponents:6}])),
        targetComponents:36,targetCandidates:144,capacityPassed:deficits.length===0,deficits,provisionalSlotMatches:proposals,
        candidateAssignments:assignments,selectedCandidateIds:selectedIds,reservationAudit:audit,
        independentStatisticalTasksProven:false,formalTrainingEligible:false};
}

export function developmentEntry(candidate,args){
    const entry=extendedRow(candidate,args);
    entry.row.reservedRole='unassigned-before-capacity-and-labels';
    entry.row.provenance.generatorVersion=VERSION;
    entry.dataPurpose='unlabelled-development-geometry-capacity-preflight';
    entry.facts=extendedFacts(entry);
    entry.globalRaw=entry.expectedGlobalRaw;
    entry.legacyRotationTranslationSignature=physicalLayoutSignature(candidate);
    return entry;
}

export function generateLongMatchedGeometry(args,history,{progress=()=>{}}={}){
    const entries=[],rejected=[],enumeration=[],unmatched=[],seenLayouts=new Set(),allValid=new Map(),historyLayouts=new Set(history.canonicalLayoutSignatures);
    let graphAttempts=0,profile=0;
    function attempt(factory,recipe,working,limit){
        if(graphAttempts>=limit)return;graphAttempts++;
        try{
            const c=factory(),entry=developmentEntry(c,args);
            if(historyLayouts.has(entry.legacyRotationTranslationSignature)||history.aliases.includes('layout:'+entry.facts.layoutHash)){
                rejected.push({recipeHash:fingerprint(recipe),reason:'historical-layout-duplicate',kind:'geometry-rejection-not-physical-failure'});return;}
            if(!working.some(e=>e.facts.layoutHash===entry.facts.layoutHash))working.push(entry);
            if(!allValid.has(entry.facts.layoutHash))allValid.set(entry.facts.layoutHash,entry);
        }catch(error){const message=String(error.message??error);
            // Scope and actual geometry rejection only. Unexpected software exceptions must stop generation.
            if(!/^(P52-recipe:|P51-geometry:initial-release-pending|P23-observer:|P25-observer:|P33-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(message))throw error;
            rejected.push({recipeHash:fingerprint(recipe),reason:message,kind:'geometry-rejection-not-physical-failure'});
        }
    }
    function accept(working,rootId,mechanism){
        const chosen=selectQuartet(working);
        if(!chosen){unmatched.push({rootId,mechanism,actualValidCandidates:working.length,reason:'no-four-layout-spatially-different-hard-pair-in-bounded-pool'});return false;}
        for(const entry of chosen){requireValid(!seenLayouts.has(entry.facts.layoutHash),'duplicate-across-pools');seenLayouts.add(entry.facts.layoutHash);entries.push(entry);}
        return true;
    }
    const returns=enumerateLongReturns(),returnBudget=SEARCH_LIMITS.maximumGraphAttempts/2;
    enumeration.push({kind:'long-return-bounded-paths',expanded:returns.expanded,paths:returns.paths,shapes:returns.groups.length,limits:returns.limits});
    const returnGroups=returns.groups.filter(([,paths])=>paths.length>=2).slice(0,SEARCH_LIMITS.maximumRoots);
    for(const[shape,paths]of returnGroups){
        const rootId='p41-root-'+hash(['straight-fed-curved-return',shape]).slice(0,16),inventory=inventoryProfile(profile++);
        for(const mechanism of['straight-fed-curved-return','reuse-before-lower-ground-receiver']){
            const working=[];
            for(const path of paths){
                const swaps=path.flatMap((p,i)=>i>1&&p.from!==p.to?[i]:[]).slice(0,3);
                for(const swap of swaps)attempt(()=>returnCandidate(path,swap,mechanism,inventory,rootId,args),{mechanism,path,swap},working,returnBudget);
                if(selectQuartet(working)||working.length>=24||graphAttempts>=returnBudget)break;
            }
            accept(working,rootId,mechanism);
        }
        progress({kind:'long-return-root',completed:profile,roots:returnGroups.length,candidates:entries.length,graphAttempts});
        if(graphAttempts>=returnBudget)break;
    }
    const drops=enumerateLongDrops();enumeration.push({kind:'long-drop-programs',attempted:drops.attempted,shapes:drops.groups.length,limits:drops.limits});
    let dropRoots=0;
    for(const[shape,programs]of drops.groups.filter(([,p])=>p.length>=2)){
        if(dropRoots>=SEARCH_LIMITS.maximumRoots||graphAttempts>=SEARCH_LIMITS.maximumGraphAttempts)break;
        const rootId='p48-open-root-'+fingerprint(shape).slice(0,16),inventory=inventoryProfile(profile++),working=[];
        for(const program of programs){
            const swaps=[0,1,2];for(const swap of swaps)attempt(()=>dropCandidate(program,swap,inventory,rootId,args),{mechanism:'registered-drop-to-ground-receiver',program,swap},working,SEARCH_LIMITS.maximumGraphAttempts);
            if(selectQuartet(working)||working.length>=24||graphAttempts>=SEARCH_LIMITS.maximumGraphAttempts)break;
        }
        accept(working,rootId,'registered-drop-to-ground-receiver');dropRoots++;
        progress({kind:'long-drop-root',completed:dropRoots,candidates:entries.length,graphAttempts});
    }
    const allEntries=[...allValid.values()],capacity=capacityReservation(entries,history.aliases,allEntries.map(e=>e.facts));
    finite(entries);
    return{version:VERSION,rootSeed:SEED,limits:SEARCH_LIMITS,entries,unpooledEntries:allEntries.filter(e=>!seenLayouts.has(e.facts.layoutHash)),
        unmatched,rejected,enumeration,capacity,graphAttempts,
        selectionUsesLabels:false,gnnInvoked:false,physicalTrials:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
}

export function auditLongEntry(entry,args){
    const{version,candidateId,...body}=entry.candidate;
    requireValid(version===VERSION&&candidateId==='p52-'+fingerprint(body).slice(0,20),'candidate-hash');
    requireValid(stable(developmentEntry(entry.candidate,args))===stable(entry),'derived-geometry-or-facts-changed');
    return true;
}


