// P48: real frozen-port geometry only. Never imports/constructs a Rapier world.
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { createUnifiedContract } from '../../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';
import { GENERAL_PHYSICS } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { MK_BASIN_RULE } from '../../assets/vendor/motion-design/MkBasinCapture.js';
import { LOWER_LANDING_INTERFACE } from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import { enumerateComplexReturnLoops } from './complex-unified-preflight.mjs';
import { canonicalLoopTurns } from './structural-coverage-pilot.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { canonicalTurns, turnWord, fingerprint, stable, normalizedInventory, resourceFingerprint, layoutFingerprint,
    validateFacts, componentsFor, hardPairs, auditReservation, buildProtocol, MECHANISMS, SEED, finite } from './matched-time-data-protocol.mjs';

export const VERSION = 'matched-time-real-geometry-preflight-p48-v1';
export const LIMITS = Object.freeze({ returnTurns: [4, 6, 8, 10, 12], maximumOpenPrograms: 512,
    maximumDropPools: 24, maximumVariantsPerRecipe: 4, maximumCandidatesPerPoolWorkingSet: 32,
    workspace: { cols: 18, rows: 18, layers: 2 }, maxFunctional: 16, rootSeed: SEED });
const dirs = [[1,0],[0,1],[-1,0],[0,-1]], rotations = [0, Math.PI/2, Math.PI, -Math.PI/2];
const cmp = (a,b) => a < b ? -1 : a > b ? 1 : 0;
const requireValid = (ok, reason) => { if (!ok) throw Error('P48-recipe:' + reason); };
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
    return { '1.glb':16,'2.glb':8+index%6,'4.glb':16,'5.glb':Math.floor(index/6),'6.glb':4,
        '7.glb':16,'8.glb':16,'11.glb':2,'MK.glb':1 };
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

export function strictTaskContext(s) {
    const first=s.visits[0], d=dirs[first.inputDir];
    return { inventory:normalizedInventory(s.inventory), workspace:s.workspace, initialPosition:s.initialPosition,
        initialVelocity:[d[0]*s.physics.initialSpeedCells,0,d[1]*s.physics.initialSpeedCells],
        firstVisit:Object.fromEntries(['modelName','modeId','input','output','baseLayer','rotation','inputDir','outputDir'].map(k=>[k,first[k]])),
        physics:s.physics,basinRule:s.basinRule,objective:'successful-effective-motion-time',functionalEntityMaximum:16 };
}
// Keep the exact P44 raw-global ordering; the independent Python QA recomputes
// this through the unchanged P44 graph codec, without fitting any transforms.
export function rawGlobalVector(s) {
    const stock=Array.from({length:12},(_,i)=>(i+1)+'.glb').concat('MK.glb'), used=counts(s.entities.map(e=>e.modelName));
    const visits=counts(s.visits.map(v=>v.instanceId)), functional=s.entities.filter(e=>e.modelName!=='1.glb').length;
    const p=s.physics, r=s.basinRule, b=s.basinEvidence, d=dirs[s.visits[0].inputDir];
    const keys=['cellSize','gravityCells','friction','restitution','mass','radiusCells','initialSpeedCells','linearDamping','angularDamping','timeStep',
        'maxTime','stallWait','speedThreshold','gateHorizontalTolerance','gateHeightTolerance','captureRadius','captureHeightTolerance','startInsetCells','startRadiusLift'];
    return [s.workspace.cols,s.workspace.rows,s.workspace.layers,...stock.map(m=>s.inventory[m]??0),...stock.map(m=>used[m]??0),
        s.functionalEntityMaximum,functional,used['1.glb']??0,s.visits.length,Object.values(visits).filter(n=>n>1).length,
        functional/Math.max(1,Object.entries(s.inventory).filter(([m])=>m!=='1.glb').reduce((sum,[,n])=>sum+n,0)),
        ...keys.map(k=>p[k]),s.initialPosition.x,s.initialPosition.y,s.initialPosition.z,d[0]*p.initialSpeedCells,0,d[1]*p.initialSpeedCells,
        b.floorCellHeight,r.captureRadiusCells,r.captureHeightToleranceCells,r.floorContactToleranceCells,r.ballRadiusCells,b.boundary.length,
        ...b.boundary.flatMap(pair=>pair.map(v=>v/p.cellSize))];
}
export function spatialWalkFingerprint(s) {
    const point=p=>p?['x','y','z'].map(k=>Number(p[k].toFixed(6))):null;
    // Ignore model substitutions and mode naming: at least one hard pair must
    // genuinely change the visited spatial path, not only swap indistinguishable models.
    return fingerprint(s.visits.map(v=>[point(v.input),point(v.output),v.baseLayer]));
}

export function staticFacts(row, candidate) {
    const s=row.static, usage=counts(s.entities.map(e=>e.modelName)), visits=counts(s.visits.map(v=>v.instanceId));
    const vector=rawGlobalVector(s), word=turnWord(s.visits), resourceHash=resourceFingerprint({inventory:s.inventory,workspace:s.workspace,
        startModel:s.visits[0].modelName,startMode:s.visits[0].modeId});
    const fact={candidateId:row.candidateId,taskFamilyId:row.taskFamilyId,routeFamilyId:row.routeFamilyId,routeLineageId:row.routeLineageId,
        structuralRootId:row.structuralRootId,poolId:row.poolId,taskContextHash:fingerprint(strictTaskContext(s)),resourceHash,
        layoutHash:layoutFingerprint(candidate),globalStaticFingerprint:fingerprint(vector),mechanism:row.mechanism,turnWord:word,
        functionalEntities:s.entities.filter(e=>e.modelName!=='1.glb').length,orderedVisits:s.visits.length,supportEntities:usage['1.glb']??0,
        plannedReusedEntities:Object.values(visits).filter(n=>n>1).length,usedInventory:usage,
        portChordProxyCells:s.visits.reduce((sum,v)=>sum+(v.output?Math.hypot(...['x','y','z'].map(k=>v.output[k]-v.input[k])):0),0)
            +s.transitions.reduce((sum,t)=>{const a=s.visits[t.fromIndex].output,b=s.visits[t.toIndex].input;return sum+Math.hypot(...['x','y','z'].map(k=>b[k]-a[k]));},0),
        parentCandidateId:null,runStatus:'not-run',captureLabel:null,labelMask:false,formalTrainingEligible:false};
    validateFacts(fact); return fact;
}

export function createPreflightRow(candidate,args,releaseCache=new Map()) {
    const contract=createUnifiedContract(candidate,args.basinEvidence);
    const first=contract.nodes[0], releaseKey=fingerprint({entity: Object.fromEntries(['modelName','col','row','layer','rotation'].map(k=>[k,first.placement[k]])),
        modeId:first.modeId,input:first.input,physics:contract.physics});
    if(!releaseCache.has(releaseKey)) releaseCache.set(releaseKey,auditPhysicalRelease(candidate,args.root));
    const release={...releaseCache.get(releaseKey),candidateId:candidate.candidateId};
    requireValid(release.status==='reference-clearance-compatible','release-clearance-pending');
    const visits=[...contract.nodes,contract.end].map((n,index)=>({index,instanceId:n.instanceId,physicalChannelId:n.physicalChannelId,
        modelName:n.modelName,modeId:n.modeId,input:n.input,output:n.output??null,baseLayer:n.placement.layer,rotation:n.placement.rotation,
        inputDir:n.mode.inputTravelDir,outputDir:n.terminal?null:n.mode.outputDir,terminal:Boolean(n.terminal)}));
    const transitions=[...contract.semanticInput.transitions,{fromIndex:visits.length-2,toIndex:visits.length-1,type:'terminal-'+contract.transferType,
        hardConstraintPassed:contract.transferType==='contact'?true:null,requireAirborneThenReceiverContact:contract.transferType==='passive-flight',flightRegion:contract.terminalRegion}];
    const s={entities:candidate.graph.entities,visits,transitions,workspace:candidate.graph.workspace,inventory:candidate.graph.inventory,
        initialPosition:release.initialPosition,physics:contract.physics,basinEvidence:args.basinEvidence,basinRule:MK_BASIN_RULE,
        functionalEntityMaximum:16,noOutcomeDerivedInputs:true};
    const taskFamilyId='p48-task-'+resourceFingerprint({inventory:s.inventory,workspace:s.workspace,startModel:first.modelName,startMode:first.modeId}).slice(0,20);
    requireValid(candidate.taskFamilyId===taskFamilyId&&candidate.taskId===taskFamilyId+'-development','task-identity');
    const row={candidateId:candidate.candidateId,taskId:taskFamilyId+'-development',taskFamilyId,
        routeFamilyId:candidate.routeFamilyId,routeLineageId:candidate.routeLineageId,structuralRootId:candidate.structuralRootId,
        poolId:candidate.poolId,mechanism:candidate.mechanism,ancestry:null,reservedRole:'unassigned-before-capacity-and-labels',static:s,
        label:{runStatus:'not-run',evaluation:null,executionError:null},provenance:{candidateSHA256:fingerprint(candidate),releaseAuditKey:releaseKey,
            physicsVersion:contract.physics.version,observerVersion:contract.version,labelVersion:contract.labelVersion},formalTrainingEligible:false};
    const fact=staticFacts(row,candidate);
    return {candidate,row,facts:fact,globalRaw:rawGlobalVector(s),spatialWalkFingerprint:spatialWalkFingerprint(s),release,
        legacyRotationTranslationSignature:physicalLayoutSignature(candidate),
        geometryAudit:{geometryStatus:'registered-static-contract-accepted-dynamics-pending',geometryVerified:true,releaseVerified:true,
            flightIsNotCertifiedContact:transitions.filter(t=>t.requireAirborneThenReceiverContact).every(t=>t.hardConstraintPassed===null),
            physicsVerified:false,formalTrainingEligible:false}};
}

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
    return {version:VERSION,candidateId:'p48-'+fingerprint(saved).slice(0,20),...saved};
}

function returnCandidate(path,swap,mechanism,inventory,rootId,args) {
    const curveIndices=path.flatMap((p,i)=>p.from!==p.to&&i>1?[i]:[]);
    requireValid(swap===null||curveIndices.includes(swap),'swap-eligibility');
    const functional=path.map((p,i)=>entity('e'+i,i===0?'4.glb':i===1?'7.glb':p.drop?'11.glb':p.from===p.to?'4.glb':i===swap?'8.glb':'7.glb',p.col+3,p.row+3,1,p.from,p.to));
    const graph=graphFor(functional,inventory,args), upper=path.map((p,i)=>selected(graph,'e'+i,p.from,p.to));
    requireValid(upper.every(Boolean),'missing-upper');
    const lower4=graph.nodes.find(n=>n.instanceId==='e0'&&n.mode.entryLane==='middle'&&measuredPortConnection(upper.at(-1),n).ok);
    const lowerCurve=graph.nodes.find(n=>n.instanceId==='e1'&&n.mode.entryLane==='lower-high'&&lower4&&measuredPortConnection(lower4,n).ok);
    requireValid(lower4&&lowerCurve,'missing-reuse-ports');
    const source=lowerCurve,direction=source.mode.outputDir,[dx,dz]=dirs[direction];
    const landing=mechanism==='reuse-before-lower-ground-receiver';
    const tail=(landing?[[1,'receiver','4.glb'],[2,'ground-straight','2.glb'],[3,'mk','MK.glb']]:[[1,'mk','MK.glb']])
        .map(([offset,id,model])=>entity(id,model,source.placement.col+dx*offset,source.placement.row+dz*offset,0,direction,model==='MK.glb'?null:direction));
    requireValid(functional.length+tail.length<=16,'functional-scope');
    // Frozen interfaces forbid upper entities obstructing the receiver/MK column.
    requireValid(tail.every(t=>!functional.some(e=>e.col===t.col&&e.row===t.row)),'occupied-transfer-column');
    const completed=graphFor([...functional,...tail],inventory,args), nodes=[...upper,lower4,lowerCurve];
    if(landing) nodes.push(selected(completed,'receiver',direction,direction),selected(completed,'ground-straight',direction,direction));
    return makeCandidate(completed,nodes,selected(completed,'mk',direction,null),{poolId:rootId+':'+mechanism,rootId,mechanism,
        recipe:{kind:'from-scratch-bounded-return-geometry',path,swap,legacyStructuralRootRetained:true}},landing?nodes.length-3:null);
}

function dropCandidate(program,swap,inventory,rootId,args) {
    const {upperWord,lowerWord}=program, functional=[],wanted=[]; let col=3,row=3,direction=0,curve=0;
    const add=(model,layer,to)=>{
        const id='e'+functional.length; functional.push(entity(id,model,col,row,layer,direction,model==='MK.glb'?null:to));
        wanted.push({id,from:direction,to,terminal:model==='MK.glb'}); direction=to;col+=dirs[to][0];row+=dirs[to][1];
    };
    const turns=(word,layer)=>{ for(const c of word) add(curve++===swap?'8.glb':'7.glb',layer,(direction+(c==='R'?1:3))%4); };
    add('4.glb',1,0);turns(upperWord,1); requireValid(direction===0,'drop-east-only');
    add('11.glb',1,0);const intermediateAt=functional.length-1;
    add('4.glb',0,0);turns(lowerWord,0);add('4.glb',0,direction);add('MK.glb',0,direction);
    requireValid(functional.length<=16,'functional-scope');
    const receiver=functional[intermediateAt+1];
    requireValid(!functional.some(e=>e.layer===1&&e.col===receiver.col&&e.row===receiver.row),'occupied-transfer-column');
    const graph=graphFor(functional,inventory,args), nodes=wanted.map(w=>selected(graph,w.id,w.from,w.terminal?null:w.to));
    requireValid(nodes.every(Boolean),'missing-drop-channel');
    return makeCandidate(graph,nodes.slice(0,-1),nodes.at(-1),{poolId:rootId+':registered-drop-to-ground-receiver',rootId,
        mechanism:'registered-drop-to-ground-receiver',recipe:{kind:'from-scratch-registered-upper-lower-program',...program,swap}},intermediateAt);
}

export function enumerateOpenPrograms() {
    const words=n=>Array.from({length:2**n},(_,i)=>Array.from({length:n},(_,j)=>(i>>j)&1?'R':'L').join(''));
    const programs=[];
    for(const u of [2,4,6]) for(const upperWord of words(u)) {
        if([...upperWord].reduce((d,c)=>(d+(c==='R'?1:3))%4,0)!==0)continue;
        for(let l=2;l<=6&&u+l<=10;l++) for(const lowerWord of words(l)) programs.push({upperWord,lowerWord});
    }
    // Bound first by round-robin canonical shape, so one common shape cannot consume every attempt.
    const groups=new Map(); for(const p of programs){const k=canonicalTurns(p.upperWord+p.lowerWord);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(p);}
    const keys=[...groups.keys()].sort((a,b)=>cmp(fingerprint([SEED,a]),fingerprint([SEED,b])));
    for(const g of groups.values())g.sort((a,b)=>cmp(fingerprint([SEED,a]),fingerprint([SEED,b])));
    const chosen=[]; let round=0;
    while(chosen.length<LIMITS.maximumOpenPrograms){let added=0;for(const k of keys){const p=groups.get(k)[round];if(p){chosen.push(p);added++;if(chosen.length===LIMITS.maximumOpenPrograms)break;}}if(!added)break;round++;}
    return {programs:chosen,totalPrograms:programs.length,canonicalShapes:groups.size};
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

export function capacityReservation(entries,historicalAliases) {
    const facts=entries.map(e=>e.facts), components=componentsFor(facts), history=new Set(historicalAliases), byId=new Map(entries.map(e=>[e.facts.candidateId,e]));
    const eligible=components.map(c=>{
        const rows=c.candidateIds.map(id=>byId.get(id)), pools=new Map();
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

export function generateMatchedGeometry(args,history,{progress=()=>{}}={}) {
    const historySet=new Set(history.aliases), oldSignatures=new Set((args.geometryHistory??args.historical).map(physicalLayoutSignature));
    const releaseCache=new Map(), entries=[],rejected=[],enumeration=[],groups=new Map(), seenLayouts=new Set();
    const reject=(recipe,error)=>{
        const message=String(error.message??error);
        const expected=/^(P48-recipe:|P23-observer:|P25-observer:|P33-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(message);
        if(!expected)throw error;
        rejected.push({recipeHash:fingerprint(recipe),reason:message,kind:'geometry-preflight-rejection-not-physical-failure'});
    };
    function attempt(factory,recipe,working){try{const c=factory(),e=createPreflightRow(c,args,releaseCache);
        if(historySet.has('layout:'+e.facts.layoutHash)||oldSignatures.has(e.legacyRotationTranslationSignature)){
            rejected.push({recipeHash:fingerprint(recipe),reason:'historical-layout-duplicate',kind:'geometry-preflight-rejection-not-physical-failure'});return;}
        if(!working.some(x=>x.facts.layoutHash===e.facts.layoutHash))working.push(e);
    }catch(error){reject(recipe,error);}}
    function accept(working){const chosen=selectQuartet(working);if(!chosen)return false;
        requireValid(chosen.every(e=>!seenLayouts.has(e.facts.layoutHash)),'duplicate-across-pools');
        for(const e of chosen){seenLayouts.add(e.facts.layoutHash);entries.push(e);} return true;}
    for(const turns of LIMITS.returnTurns){const found=enumerateComplexReturnLoops(turns);enumeration.push({kind:'bounded-return',turns,expanded:found.expanded,paths:found.paths.length});
        for(const path of found.paths){const word=path.filter(p=>p.from!==p.to).map(p=>(p.to-p.from+4)%4===1?'R':'L').join('');
            const key=canonicalLoopTurns(word);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(path);}}
    let profile=0;
    for(const [shape,paths] of [...groups].sort(([a],[b])=>cmp(a,b))){
        // Keep P41's broader upper-loop identity. A different full turn suffix
        // must not launder an already exposed parent template into a new holdout.
        const rootId='p41-root-'+hash(['straight-fed-curved-return',shape]).slice(0,16), inventory=inventoryProfile(profile++);
        const sorted=paths.sort((a,b)=>cmp(fingerprint([SEED,a]),fingerprint([SEED,b])));
        for(const mechanism of ['straight-fed-curved-return','reuse-before-lower-ground-receiver']){
            const working=[];
            for(const path of sorted){if(mechanism==='reuse-before-lower-ground-receiver'&&path.length+3>16)continue;
                const swaps=path.flatMap((p,i)=>i>1&&p.from!==p.to?[i]:[]).slice(0,3).concat(null);
                for(const swap of swaps)attempt(()=>returnCandidate(path,swap,mechanism,inventory,rootId,args),{mechanism,path,swap},working);
                if(selectQuartet(working)||working.length>=LIMITS.maximumCandidatesPerPoolWorkingSet)break;}
            if(!accept(working))rejected.push({rootId,mechanism,reason:'no-four-distinct-path-matched-quartet-in-bounded-return-pool',kind:'pool-capacity-deficit'});
        }
        progress({kind:'return-root',completed:profile,roots:groups.size,candidates:entries.length});
    }
    const open=enumerateOpenPrograms(),programGroups=new Map();
    for(const p of open.programs){const key=canonicalTurns(p.upperWord+p.lowerWord);if(!programGroups.has(key))programGroups.set(key,[]);programGroups.get(key).push(p);}
    let dropPools=0,attemptedPrograms=0;
    for(const [shape,programs] of programGroups){if(dropPools>=LIMITS.maximumDropPools)break;
        const rootId='p48-open-root-'+fingerprint(shape).slice(0,16), inventory=inventoryProfile(profile++),working=[];
        for(const program of programs){attemptedPrograms++;const swaps=Array.from({length:Math.min(4,program.upperWord.length+program.lowerWord.length)},(_,i)=>i);
            for(const swap of swaps)attempt(()=>dropCandidate(program,swap,inventory,rootId,args),{mechanism:'registered-drop-to-ground-receiver',program,swap},working);
            if(selectQuartet(working)||working.length>=LIMITS.maximumCandidatesPerPoolWorkingSet)break;}
        if(accept(working))dropPools++;else rejected.push({rootId,mechanism:'registered-drop-to-ground-receiver',reason:'no-four-distinct-path-matched-quartet-in-bounded-open-pool',kind:'pool-capacity-deficit'});
        progress({kind:'open-root',profiles:profile,dropPools,candidates:entries.length});
    }
    enumeration.push({kind:'open-upper-lower-programs',total:open.totalPrograms,selectedBudget:open.programs.length,
        coarseShapeClasses:open.canonicalShapes,attemptedPrograms,acceptedDropPools:dropPools});
    requireValid(entries.length>0,'no-real-geometries'); finite(entries);
    const capacity=capacityReservation(entries,history.aliases);
    return {version:VERSION,rootSeed:SEED,limits:LIMITS,entries,enumeration,rejected,capacity,
        releaseAuditUniqueContexts:releaseCache.size,selectionUsesLabels:false,gnnInvoked:false,physicalTrials:0,trainingRuns:0,
        modelTestOpened:false,formalTrainingEligible:false};
}

export function auditMatchedEntry(entry,args) {
    const c=entry.candidate,{version,candidateId,...body}=c;
    requireValid(version===VERSION&&candidateId==='p48-'+fingerprint(body).slice(0,20),'candidate-hash');
    const rebuilt=buildNonuniformPhysicalGraph({entities:c.graph.entities,inventory:c.graph.inventory,workspace:c.graph.workspace},args.evidence);
    requireValid(stable(JSON.parse(JSON.stringify(rebuilt)))===stable(c.graph),'frozen-graph-rebuild');
    const fresh=createPreflightRow(c,args,new Map());
    requireValid(stable(fresh)===stable(entry),'derived-facts-or-geometry-changed'); return true;
}
