// P54-F metadata review only: no candidate construction, labels, model or physics execution.
import { fingerprint,stable,hardPairs,MECHANISMS } from './extended-scope-data-protocol.mjs';
export const VERSION='horizon120-coverage-source-p54f-v1';
export const SEED=20261023;
const need=(ok,why)=>{if(!ok)throw Error('P54F-'+why);};

export function describeStatic(entry){
    const s=entry.row.static,visits=s.visits,entities=s.entities;
    const stock={},counts={};for(const e of entities)stock[e.modelName]=(stock[e.modelName]??0)+1;
    for(const v of visits)counts[v.instanceId]=(counts[v.instanceId]??0)+1;
    let firstTurn=null,turns=0,longest=0,same=0,alternating=0,maxSame=0,maxAlternating=0,previous=null;
    const signs=[];
    for(const v of visits){
        const difference=v.outputDir===null?0:(v.outputDir-v.inputDir+4)%4;
        const sign=difference===1?'R':difference===3?'L':difference===2?'U':null;
        signs.push(sign);
        if(sign){turns++;firstTurn??=v.index;longest++;same=sign===previous?same+1:1;
            alternating=previous&&previous!==sign?alternating+1:1;previous=sign;
            maxSame=Math.max(maxSame,same);maxAlternating=Math.max(maxAlternating,alternating);
        }else{longest=0;same=0;alternating=0;previous=null;}
    }
    const run=signs.reduce((a,x)=>{a.current=x?a.current+1:0;a.max=Math.max(a.max,a.current);return a;},{current:0,max:0});
    const functional=entities.filter(e=>e.modelName!=='1.glb').length;
    need(functional===entry.facts.functionalEntities&&visits.length===entry.facts.orderedVisits,'static-count-mismatch');
    const reuse=entities.filter(e=>counts[e.instanceId]>1);
    return{functionalEntities:functional,supportEntities:stock['1.glb']??0,totalPhysicalEntities:entities.length,
        orderedVisits:visits.length,plannedReusedEntities:reuse.length,
        usedInventory:stock,startModel:visits[0].modelName,startMode:visits[0].modeId,
        reusedModels:[...new Set(reuse.map(e=>e.modelName))].sort(),turns,turnDensity:turns/visits.length,
        firstTurnIndex:firstTurn,maximumConsecutiveTurns:run.max,maximumSameDirectionTurns:maxSame,
        maximumAlternatingTurns:maxAlternating,quarterTurnWord:signs.filter(Boolean).join(''),
        usedLayers:[...new Set(entities.map(e=>e.layer))].sort(),
        routeLayerChanges:visits.slice(1).filter((v,i)=>v.baseLayer!==visits[i].baseLayer).length,
        registeredAirborneTransitions:s.transitions.filter(t=>t.requireAirborneThenReceiverContact).length,
        sourceObservationHorizon:s.physics.maxTime,
        note:'static descriptors, not physics results; totalPhysicalEntities includes support blocks'};
}

export function classifyComponent(component,assignments,historyAliases){
    const roles=[...new Set(component.candidateIds.map(id=>assignments[id]).filter(Boolean))];
    need(roles.length<=1,'full-component-role-leakage');
    const historical=component.aliases.some(a=>historyAliases.has(a));
    need(historical===component.historicallyExposed,'historical-exposure-flag');
    return{oldRole:roles[0]??null,historicallyExposed:historical,
        reserveClass:roles[0]==='train-new'?'same-train-component-reserve':
            roles[0]==='validation-new'?'old-validation-component-excluded':
            roles[0]==='test-sealed-new'?'old-test-component-excluded':
            historical?'historical-exposure-quarantine':'unused-unexposed-component'};
}

export function selectFour(rows){
    if(rows.length<4)return null;
    const byId=new Map(rows.map(r=>[r.candidateId,r]));
    const pairs=hardPairs(rows.map(r=>r.facts)).filter(([a,b])=>byId.get(a).spatialWalkFingerprint!==byId.get(b).spatialWalkFingerprint
        &&byId.get(a).globalRawSHA256===byId.get(b).globalRawSHA256)
        .sort((a,b)=>fingerprint([SEED,a]).localeCompare(fingerprint([SEED,b])));
    for(const pair of pairs){
        const anchor=byId.get(pair[0]);const possible=rows.filter(r=>r.globalRawSHA256===anchor.globalRawSHA256
            &&r.facts.taskContextHash===anchor.facts.taskContextHash&&r.facts.resourceHash===anchor.facts.resourceHash)
            .sort((a,b)=>fingerprint([SEED,a.candidateId]).localeCompare(fingerprint([SEED,b.candidateId])));
        const selected=pair.map(id=>byId.get(id));const layouts=new Set(selected.map(r=>r.facts.layoutHash));
        for(const row of possible)if(selected.length<4&&!layouts.has(row.facts.layoutHash)){
            selected.push(row);layouts.add(row.facts.layoutHash);
        }
        if(selected.length===4)return{candidateIds:selected.map(r=>r.candidateId),prelabelSpatialPair:pair,
            globalRawSHA256:anchor.globalRawSHA256,sourceTaskContextHash:anchor.facts.taskContextHash};
    }
    return null;
}

export function proposeSupplement(index){
    const groups=new Map();
    for(const row of index){
        if(row.alreadySelectedInP54A||!['same-train-component-reserve','unused-unexposed-component'].includes(row.reserveClass))continue;
        const key=row.componentId+'|'+row.facts.poolId;
        if(!groups.has(key))groups.set(key,[]);groups.get(key).push(row);
    }
    const capacity=[];
    for(const rows of groups.values()){
        const four=selectFour(rows);if(!four)continue;
        capacity.push({componentId:rows[0].componentId,poolId:rows[0].facts.poolId,mechanism:rows[0].facts.mechanism,
            reserveClass:rows[0].reserveClass,availableCandidates:rows.length,...four});
    }
    const rank=g=>fingerprint([SEED,g.componentId,g.poolId]);
    capacity.sort((a,b)=>rank(a).localeCompare(rank(b)));
    const selected=[],occupied=new Set(),deficits=[];
    // Holdouts first, then training. Never borrow old validation/test/historical groups.
    for(const role of ['proposed-independent-validation','proposed-train-extension'])for(const mechanism of MECHANISMS){
        const target=role==='proposed-independent-validation'?3:6;
        const options=capacity.filter(g=>g.mechanism===mechanism&&!occupied.has(g.componentId)
            &&(role==='proposed-train-extension'||g.reserveClass==='unused-unexposed-component'))
            .sort((a,b)=>role==='proposed-train-extension'?
                Number(a.reserveClass!=='same-train-component-reserve')-Number(b.reserveClass!=='same-train-component-reserve')||rank(a).localeCompare(rank(b)):
                rank(a).localeCompare(rank(b)));
        const chosen=[];
        for(const g of options)if(chosen.length<target&&!occupied.has(g.componentId)){
            occupied.add(g.componentId);chosen.push(g);selected.push({...g,proposedRole:role});
        }
        deficits.push({proposedRole:role,mechanism,targetPools:target,actualPools:chosen.length,missingPools:target-chosen.length});
    }
    const byId=new Map(index.map(r=>[r.candidateId,r]));
    const rows=selected.flatMap(g=>g.candidateIds.map(candidateId=>({candidateId,componentId:g.componentId,poolId:g.poolId,
        mechanism:g.mechanism,proposedRole:g.proposedRole,previousComponentRole:byId.get(candidateId).oldRole,
        sourceReserveClass:g.reserveClass,sourceLayoutHash:byId.get(candidateId).facts.layoutHash,
        functionalEntities:byId.get(candidateId).descriptor.functionalEntities,sourceObservationHorizon:byId.get(candidateId).descriptor.sourceObservationHorizon,
        targetObservationHorizon:120,runStatus:'not-run',evaluation:null,labelMask:false,
        admissionStatus:'proposal-only-needs-new-120s-rebuild-and-geometry-QA',executionAuthorized:false,formalTrainingEligible:false})));
    const smoke=[];
    for(const mechanism of MECHANISMS)for(const group of selected.filter(g=>g.proposedRole==='proposed-train-extension'&&g.mechanism===mechanism).slice(0,2)){
        for(const candidateId of group.prelabelSpatialPair)smoke.push(rows.find(r=>r.candidateId===candidateId));
    }
    const complete=deficits.every(d=>d.missingPools===0)&&rows.length===108&&smoke.length===12;
    return{version:VERSION,seed:SEED,targets:{additionalTrainingRoutes:72,newIndependentValidationRoutes:36,trainOnlySmoke:12},
        capacityGroups:capacity,selectedGroups:selected,proposedRows:rows,smokeRows:smoke,deficits,capacityComplete:complete,
        selectionUsesPhysicalLabels:false,selectionUsesGnnScores:false,candidatesGenerated:0,physicalRunsAuthorized:0,trainingRunsAuthorized:0,
        oldValidationRole:'historical-diagnostics-only; not moved into training',
        oldSealedTestRole:'keep frozen, do not read outcomes, exclude entire components',
        requiredNextStep:'new versioned 120s physical contract and real GLB/port/global-parity QA before any trial',
        readyForPhysics:false,readyForTraining:false,formalTrainingEligible:false};
}
