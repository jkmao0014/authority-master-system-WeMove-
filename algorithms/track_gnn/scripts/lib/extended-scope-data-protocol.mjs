// P50 metadata protocol only. No candidate generation, Rapier, label reading or model execution.
import { buildProtocol as legacyProtocol, stable, finite, fingerprint, canonicalTurns, normalizedInventory,
    ROLES, MECHANISMS, SEED, labelMasks } from './matched-time-data-protocol.mjs';
export { stable, finite, fingerprint, canonicalTurns, normalizedInventory, ROLES, MECHANISMS, SEED, labelMasks };
export const VERSION='matched-time-two-layer-24-entity-protocol-p50-v1';
const need=(ok,reason)=>{if(!ok)throw Error('P50-'+reason);};

export function buildProtocol(){
    const p=structuredClone(legacyProtocol());
    p.version=VERSION;p.scope.functionalEntitiesIncludingMK=[6,24];
    p.scope.maximumVisitsIncludingMK=32; // The user approved entity scope, not an increase in visits or layers.
    p.scopeRevision={parentProtocolVersion:legacyProtocol().version,reason:'user-approved expansion after P49 novel-component capacity failure',
        onlyExperimentalScopeChange:{functionalEntityMaximum:{before:16,after:24}},
        placementLayersUnchanged:2,maximumVisitsUnchanged:32,physicsAndSuccessDefinitionUnchanged:true,
        oldProtocolArtifactsAndRolesPreserved:true,realGeometryFeasibilityNotProven:true};
    p.runtimeMigration={state:'not-implemented-protocol-only',legacyObserverEntityMaximum:16,legacyGraphCodecEntityMaximum:16,
        legacyCodeMustRemainUnchanged:true,newVersionedObserverRequired:true,newVersionedGraphCodecRequired:true,
        newGeometryAdapterRequired:true,newGraphGlobalMaximumMustBe24:true,
        oldGnnMayNotBeAssumedCompatible:true,clippingOrRenaming24As16Forbidden:true,
        noOldLabelsRequalified:true,newRuntimeHashAndSemanticReplayRequiredBeforePhysics:true};
    p.reservation.historicalExposureSources='P47 static history plus all admitted P48/P49 and quarantined P49 geometry; never sealed outcome records';
    p.runPlan.nextGate='versioned 24-entity geometry/observer/codec contracts, then bounded real-geometry four-route and novel-component preflight';
    p.runPlan.authorizedNow={candidatesGenerated:0,physicalTrials:0,trainingRuns:0,modelTestOpenings:0};
    return p;
}
export function validateProtocol(p){need(stable(p)===stable(buildProtocol()),'protocol-drift');return true;}

// Validation of derived metadata is not a GLB certificate or permission to execute physics.
export function validateFacts(f){
    finite(f);need(f&&typeof f==='object'&&!Array.isArray(f),'facts-object');
    for(const k of ['candidateId','taskFamilyId','routeFamilyId','routeLineageId','structuralRootId','poolId',
        'taskContextHash','resourceHash','layoutHash','globalStaticFingerprint'])need(typeof f[k]==='string'&&f[k].length>0,'facts-field:'+k);
    need(MECHANISMS.includes(f.mechanism),'facts-mechanism');canonicalTurns(f.turnWord);
    need(Number.isSafeInteger(f.functionalEntities)&&f.functionalEntities>=6&&f.functionalEntities<=24
        &&Number.isSafeInteger(f.orderedVisits)&&f.orderedVisits>=f.functionalEntities&&f.orderedVisits<=32,'facts-scope');
    need(Number.isSafeInteger(f.supportEntities)&&f.supportEntities>=0&&Number.isSafeInteger(f.plannedReusedEntities)
        &&f.plannedReusedEntities>=0&&f.plannedReusedEntities<=f.functionalEntities,'facts-count');
    need(typeof f.portChordProxyCells==='number'&&Number.isFinite(f.portChordProxyCells)&&f.portChordProxyCells>0,'facts-port-chord');
    need(f.usedInventory&&typeof f.usedInventory==='object'&&!Array.isArray(f.usedInventory),'facts-inventory');
    const used=normalizedInventory(f.usedInventory);
    need(used['MK.glb']===1&&used['1.glb']===f.supportEntities
        &&Object.entries(used).filter(([m])=>m!=='1.glb').reduce((s,[,n])=>s+n,0)===f.functionalEntities,'facts-entity-inventory-count');
    need(f.runStatus==='not-run'&&f.captureLabel===null&&f.labelMask===false&&f.formalTrainingEligible===false,'facts-not-prelabel');
    need(f.parentCandidateId===null||typeof f.parentCandidateId==='string'&&f.parentCandidateId.length>0,'facts-parent');return true;
}
export function factAliases(f){validateFacts(f);return['resource:'+f.resourceHash,'shape:'+canonicalTurns(f.turnWord),
    ...['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId'].map(k=>k+':'+f[k])];}
export function componentsFor(facts){
    const byId=new Map(),parent=new Map(),owners=new Map();for(const f of facts){validateFacts(f);need(!byId.has(f.candidateId),'duplicate-candidate');
        byId.set(f.candidateId,f);parent.set(f.candidateId,f.candidateId);}
    const find=id=>{const n=parent.get(id);if(n===id)return id;const r=find(n);parent.set(id,r);return r;};
    const union=(a,b)=>{a=find(a);b=find(b);if(a!==b)parent.set(a>b?a:b,a>b?b:a);};
    for(const f of facts){for(const alias of factAliases(f)){if(owners.has(alias))union(f.candidateId,owners.get(alias));else owners.set(alias,f.candidateId);}
        if(f.parentCandidateId){need(byId.has(f.parentCandidateId),'missing-parent-no-independent-child');union(f.candidateId,f.parentCandidateId);}}
    const grouped=new Map();for(const f of facts){const k=find(f.candidateId);if(!grouped.has(k))grouped.set(k,[]);grouped.get(k).push(f);}
    return[...grouped.values()].map(rows=>{rows.sort((a,b)=>a.candidateId<b.candidateId?-1:a.candidateId>b.candidateId?1:0);
        const aliases=[...new Set(rows.flatMap(factAliases))].sort();return{componentId:fingerprint(aliases),rankHash:fingerprint({rootSeed:SEED,aliases}),
            aliases,candidateIds:rows.map(f=>f.candidateId),primaryMechanism:MECHANISMS.find(m=>rows.some(f=>f.mechanism===m))};})
        .sort((a,b)=>a.rankHash<b.rankHash?-1:a.rankHash>b.rankHash?1:0);
}
export function hardPairs(pool){
    pool.forEach(validateFacts);const pairs=[];
    for(let i=0;i<pool.length;i++)for(let j=i+1;j<pool.length;j++){const a=pool[i],b=pool[j];
        if(['poolId','taskContextHash','resourceHash','functionalEntities','orderedVisits','supportEntities','plannedReusedEntities','globalStaticFingerprint']
            .every(k=>a[k]===b[k])&&stable(normalizedInventory(a.usedInventory))===stable(normalizedInventory(b.usedInventory))
            &&a.layoutHash!==b.layoutHash&&Math.abs(a.portChordProxyCells-b.portChordProxyCells)<=.05+1e-12)pairs.push([a.candidateId,b.candidateId].sort());}
    return pairs.sort((a,b)=>stable(a)<stable(b)?-1:stable(a)>stable(b)?1:0);
}
export function auditReservation(facts,assignments,historicalAliases=[]){
    need(facts.length>0,'empty-reservation');const components=componentsFor(facts),history=new Set(historicalAliases),byId=new Map(facts.map(f=>[f.candidateId,f]));
    need(Object.keys(assignments).length===facts.length&&Object.keys(assignments).every(id=>byId.has(id)),'assignment-correspondence');
    const pools=new Map();for(const f of facts){need(ROLES.includes(assignments[f.candidateId]),'invalid-role');need(!history.has('layout:'+f.layoutHash),'historical-layout-duplicate');
        if(!pools.has(f.poolId))pools.set(f.poolId,[]);pools.get(f.poolId).push(f);}
    for(const c of components){const roles=new Set(c.candidateIds.map(id=>assignments[id]));need(roles.size===1,'component-leakage');
        need([...roles][0]==='train-new'||!c.aliases.some(a=>history.has(a)),'historical-holdout-overlap');}
    for(const pool of pools.values()){
        need(pool.length===4&&new Set(pool.map(f=>f.layoutHash)).size===4,'four-distinct-layouts-required');
        need(new Set(pool.map(f=>f.taskContextHash)).size===1&&new Set(pool.map(f=>f.resourceHash)).size===1,'pool-context-mismatch');
        need(new Set(pool.map(f=>assignments[f.candidateId])).size===1,'pool-role-leakage');need(hardPairs(pool).length>0,'missing-hard-pair');}
    const actualCounts=Object.fromEntries(ROLES.map(r=>[r,facts.filter(f=>assignments[f.candidateId]===r).length]));
    const componentCounts=Object.fromEntries(ROLES.map(r=>[r,components.filter(c=>assignments[c.candidateIds[0]]===r).length]));
    const stratumCounts=Object.fromEntries(ROLES.map(r=>[r,Object.fromEntries(MECHANISMS.map(m=>[m,components.filter(c=>
        assignments[c.candidateIds[0]]===r&&c.primaryMechanism===m).length]))]));
    const t=buildProtocol().targetsNotActualCounts,targetCountsMet=stable(actualCounts)===stable(t.candidatesByRole)
        &&stable(componentCounts)===stable(t.componentsByRole)&&ROLES.every(r=>MECHANISMS.every(m=>stratumCounts[r][m]===t.primaryMechanismComponentsByRole[r]));
    return{candidateCount:facts.length,componentCount:components.length,matchedPools:pools.size,actualCounts,componentCounts,stratumCounts,targetCountsMet,
        prelabelMetadataAuditPassed:true,geometryEvidenceVerified:false,releaseAuditVerified:false,globalTensorParityVerified:false,
        physicalRunsAuthorized:0,readyForPhysics:false,formalTrainingEligible:false};
}
export function plannedSlots(){const p=buildProtocol(),rows=[];for(const role of ROLES)for(const mechanism of MECHANISMS)
    for(let i=0;i<p.targetsNotActualCounts.primaryMechanismComponentsByRole[role];i++)rows.push({slotId:'p50-slot-'+fingerprint([SEED,role,mechanism,i]).slice(0,16),
        role,mechanism,targetCandidateCount:4,candidateIds:[],componentId:null,actualCandidates:0,assignmentState:'planned-slot-not-real-family-reservation'});return rows;}
export function scopeReadiness(){return{metadataScope:[6,24],placementLayers:2,maximumVisitsIncludingMK:32,
    geometryAdapterReady:false,observerReadyForExpandedScope:false,graphCodecReadyForExpandedScope:false,
    legacyScopeMaximum:16,oldGnnCompatibleWithExpandedScopeProven:false,
    readyForGeometryGeneration:false,readyForPhysics:false,readyForTraining:false,physicalRunsAuthorized:0,formalTrainingEligible:false};}
