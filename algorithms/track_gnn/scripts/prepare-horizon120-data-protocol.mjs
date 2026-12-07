import { readFileSync,mkdirSync,existsSync,realpathSync } from 'node:fs';
import { resolve,relative,dirname } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadHorizonDiagnostic,horizonProtectedSnapshot,horizonRuntimeOptions } from './run-horizon120-diagnostic.mjs';
import { P52_SOURCE } from './run-extended-physical-smoke.mjs';
import { validateHorizonDiagnosticRecord } from './lib/horizon-diagnostic-rapier.mjs';
import { compareHorizonPair } from './lib/horizon-diagnostic-pairs.mjs';
import { developmentEntry } from './lib/long-matched-geometry.mjs';
import { extendedFacts } from './lib/extended-scope-geometry.mjs';
import { rawGlobalVector } from './lib/matched-time-geometry.mjs';
import { factAliases,componentsFor,auditReservation,hardPairs } from './lib/extended-scope-data-protocol.mjs';
import { createHorizonContract,DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { VERSION,DATA_VERSION,GRAPH_VERSION,buildProtocol,validateProtocol,qualifyDiagnosticReference,stable,fingerprint,ROLES,MECHANISMS,SEED } from './lib/horizon120-data-protocol.mjs';

export const P53B_DIRECTORY='output/horizon120-diagnostic/p53b-v1/f8be536d8fac1905';
export const P53B_HASH='f8be536d8fac19051669ea0dffdb19961065225a52e7ec69c56911f7ab770899';
export const P53B_QA='output/horizon120-diagnostic-qa/p53b-v1/2026-10-22T14-58-34-629Z';
const need=(ok,why)=>{if(!ok)throw Error('P54A-'+why);};
export const full120Snapshot=()=>({old:horizonProtectedSnapshot(),diagnostic120:treeHashes(resolve(root,P53B_DIRECTORY)),qa:treeHashes(resolve(root,P53B_QA))});
function pin(directory){const d=resolve(root,directory),m=read(resolve(d,'output-manifest.json'));
    for(const[f,h]of Object.entries(m.files))need(dirname(resolve(d,f))===d&&digest(readFileSync(resolve(d,f)))===h,'prerequisite-manifest:'+f);return m;}
export async function loadFull120Inputs(){
    pin(P53B_QA);const qa=read(resolve(root,P53B_QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===1598&&qa.readyForNewProtocolReview&&qa.newDiagnosticRunsCompleted===12
        &&qa.old60sDataModelsLabelsSplitsAndNew120sResultsUnchanged&&qa.allCheckedPrefixesByteIdentical,'prerequisite-QA');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'prerequisite-QA-source');
    const source=await loadHorizonDiagnostic(P53B_DIRECTORY);need(source.physicalContextHash===P53B_HASH,'source-physical-context');
    const pointer=read(resolve(source.output,'latest-report.json')),d=resolve(source.output,pointer.reportDirectory),m=pin(d);
    need(dirname(d)===resolve(source.output,'reports')&&digest(readFileSync(resolve(d,'output-manifest.json')))===pointer.manifestSHA256,'source-pointer');
    const report=read(resolve(d,'quality-report.json'));need(report.complete&&report.completed===12&&report.executionErrors===0,'source-incomplete');
    const records={},envelopeHashes={};
    for(const row of source.rows){const id=row.candidate.candidateId,f='ledger/results/'+id+'.json',bytes=readFileSync(resolve(source.output,f)),e=JSON.parse(bytes),
        {envelopeSHA256,...body}=e,claim=read(resolve(source.output,'ledger/claims',id+'.json'));
        need(digest(bytes)===m.resultEnvelopes[f]&&digest(json(body))===envelopeSHA256&&e.contextHash===P53B_HASH&&e.candidateId===id
            &&e.claimNonce===claim.nonce&&claim.contextHash===P53B_HASH&&claim.candidateId===id&&digest(json(e.record))===e.recordSHA256,'source-record-envelope');
        validateHorizonDiagnosticRecord(e.record,row.candidate,horizonRuntimeOptions(source,row));compareHorizonPair(source.parentRecords[id],e.record);
        records[id]=e.record;envelopeHashes[id]=digest(bytes);
    }
    const generation=read(resolve(root,P52_SOURCE,'generated-geometries.json')),allSourceFacts=[...generation.entries,...generation.unpooledEntries].map(e=>e.facts),
        closure=componentsFor(allSourceFacts),reservation=source.parent.reservation;
    need(stable(closure)===stable(reservation.components.map(({historicallyExposed,pools,...c})=>c)),'full1653-closure-proof');
    return{source,sourceRows:source.parent.allRows,reservation,closure,records,envelopeHashes,
        history:read(resolve(root,P52_SOURCE,'historical-static-exclusion-index.json'))};
}
export function protocolEntry(sourceEntry,role,args){
    need(ROLES.includes(role),'invalid-role');const fresh=developmentEntry(sourceEntry.candidate,args),contract=createHorizonContract(fresh.candidate,args.basinEvidence);
    need(stable(contract.nodes.map(n=>n.channelId))===stable(fresh.candidate.walk),'selected-ordered-ports');
    const row={...fresh.row,reservedRole:role,static:{...fresh.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...fresh.row.provenance,protocolVersion:VERSION,datasetVersion:DATA_VERSION,graphVersion:GRAPH_VERSION,
            observerVersion:HORIZON_OBSERVER_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,labelSemanticsVersion:HORIZON_LABEL_VERSION,
            source60GeometryRowSHA256:digest(json(sourceEntry.row)),candidateArtifactSHA256:digest(json(fresh.candidate)),
            admissionState:'not-admitted-prelabel-only',dataProtocolHashIsNotExecutionContextHash:true}};
    const result={candidate:fresh.candidate,row,release:fresh.release,expectedGlobalRaw:rawGlobalVector(row.static),
        spatialWalkFingerprint:fresh.spatialWalkFingerprint,contractSHA256:fingerprint(contract.semanticInput),formalTrainingEligible:false};
    result.facts=extendedFacts(result);
    need(stable(factAliases(result.facts))===stable(factAliases(sourceEntry.facts)),'changed-grouping-alias');
    need(result.facts.layoutHash===sourceEntry.facts.layoutHash&&result.facts.resourceHash===sourceEntry.facts.resourceHash,'changed-layout-or-resource');
    need(result.facts.taskContextHash!==sourceEntry.facts.taskContextHash&&result.facts.globalStaticFingerprint!==sourceEntry.facts.globalStaticFingerprint,'horizon-not-in-context-or-globals');
    return result;
}
export function physicalInputSignature(entry,source){
    const s=entry.row.static,first=s.visits[0],direction=[[1,0],[0,1],[-1,0],[0,-1]][first.inputDir];
    return fingerprint({candidateId:entry.row.candidateId,candidateArtifactSHA256:digest(json(entry.candidate)),physics:s.physics,
        initialPosition:s.initialPosition,initialVelocity:{x:direction[0]*s.physics.initialSpeedCells,y:0,z:direction[1]*s.physics.initialSpeedCells},
        observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        runtimeVersion:source.context.runtimeVersion,engineAndHost:source.context.runtime,basinSHA256:digest(json(s.basinEvidence)),
        geometryEvidenceContextHash:source.context.geometryEvidenceContextHash,
        usedAssetHashes:Object.fromEntries([...new Set(entry.candidate.graph.entities.map(e=>e.modelName))].sort().map(m=>[m,source.assets[m]])),
        contractSHA256:entry.contractSHA256});
}
export function referenceTarget(entry,source){const id=entry.row.candidateId;
    return{candidateId:id,reservedRole:entry.row.reservedRole,referenceKind:'P53B-fixed12-qualification-only',expectedPhysicalContextHash:P53B_HASH,
        expectedSourceContextHash:source.context.parentContextHash,expectedCandidateSHA256:digest(JSON.stringify(entry.candidate)),
        expectedEngineVersion:source.context.runtime.engine,initialPosition:entry.row.static.initialPosition};
}
export function executionTemplate(entries,eligibleIds){
    const references=new Set(eligibleIds),rows=[];
    for(const role of ROLES){
        const bins=[];
        for(const mechanism of MECHANISMS){const lengths=[...new Set(entries.filter(e=>e.row.reservedRole===role&&e.facts.mechanism===mechanism).map(e=>e.facts.functionalEntities))].sort((a,b)=>a-b);
            for(const length of lengths)bins.push(entries.filter(e=>e.row.reservedRole===role&&e.facts.mechanism===mechanism&&e.facts.functionalEntities===length)
                .sort((a,b)=>fingerprint([SEED,a.row.candidateId]).localeCompare(fingerprint([SEED,b.row.candidateId]))));}
        let added=true;while(added){added=false;for(const bin of bins)if(bin.length){const e=bin.shift();rows.push({candidateId:e.row.candidateId,reservedRole:role,
            mechanism:e.facts.mechanism,functionalEntities:e.facts.functionalEntities,proposedAction:references.has(e.row.candidateId)?'reference-qualification-only-not-imported':'needs-future-new-execution',
            expectedPhysicalContextHash:references.has(e.row.candidateId)?P53B_HASH:null,executionAuthorized:false});added=true;}}
    }
    return{version:VERSION,executionAuthorized:false,newTrialsAuthorized:0,executionContextForRemaining132:'not-frozen-this-stage',
        orderingUsesLabelsOrGnn:false,rows};
}
export async function prepareFull120Protocol({verifyOnly=false,...extra}={}){
    need(typeof verifyOnly==='boolean'&&!Object.keys(extra).length,'no-generation-physics-training-or-parameter-overrides');
    const before=full120Snapshot(),inputs=await loadFull120Inputs(),sources=sourceTreeHashes(fileURLToPath(import.meta.url)),protocol=buildProtocol();validateProtocol(protocol);
    const entries=inputs.sourceRows.map(e=>protocolEntry(e,inputs.reservation.candidateAssignments[e.row.candidateId],inputs.source.args)),
        facts=entries.map(e=>e.facts),audit=auditReservation(facts,inputs.reservation.candidateAssignments,inputs.history.aliases),
        byId=new Map(entries.map(e=>[e.row.candidateId,e])),pools=new Map();
    need(entries.length===144&&audit.targetCountsMet,'counts-or-role-audit');
    for(const e of entries){if(!pools.has(e.facts.poolId))pools.set(e.facts.poolId,[]);pools.get(e.facts.poolId).push(e);}
    const hardPairProofs=[];for(const[poolId,values]of pools){const ids=new Map(values.map(e=>[e.row.candidateId,e])),pairs=hardPairs(values.map(e=>e.facts))
        .filter(([a,b])=>ids.get(a).spatialWalkFingerprint!==ids.get(b).spatialWalkFingerprint);need(pairs.length>0,'spatial-hard-pair');hardPairProofs.push({poolId,pairs});}
    for(const component of inputs.reservation.components){const roles=new Set(component.candidateIds.map(id=>inputs.reservation.candidateAssignments[id]).filter(Boolean));
        need(roles.size<=1,'full-working-set-component-leakage');if([...roles].some(r=>r!=='train-new'))need(!component.historicallyExposed,'historical-holdout-exposure');}
    const qualified=inputs.source.rows.map(row=>{const id=row.candidate.candidateId,e=byId.get(id),target=referenceTarget(e,inputs.source),record=inputs.records[id],
        binding=inputs.source.context.candidateContexts.find(c=>c.candidateId===id);
        need(binding.candidateArtifactSHA256===digest(json(e.candidate))&&binding.contractSHA256===e.contractSHA256
            &&stable(binding.initialPosition)===stable(e.row.static.initialPosition)&&stable(inputs.source.context.physics)===stable(e.row.static.physics),'physical-input-binding-mismatch');
        return{...qualifyDiagnosticReference(record,target),target,physicalInputSignature:physicalInputSignature(e,inputs.source),
            sourceRecordEnvelope:P53B_DIRECTORY+'/ledger/results/'+id+'.json',sourceRecordEnvelopeSHA256:inputs.envelopeHashes[id],
            sourceEvaluationSHA256:digest(json(record.evaluation))};});
    need(qualified.length===12&&new Set(qualified.map(q=>q.candidateId)).size===12,'qualification-all12-required');
    const qualification={version:VERSION,eligibleReferences:12,actualLabelsAdmitted:0,sourceDiagnosticFlagsUnmodified:true,
        includesAllOriginalSuccessesAndFailures:true,selectionUsesLabels:false,records:qualified},template=executionTemplate(entries,qualified.map(q=>q.candidateId));
    const graphRows=entries.map(e=>({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})),
        bindings=entries.map(e=>({candidateId:e.row.candidateId,taskId:e.row.taskId,taskFamilyId:e.row.taskFamilyId,routeFamilyId:e.row.routeFamilyId,
            routeLineageId:e.row.routeLineageId,structuralRootId:e.row.structuralRootId,poolId:e.row.poolId,reservedRole:e.row.reservedRole,
            candidateArtifactSHA256:digest(json(e.candidate)),graphInputSHA256:digest(json(graphRows.find(r=>r.candidateId===e.row.candidateId))),
            physicalInputSignature:physicalInputSignature(e,inputs.source),initialPosition:e.row.static.initialPosition,
            proposedReferencePhysicalContextHash:qualified.some(q=>q.candidateId===e.row.candidateId)?P53B_HASH:null,
            runStatus:'not-run',labelMask:false,formalTrainingEligible:false}));
    const testProtection={version:VERSION,modelTestState:'not-opened',labelsCreated:0,physicalMetricsPublished:false,
        candidateIds:bindings.filter(r=>r.reservedRole==='test-sealed-new').map(r=>r.candidateId),
        requiredFutureLabelDestination:'separate-sealed-store',labelOpeningRequiresFrozenModelAndImmutableOpeningRecord:true,formalTrainingEligible:false};
    const report={version:VERSION,protocolFrozen:true,candidates:144,pools:pools.size,sourceWorkingSetComponents:inputs.closure.length,
        roleCounts:audit.actualCounts,componentCounts:audit.componentCounts,stratumCounts:audit.stratumCounts,
        realGeometryAndReleaseRebuilt:144,spatialHardPairsVerified:hardPairProofs.length,allGroupingAliasesAndFullClosurePreserved:true,
        eligibleDiagnosticReferences:12,actualLabelsAdmitted:0,newPhysicalTrials:0,all144ProtocolRowsNotRun:true,
        futureNewTrialsAfterAuthorizedReferenceAdmission:132,otherwiseNewTrials:144,graphDimensions:{node:29,edge:17,global:136},
        rawTensorParity:'pending-independent-QA',normalizationFitted:false,testLabelsCreated:0,modelTestOpened:false,
        runtimeForRemaining132:'future-execution-plan-not-frozen-no-runs-authorized',readyForBulkPhysics:false,readyForTraining:false,
        newModelsTrained:0,formalTrainingEligible:false};
    const codeHashes={...sources,...Object.fromEntries(['ml/horizon120_protocol_graph.py','ml/horizon120_protocol_dataset.py',
        'ml/extended_scope_graph.py','ml/unified_physical_graph.py'].map(f=>[f,digest(readFileSync(resolve(root,f)))]))},
        context={version:VERSION,protocolSHA256:digest(json(protocol)),sourceHashes:codeHashes,
            prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,P53B_QA,'output-manifest.json'))),
            parentPhysicalContextHash:P53B_HASH,vocabularySHA256:digest(readFileSync(resolve(root,'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4/vocabulary.json'))),
            fixedBindingsSHA256:digest(json(bindings)),qualificationSHA256:digest(json(qualification)),graphInputsSHA256:digest(graphRows.map(json).join('')),
            originalRoleAssignmentsSHA256:digest(json(inputs.reservation.candidateAssignments)),protectedSnapshotSHA256:digest(json(before)),
            physicalTrialsExecuted:0,actualLabelsAdmitted:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/horizon120-data-protocol/p54a-v1',contextHash.slice(0,16)),
        freeze=resolve(output,'freeze-record.json'),frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),
        files={'context.json':json(context),'protocol.json':json(protocol),'candidate-bindings.json':json(bindings),
            'diagnostic-reference-qualification.json':json(qualification),'execution-plan-template.json':json(template),
            'graph-inputs.jsonl':graphRows.map(json).join(''),'derived-facts.json':json(facts),
            'split-and-hard-pair-audit.json':json({audit,hardPairProofs,fullWorkingSetClosure:inputs.closure}),
            'test-protection.json':json(testProtection),'quality-report.json':json(report),'protected-before.json':json(before),
            'freeze-record.json':json({contextHash,frozenAtUtc,candidateIds:bindings.map(b=>b.candidateId),roleAssignmentsSHA256:context.originalRoleAssignmentsSHA256,
                physicalRunsAuthorized:0,labelsAdmitted:0,modelTestOpened:false,formalTrainingEligible:false})};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(full120Snapshot())===stable(before)&&stable(sourceTreeHashes(fileURLToPath(import.meta.url)))===stable(sources),'protected-data-or-code-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...report};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage: --prepare-only | --verify-only');
    console.log(JSON.stringify(await prepareFull120Protocol({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(error){console.error(error.stack);process.exitCode=1;}}
