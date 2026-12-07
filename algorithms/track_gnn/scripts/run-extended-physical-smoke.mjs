import * as RAPIER from '../src/rapier.es.js';
import { readFileSync,existsSync,mkdirSync,realpathSync,renameSync } from 'node:fs';
import { resolve,dirname,relative,basename } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { root } from './run-balanced-physical-batch.mjs';
import { loadLongInputs,longGeometrySnapshot } from './prepare-long-matched-geometry.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { auditLongEntry } from './lib/long-matched-geometry.mjs';
import { stable,fingerprint,MECHANISMS } from './lib/extended-scope-data-protocol.mjs';
import { selectExtendedSmoke,SMOKE_VERSION } from './lib/extended-smoke-selection.mjs';
import { initializeChannelRapier } from './lib/physical-channel-rapier.mjs';
import { runExtendedDevelopmentTrial,validateExtendedDevelopmentRecord,extendedExecutionError,EXTENDED_RUNTIME_VERSION } from './lib/extended-development-rapier.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { createExtendedContract,EXTENDED_OBSERVER_VERSION,EXTENDED_SCOPE_VERSION,LABEL_SEMANTICS_VERSION } from '../assets/vendor/motion-design/ExtendedScopeObserver.js';

export const P52_SOURCE='output/long-matched-geometry/p52-v1/2d6379478a10934e';
export const P52_HASH='2d6379478a10934e76ea61ce8496759e7a801d5711b1ab3733db697089cd0cab';
export const P52_QA='output/long-matched-geometry-qa/p52-v1/2026-10-22T13-43-22-349Z';
const entry=fileURLToPath(import.meta.url),sources=()=>sourceTreeHashes(entry),need=(ok,why)=>{if(!ok)throw Error('P53-'+why);};
export const extendedSmokeSnapshot=()=>({old:longGeometrySnapshot(),p52:treeHashes(resolve(root,P52_SOURCE)),qa:treeHashes(resolve(root,P52_QA))});
const bulkPolicy='require-complete12-no-execution-errors-and-at-least-one-observed-capture-per-mechanism-before-recommending-bulk; no-success-rate-claim-from-small-smoke';
function verifyPinned(directory){
    const base=resolve(root,directory),m=read(resolve(base,'output-manifest.json'));
    for(const[f,h]of Object.entries(m.files))need(dirname(resolve(base,f))===base&&digest(readFileSync(resolve(base,f)))===h,'source-manifest:'+f);return m;
}
export function loadExtendedSmokeSource(){
    const manifest=verifyPinned(P52_SOURCE);verifyPinned(P52_QA);
    const context=read(resolve(root,P52_SOURCE,'context.json')),qa=read(resolve(root,P52_QA,'verification-report.json'));
    need(manifest.contextHash===P52_HASH&&digest(json(context))===P52_HASH,'source-context');
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===1517&&qa.capacityGatePassed&&qa.readyForTrainOnly12RoutePhysicsSmoke
        &&qa.oldDataModelsLabelsSplitsAndP47ThroughP51Unchanged&&qa.fullGenerationReproduced,'P52-QA-prerequisite');
    for(const[f,h]of Object.entries({...context.sourceHashes,...qa.sourceHashes}))need(digest(readFileSync(resolve(root,f)))===h,'source-code:'+f);
    need(digest(json(longGeometrySnapshot()))===context.protectedSnapshotSHA256,'old-protected-snapshot');
    const generation=read(resolve(root,P52_SOURCE,'generated-geometries.json')),reservation=read(resolve(root,P52_SOURCE,'capacity-reservation.json'));
    need(digest(json(generation))===context.generatedGeometrySHA256&&stable(reservation)===stable(generation.capacity),'source-candidates-or-roles');
    const selected=new Set(reservation.selectedCandidateIds),allRows=generation.entries.filter(e=>selected.has(e.candidate.candidateId));
    need(allRows.length===144&&allRows.every(e=>e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null),'source144-notrun');
    const base=loadLongInputs(),selection=selectExtendedSmoke(allRows,reservation);
    for(const row of selection.rows)auditLongEntry(Object.fromEntries(Object.entries(row).filter(([k])=>!['reservedRole','componentId','runIndex'].includes(k))),base.args);
    const assets=Object.fromEntries([...new Set(allRows.flatMap(e=>e.candidate.graph.entities.map(e=>e.modelName)))].sort()
        .map(m=>[m,digest(readFileSync(resolve(root,'assets/models/edited',m)))]));
    return{args:base.args,allRows,reservation,selection,assets,sourceContext:context};
}
export function extendedRuntimeOptions(state,row){
    need(row.reservedRole==='train-new'&&state.context.authorizedIds.includes(row.candidate.candidateId),'runtime-row-not-authorized');
    return{root,basinEvidence:state.args.basinEvidence,physicalContextHash:state.physicalContextHash,sourceContextHash:P52_HASH,reservedRole:'train-new'};
}
function makeLedger(state,verifyOnly=false){
    const byId=new Map(state.rows.map(r=>[r.candidate.candidateId,r])),cache=new Map();
    return new DurablePhysicalLedger({directory:resolve(state.output,'ledger'),contextHash:state.physicalContextHash,candidateIds:state.context.authorizedIds,
        verifyOnly,purpose:'fixed12-train-only-P52-extended-scope-real-smoke-P53',validateRecord:(record,id)=>{
            const row=byId.get(id);need(row&&record.candidateId===id,'result-not-authorized');const h=digest(json(record));
            if(cache.get(id)!==h){validateExtendedDevelopmentRecord(record,row.candidate,extendedRuntimeOptions(state,row));cache.set(id,h);}
        }});
}
const histogram=values=>values.reduce((m,v)=>(m[v]=(m[v]??0)+1,m),{});
const stats=values=>values.length?{count:values.length,min:Math.min(...values),max:Math.max(...values),mean:values.reduce((a,b)=>a+b,0)/values.length}:{count:0,min:null,max:null,mean:null};
export function extendedSmokeReport(state,records,projection){
    const valid=records.filter(r=>r.runStatus==='completed'),captured=valid.filter(r=>r.evaluation.captured),byId=new Map(records.map(r=>[r.candidateId,r]));
    const sourceIndex=state.allRows.map(row=>{const id=row.candidate.candidateId,r=byId.get(id),pending=projection.rows.find(p=>p.candidateId===id);
        return{candidateId:id,taskId:row.candidate.taskId,taskFamilyId:row.facts.taskFamilyId,routeFamilyId:row.facts.routeFamilyId,
            routeLineageId:row.facts.routeLineageId,structuralRootId:row.facts.structuralRootId,mechanism:row.facts.mechanism,
            reservedRole:state.reservation.candidateAssignments[id],selectedForSmoke:Boolean(pending),runStatus:pending?.runStatus??'not-run',
            captureLabel:r?.evaluation?.captureLabel??null,labelMask:r?.evaluation?.labelMask??false,evaluation:r?.evaluation??null,
            executionError:r?.executionError??null,formalTrainingEligible:false};});
    const byMechanism=Object.fromEntries(MECHANISMS.map(m=>{const subset=valid.filter(r=>state.rows.find(row=>row.candidate.candidateId===r.candidateId).facts.mechanism===m);
        return[m,{completed:subset.length,captured:subset.filter(r=>r.evaluation.captured).length,terminations:histogram(subset.map(r=>r.termination))}];}));
    const complete=valid.length===12,errors=projection.counts['execution-error']??0,unsupported=MECHANISMS.filter(m=>byMechanism[m].captured===0),
        bulkReady=complete&&!errors&&unsupported.length===0;
    const report={version:SMOKE_VERSION,physicalContextHash:state.physicalContextHash,sourceContextHash:P52_HASH,sourceTotal:144,
        plannedSmoke:12,completed:valid.length,captured:captured.length,captureRate:valid.length?captured.length/valid.length:null,
        smokeNotRun:projection.counts['not-run']??0,allSourceNotRun:sourceIndex.filter(r=>r.runStatus==='not-run').length,
        executionErrors:errors,interruptedUnresolved:projection.counts['interrupted-unresolved']??0,smokeComplete:complete,all144PhysicalComplete:false,
        byMechanism,terminations:histogram(valid.map(r=>r.termination)),observedEffectiveMotionTime:stats(valid.map(r=>r.evaluation.effectiveMotionTime)),
        successfulEffectiveMotionTime:stats(captured.map(r=>r.evaluation.effectiveMotionTime)),trajectoryLength:stats(valid.map(r=>r.evaluation.trajectoryLength)),
        trajectorySamples:valid.reduce((n,r)=>n+r.trajectory.length,0),
        failures:valid.filter(r=>!r.evaluation.captured).map(r=>({candidateId:r.candidateId,termination:r.termination,
            failureSequenceIndex:r.evaluation.failureSequenceIndex,firstUncompletedVisit:r.evaluation.firstUncompletedVisit,
            intermediateTransfer:r.evaluation.intermediateTransfer,lastSample:r.evaluation.lastSample})),
        perRoute:valid.map(r=>{const row=state.rows.find(e=>e.candidate.candidateId===r.candidateId);return{candidateId:r.candidateId,componentId:row.componentId,
            mechanism:row.facts.mechanism,functionalEntities:row.facts.functionalEntities,orderedVisits:row.facts.orderedVisits,
            captured:r.evaluation.captured,termination:r.termination,effectiveMotionTime:r.evaluation.effectiveMotionTime,
            trajectoryLength:r.evaluation.trajectoryLength,completedVisits:r.evaluation.visits?.filter(v=>v.exitStep!==null).length??null};}),
        gates:{selectedExactly12TrainBeforeLabels:true,twelveDistinctSourceComponents:true,sourceRoleReservationUnchanged:true,
            source144Preserved:true,recordOnlineOfflineReplayEqual:true,exactFrozenPhysics:true,realGlbTrimeshes:true,
            executionErrorsMasked:true,all12Complete:complete,noExecutionErrors:errors===0,allThreeMechanismsHaveObservedCapture:unsupported.length===0},
        sourceRoleCounts:{'train-new':72,'validation-new':36,'test-sealed-new':36},observerVersion:EXTENDED_OBSERVER_VERSION,
        scopeVersion:EXTENDED_SCOPE_VERSION,labelVersion:LABEL_SEMANTICS_VERSION,bulkReviewPolicy:bulkPolicy,mechanismsWithNoCapturedSmoke:unsupported,
        validationPhysicalLabelsRead:0,sealedTestPhysicalLabelsRead:0,modelTestOpened:false,oldLabelsReused:false,newGraphDatasetCreated:false,
        newModelsTrained:0,trainingEpochs:0,optimizerSteps:0,readyForTraining:false,readyForBulkPhysics:bulkReady,
        bulkPhysicsAuthorizedByThisStage:false,smallSmokeDoesNotProveModelAdvantage:true,formalTrainingEligible:false};
    return{report,sourceIndex};
}
function publish(state,ledger,projection,verifyOnly){
    const records=projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).map(r=>ledger.result(r.candidateId)),
        result=extendedSmokeReport(state,records,projection),files={'quality-report.json':json(result.report),'candidate-index.jsonl':result.sourceIndex.map(json).join('')},
        manifest={physicalContextHash:state.physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            resultEnvelopes:Object.fromEntries(records.map(r=>['ledger/results/'+r.candidateId+'.json',digest(readFileSync(ledger.file('results/'+r.candidateId+'.json')))]))};
    const h=digest(json(manifest)),directory=resolve(state.output,'reports',h);if(!verifyOnly)mkdirSync(directory,{recursive:true});
    for(const[f,c]of Object.entries({...files,'output-manifest.json':json(manifest)}))immutable(resolve(directory,f),c,verifyOnly);
    const pointer=json({physicalContextHash:state.physicalContextHash,reportDirectory:'reports/'+h,manifestSHA256:h}),target=resolve(state.output,'latest-report.json');
    if(verifyOnly)need(readFileSync(target,'utf8')===pointer,'report-pointer-changed');
    else if(!existsSync(target)||readFileSync(target,'utf8')!==pointer){const next=target+'.'+randomUUID()+'.next';immutable(next,pointer);renameSync(next,target);}
    return{reportDirectory:directory,...result};
}
export async function prepareExtendedSmoke(){
    const base=loadExtendedSmokeSource(),oldArtifacts=extendedSmokeSnapshot();await initializeChannelRapier();
    const selection=base.selection,context={version:SMOKE_VERSION,sourceDirectory:P52_SOURCE,sourceContextHash:P52_HASH,
        prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,P52_QA,'output-manifest.json'))),
        selectionSHA256:digest(json(selection)),sourceHashes:sources(),oldArtifacts,assetHashes:base.assets,
        basinSHA256:digest(json(base.args.basinEvidence)),geometryEvidenceContextHash:base.args.evidence.evidenceContextHash,physics:GENERAL_PHYSICS,
        runtimeVersion:EXTENDED_RUNTIME_VERSION,observerVersion:EXTENDED_OBSERVER_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,labelVersion:LABEL_SEMANTICS_VERSION,
        runtime:{node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()},
        candidateContexts:selection.rows.map(r=>({candidateId:r.candidate.candidateId,candidateArtifactSHA256:digest(json(r.candidate)),
            contractSHA256:fingerprint(createExtendedContract(r.candidate,base.args.basinEvidence).semanticInput),initialPosition:r.row.static.initialPosition,
            reservedRole:r.reservedRole,componentId:r.componentId})),
        authorizedIds:selection.rows.map(r=>r.candidate.candidateId),maxNewTrials:12,allSourceCandidates:144,
        bulkReviewPolicy:bulkPolicy,validationOrTestRunsAllowed:false,modelTestOpened:false,formalTrainingEligible:false};
    const physicalContextHash=digest(json(context)),output=resolve(root,'output/extended-physical-smoke/p53-v1',physicalContextHash.slice(0,16));
    need(stable(extendedSmokeSnapshot())===stable(oldArtifacts),'history-changed-during-prepare');mkdirSync(output,{recursive:true});
    const freezeFile=resolve(output,'freeze-record.json'),frozenAtUtc=existsSync(freezeFile)?read(freezeFile).frozenAtUtc:new Date().toISOString(),
        files={'context-manifest.json':json(context),'frozen-plan.json':json(selection),
            'freeze-record.json':json({physicalContextHash,frozenAtUtc,beforeAnyClaim:true,authorizedIds:context.authorizedIds,maxNewTrials:12,
                allTrainOnly:true,sourceRolesUnchanged:true,formalTrainingEligible:false})};
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c);
    immutable(resolve(output,'plan-manifest.json'),json({physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}));
    const state={...base,rows:selection.rows,context,physicalContextHash,output},ledger=makeLedger(state);
    return{output:relative(root,output).replaceAll('\\','/'),physicalContextHash,executedThisRun:0,...publish(state,ledger,ledger.recover().projection,false)};
}
export async function loadExtendedSmoke(directory){
    const allowed=realpathSync(resolve(root,'output/extended-physical-smoke/p53-v1')),output=realpathSync(resolve(root,directory));
    need(dirname(output)===allowed&&/^[a-f0-9]{16}$/.test(basename(output)),'directory-outside-scope');
    const context=read(resolve(output,'context-manifest.json')),physicalContextHash=digest(json(context)),manifest=read(resolve(output,'plan-manifest.json'));
    need(manifest.physicalContextHash===physicalContextHash&&output===resolve(allowed,physicalContextHash.slice(0,16)),'context-hash');
    for(const[f,h]of Object.entries(manifest.files))need(dirname(resolve(output,f))===output&&digest(readFileSync(resolve(output,f)))===h,'frozen-file-hash');
    need(stable(sources())===stable(context.sourceHashes)&&stable(extendedSmokeSnapshot())===stable(context.oldArtifacts),'source-or-history-changed');
    const base=loadExtendedSmokeSource(),selection=base.selection;await initializeChannelRapier();
    need(context.sourceDirectory===P52_SOURCE&&context.sourceContextHash===P52_HASH&&context.selectionSHA256===digest(json(selection))
        &&json(selection)===json(read(resolve(output,'frozen-plan.json')))&&stable(context.physics)===stable(GENERAL_PHYSICS)
        &&context.runtimeVersion===EXTENDED_RUNTIME_VERSION&&context.observerVersion===EXTENDED_OBSERVER_VERSION&&context.scopeVersion===EXTENDED_SCOPE_VERSION&&context.labelVersion===LABEL_SEMANTICS_VERSION
        &&context.basinSHA256===digest(json(base.args.basinEvidence))&&stable(context.assetHashes)===stable(base.assets)
        &&context.geometryEvidenceContextHash===base.args.evidence.evidenceContextHash&&context.bulkReviewPolicy===bulkPolicy
        &&context.maxNewTrials===12&&context.allSourceCandidates===144&&context.validationOrTestRunsAllowed===false&&context.modelTestOpened===false
        &&stable(context.authorizedIds)===stable(selection.rows.map(r=>r.candidate.candidateId))
        &&stable(context.runtime)===stable({node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()}),'plan-input-or-runtime-mismatch');
    const bindings=selection.rows.map(r=>({candidateId:r.candidate.candidateId,candidateArtifactSHA256:digest(json(r.candidate)),
        contractSHA256:fingerprint(createExtendedContract(r.candidate,base.args.basinEvidence).semanticInput),initialPosition:r.row.static.initialPosition,reservedRole:r.reservedRole,componentId:r.componentId}));
    need(stable(bindings)===stable(context.candidateContexts),'per-candidate-context');
    const freeze=read(freezeFile(output));need(freeze.physicalContextHash===physicalContextHash&&freeze.beforeAnyClaim&&freeze.allTrainOnly
        &&freeze.maxNewTrials===12&&stable(freeze.authorizedIds)===stable(context.authorizedIds)&&Number.isFinite(Date.parse(freeze.frozenAtUtc)),'freeze-record');
    return{...base,rows:selection.rows,context,physicalContextHash,output};
}
const freezeFile=output=>resolve(output,'freeze-record.json');
export async function runExtendedSmoke({directory,verifyOnly=false,maxNew=12,log=console.log,...extra}={}){
    need(directory&&typeof verifyOnly==='boolean'&&Number.isInteger(maxNew)&&maxNew>=1&&maxNew<=12&&typeof log==='function'&&!Object.keys(extra).length,'invalid-options');
    const state=await loadExtendedSmoke(directory),ledger=makeLedger(state,verifyOnly),recovered=ledger.recover();
    need(!recovered.projection.counts['interrupted-unresolved'],'unresolved-claim-needs-manual-audit-no-auto-rerun');
    const reusedThisRun=recovered.projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).length;let executedThisRun=0;
    if(!verifyOnly)for(const row of state.rows){const id=row.candidate.candidateId;
        if(existsSync(ledger.file('results/'+id+'.json'))){need(ledger.result(id).runStatus!=='execution-error','prior-error-needs-diagnosis');continue;}
        if(executedThisRun>=maxNew)break;
        need(stable(sources())===stable(state.context.sourceHashes),'source-changed-during-run');
        for(const[m,h]of Object.entries(state.context.assetHashes))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h,'asset-changed-during-run');
        const attempt=ledger.claim(id);need(attempt.status==='claimed','claim-refused');log('Rapier '+(row.runIndex+1)+'/12 '+id+' '+row.facts.mechanism+' train-new');
        let record;try{record=await runExtendedDevelopmentTrial(row.candidate,extendedRuntimeOptions(state,row));}
        catch(error){record=extendedExecutionError(row.candidate,extendedRuntimeOptions(state,row),error);}
        let projection;try{projection=ledger.commit(id,record,attempt.claim);}
        catch(error){immutable(resolve(state.output,id+'-unvalidated-'+randomUUID()+'.json'),json({record,error:error.stack??String(error)}));throw error;}
        executedThisRun++;publish(state,ledger,projection,false);log('saved '+(projection.counts.completed??0)+'/12; '+(record.termination??record.runStatus));
        need(record.runStatus!=='execution-error','execution-error-preserved-stop-for-diagnosis');
    }
    need(stable(extendedSmokeSnapshot())===stable(state.context.oldArtifacts),'history-changed');
    return{output:relative(root,state.output).replaceAll('\\','/'),physicalContextHash:state.physicalContextHash,executedThisRun,reusedThisRun,
        ...publish(state,ledger,ledger.projection(),verifyOnly)};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);let result;
    if(a.length===1&&a[0]==='--prepare-only')result=await prepareExtendedSmoke();
    else if(['--run','--verify-only'].includes(a[0])&&[3,5].includes(a.length)&&a[1]==='--directory'&&(a.length===3||a[3]==='--max-new'&&/^\d+$/.test(a[4])))
        result=await runExtendedSmoke({directory:a[2],verifyOnly:a[0]==='--verify-only',maxNew:a.length===5?Number(a[4]):12,log:v=>process.stderr.write(v+'\n')});
    else throw Error('P53-usage: --prepare-only | --run/--verify-only --directory DIR [--max-new 1..12]');
    console.log(JSON.stringify(result,null,2));
}catch(error){console.error(error.stack);process.exitCode=1;}}
