import * as RAPIER from '../src/rapier.es.js';
import { readFileSync,existsSync,mkdirSync,realpathSync,renameSync } from 'node:fs';
import { resolve,dirname,relative,basename } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { root } from './run-balanced-physical-batch.mjs';
import { loadExtendedSmoke,extendedSmokeSnapshot,extendedRuntimeOptions } from './run-extended-physical-smoke.mjs';
import { validateExtendedDevelopmentRecord } from './lib/extended-development-rapier.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,fingerprint,MECHANISMS } from './lib/extended-scope-data-protocol.mjs';
import { initializeChannelRapier } from './lib/physical-channel-rapier.mjs';
import { runHorizonDiagnosticTrial,validateHorizonDiagnosticRecord,horizonExecutionError,HORIZON_RUNTIME_VERSION } from './lib/horizon-diagnostic-rapier.mjs';
import { compareHorizonPair } from './lib/horizon-diagnostic-pairs.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { createHorizonContract,DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { GENERAL_PHYSICS } from '../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

export const VERSION='fixed12-train-only120s-horizon-diagnostic-p53b-v1';
export const P53_DIRECTORY='output/extended-physical-smoke/p53-v1/f7ae71b8025e9612';
export const P53_HASH='f7ae71b8025e9612e85c1ca8fee75aabd489c8b649aa7dd8e01d764a61b68d4a';
export const P53_QA='output/extended-physical-smoke-qa/p53-v1/2026-10-22T14-33-16-318Z';
const need=(ok,why)=>{if(!ok)throw Error('P53B-'+why);},entry=fileURLToPath(import.meta.url),sources=()=>sourceTreeHashes(entry);
export const horizonProtectedSnapshot=()=>({old:extendedSmokeSnapshot(),p53:treeHashes(resolve(root,P53_DIRECTORY)),qa:treeHashes(resolve(root,P53_QA)),
    diagnostic60:treeHashes(resolve(root,'output/extended-physical-smoke-diagnosis/p53-v1/5a7a75c7c4080559'))});
const authorization={source:'direct-user-agreement-to-120s-train-only-diagnostic',allowedCandidates:'exact-same-frozen12-P53-training-candidates',
    allowedNumericalPhysicsChange:{maxTime:{before:60,after:120}},otherPhysicsOverridesAllowed:false,
    validationOrTestRunsAllowed:false,bulkRunsAllowed:false,trainingAllowed:false,oldLabelsMayBeRewritten:false};
function pin(directory){const d=resolve(root,directory),m=read(resolve(d,'output-manifest.json'));
    for(const[f,h]of Object.entries(m.files))need(dirname(resolve(d,f))===d&&digest(readFileSync(resolve(d,f)))===h,'parent-manifest:'+f);return m;}
export async function loadHorizonParent(){
    pin(P53_QA);const qa=read(resolve(root,P53_QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===1558&&qa.physicalSmokeComplete&&qa.physicalRunsCompleted===12
        &&qa.oldDataModelsLabelsSplitsAndP47ThroughP52AndNewPhysicalResultsUnchanged,'P53-prerequisite-QA');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'parent-QA-code-drift');
    const parent=await loadExtendedSmoke(P53_DIRECTORY);need(parent.physicalContextHash===P53_HASH&&parent.rows.length===12,'parent-context-or-count');
    const pointer=read(resolve(parent.output,'latest-report.json')),reportDir=resolve(parent.output,pointer.reportDirectory);
    need(dirname(reportDir)===resolve(parent.output,'reports')&&digest(readFileSync(resolve(reportDir,'output-manifest.json')))===pointer.manifestSHA256,'parent-report-pointer');
    const manifest=pin(reportDir),physical=read(resolve(reportDir,'quality-report.json'));
    need(physical.completed===12&&physical.executionErrors===0&&physical.allSourceNotRun===132,'parent-incomplete');
    const records={},envelopeHashes={};
    for(const row of parent.rows){const id=row.candidate.candidateId,f='ledger/results/'+id+'.json',bytes=readFileSync(resolve(parent.output,f)),envelope=JSON.parse(bytes),
        {envelopeSHA256,...body}=envelope,claim=read(resolve(parent.output,'ledger/claims',id+'.json'));
        need(row.reservedRole==='train-new'&&manifest.resultEnvelopes[f]===digest(bytes)&&digest(json(body))===envelopeSHA256
            &&envelope.contextHash===P53_HASH&&envelope.candidateId===id&&envelope.claimNonce===claim.nonce&&claim.contextHash===P53_HASH
            &&claim.candidateId===id&&digest(json(envelope.record))===envelope.recordSHA256,'parent-envelope-or-claim');
        validateExtendedDevelopmentRecord(envelope.record,row.candidate,extendedRuntimeOptions(parent,row));
        need(envelope.record.runStatus==='completed','parent-execution-error');records[id]=envelope.record;envelopeHashes[id]=digest(bytes);
        const c=createHorizonContract(row.candidate,parent.args.basinEvidence);need(c.physics.maxTime===120,'new-horizon');
    }
    const omit=p=>Object.fromEntries(Object.entries(p).filter(([k])=>!['version','labelVersion','maxTime'].includes(k)));
    need(stable(omit(GENERAL_PHYSICS))===stable(omit(DIAGNOSTIC_PHYSICS)),'unapproved-physical-difference');
    return{parent,rows:parent.rows,parentRecords:records,parentEnvelopeHashes:envelopeHashes,args:parent.args,assets:parent.assets,parentReport:physical};
}
export function horizonRuntimeOptions(state,row){
    need(row.reservedRole==='train-new'&&state.context.authorizedIds.includes(row.candidate.candidateId),'unauthorized-candidate');
    return{root,basinEvidence:state.args.basinEvidence,physicalContextHash:state.physicalContextHash,sourceContextHash:P53_HASH,reservedRole:'train-new'};
}
function ledgerFor(state,verifyOnly=false){const byId=new Map(state.rows.map(r=>[r.candidate.candidateId,r])),cache=new Map();
    return new DurablePhysicalLedger({directory:resolve(state.output,'ledger'),contextHash:state.physicalContextHash,candidateIds:state.context.authorizedIds,
        verifyOnly,purpose:'same12-train-only120s-diagnostic-P53B-not-full144-labeling',validateRecord:(record,id)=>{
            const row=byId.get(id);need(row,'record-not-authorized');const h=digest(json(record));if(cache.get(id)!==h){
                validateHorizonDiagnosticRecord(record,row.candidate,horizonRuntimeOptions(state,row));
                if(record.runStatus==='completed')compareHorizonPair(state.parentRecords[id],record);cache.set(id,h);}
        }});
}
const histogram=values=>values.reduce((m,v)=>(m[v]=(m[v]??0)+1,m),{}),stats=values=>values.length?
    {count:values.length,min:Math.min(...values),max:Math.max(...values),mean:values.reduce((a,b)=>a+b,0)/values.length}:{count:0,min:null,max:null,mean:null};
export function horizonReport(state,records,projection){
    const valid=records.filter(r=>r.runStatus==='completed'),captured=valid.filter(r=>r.evaluation.captured),
        pairs=valid.map(r=>({...compareHorizonPair(state.parentRecords[r.candidateId],r),
            mechanism:state.rows.find(row=>row.candidate.candidateId===r.candidateId).facts.mechanism,
            functionalEntities:state.rows.find(row=>row.candidate.candidateId===r.candidateId).facts.functionalEntities})),
        byMechanism=Object.fromEntries(MECHANISMS.map(m=>{const subset=pairs.filter(p=>p.mechanism===m);return[m,{completed:subset.length,
            captured60:subset.filter(p=>p.oldCaptured).length,captured120:subset.filter(p=>p.newCaptured).length,
            convertedTimeoutToCapture:subset.filter(p=>p.captureBecameObservedAfter60s).length,terminations120:histogram(subset.map(p=>p.newTermination))}];})),
        index=state.rows.map(row=>{const r=records.find(r=>r.candidateId===row.candidate.candidateId),p=projection.rows.find(p=>p.candidateId===row.candidate.candidateId);
            return{candidateId:row.candidate.candidateId,runIndex:row.runIndex,componentId:row.componentId,mechanism:row.facts.mechanism,
                reservedRole:'train-new',runStatus:p.runStatus,captureLabel:r?.evaluation?.captureLabel??null,labelMask:r?.evaluation?.labelMask??false,
                evaluation:r?.evaluation??null,executionError:r?.executionError??null,diagnosticOnly:true,formalTrainingEligible:false};});
    return{pairs,index,report:{version:VERSION,parentPhysicalContextHash:P53_HASH,physicalContextHash:state.physicalContextHash,
        observationHorizonSeconds:120,parentObservationHorizonSeconds:60,planned:12,completed:valid.length,captured:captured.length,
        captureRate:valid.length?captured.length/valid.length:null,converted60sTimeoutsToCapture:pairs.filter(p=>p.captureBecameObservedAfter60s).length,
        notRun:projection.counts['not-run']??0,executionErrors:projection.counts['execution-error']??0,interruptedUnresolved:projection.counts['interrupted-unresolved']??0,
        complete:valid.length===12,terminations:histogram(valid.map(r=>r.termination)),byMechanism,
        old60SecondLabelsUnchanged:true,old144SourceNotRun:132,new120SecondDatasetCreated:false,newScopeIsOnly12TrainDiagnostics:true,
        originalCandidateIdsOrderAndFamilyRolesUnchanged:true,prefixParityCheckedPairs:pairs.length,allCheckedPrefixesByteIdentical:pairs.every(p=>p.first60sPrefixByteIdentical),
        capturedTime:stats(captured.map(r=>r.evaluation.elapsedTime)),successfulEffectiveMotionTime:stats(captured.map(r=>r.evaluation.effectiveMotionTime)),
        observedEffectiveMotionTime:stats(valid.map(r=>r.evaluation.effectiveMotionTime)),trajectoryLength:stats(valid.map(r=>r.evaluation.trajectoryLength)),
        trajectorySamples:valid.reduce((n,r)=>n+r.trajectory.length,0),routesWithObservedReuse:valid.filter(r=>r.evaluation.actualReusedEntities.length>0).length,
        routesWithObservedTwoLayers:valid.filter(r=>r.evaluation.orderedVisitedFunctionalBaseLayers.length===2).length,
        timeoutsStillMoving:valid.filter(r=>r.termination==='timeout'&&r.trajectory.at(-1).speed>DIAGNOSTIC_PHYSICS.speedThreshold).length,
        firstUncompletedModels:histogram(valid.filter(r=>!r.evaluation.captured&&r.evaluation.firstUncompletedVisit).map(r=>r.evaluation.firstUncompletedVisit.modelName)),
        allNonterminalExitsButNoCapture:valid.filter(r=>!r.evaluation.captured&&r.evaluation.visits.every(v=>v.exitStep!==null)).length,
        gates:{all12Completed:valid.length===12,noExecutionErrors:!(projection.counts['execution-error']??0),exactOriginal12TrainOnly:true,
            physicsExceptHorizonUnchanged:true,old60sPrefixesExact:pairs.every(p=>p.first60sPrefixByteIdentical),onlineOfflineReplayEqual:true,
            everyMechanismHasObservedCapture:MECHANISMS.every(m=>byMechanism[m].captured120>0)},
        observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        interpretation:'paired training diagnostic of observation horizon, not GNN improvement or independent evaluation',
        readyForNewProtocolReview:valid.length===12&&!(projection.counts['execution-error']??0)&&MECHANISMS.every(m=>byMechanism[m].captured120>0),
        readyForBulkPhysics:false,readyForTraining:false,validationOrTestLabelsRead:0,modelTestOpened:false,newModelsTrained:0,
        physicalTrialsAuthorized:12,diagnosticOnly:true,formalTrainingEligible:false}};
}
function publish(state,ledger,projection,verifyOnly){
    const records=projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).map(r=>ledger.result(r.candidateId)),
        result=horizonReport(state,records,projection),files={'quality-report.json':json(result.report),'paired-comparison.jsonl':result.pairs.map(json).join(''),
            'diagnostic-index.jsonl':result.index.map(json).join('')},manifest={physicalContextHash:state.physicalContextHash,
            files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            resultEnvelopes:Object.fromEntries(records.map(r=>['ledger/results/'+r.candidateId+'.json',digest(readFileSync(ledger.file('results/'+r.candidateId+'.json')))]))},
        h=digest(json(manifest)),directory=resolve(state.output,'reports',h);
    if(!verifyOnly)mkdirSync(directory,{recursive:true});for(const[f,c]of Object.entries({...files,'output-manifest.json':json(manifest)}))immutable(resolve(directory,f),c,verifyOnly);
    const pointer=json({physicalContextHash:state.physicalContextHash,reportDirectory:'reports/'+h,manifestSHA256:h}),target=resolve(state.output,'latest-report.json');
    if(verifyOnly)need(readFileSync(target,'utf8')===pointer,'report-pointer-changed');
    else if(!existsSync(target)||readFileSync(target,'utf8')!==pointer){const next=target+'.'+randomUUID()+'.next';immutable(next,pointer);renameSync(next,target);}
    return{reportDirectory:relative(root,directory).replaceAll('\\','/'),...result};
}
const bindings=base=>base.rows.map(row=>({candidateId:row.candidate.candidateId,candidateArtifactSHA256:digest(json(row.candidate)),
    contractSHA256:fingerprint(createHorizonContract(row.candidate,base.args.basinEvidence).semanticInput),
    initialPosition:row.row.static.initialPosition,componentId:row.componentId,reservedRole:row.reservedRole,parentRecordEnvelopeSHA256:base.parentEnvelopeHashes[row.candidate.candidateId]}));
export async function prepareHorizonDiagnostic(){
    const base=await loadHorizonParent(),oldArtifacts=horizonProtectedSnapshot();await initializeChannelRapier();
    const context={version:VERSION,authorization,parentDirectory:P53_DIRECTORY,parentContextHash:P53_HASH,
        parentQaManifestSHA256:digest(readFileSync(resolve(root,P53_QA,'output-manifest.json'))),sourceHashes:sources(),oldArtifacts,
        parentPhysics:GENERAL_PHYSICS,physics:DIAGNOSTIC_PHYSICS,assetHashes:base.assets,basinSHA256:digest(json(base.args.basinEvidence)),
        geometryEvidenceContextHash:base.args.evidence.evidenceContextHash,runtimeVersion:HORIZON_RUNTIME_VERSION,
        observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        runtime:{node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()},candidateContexts:bindings(base),
        authorizedIds:base.rows.map(r=>r.candidate.candidateId),maxNewTrials:12,selectionUnchangedFrom60s:true,
        trajectoriesRecomputedFromTimeZero:true,oldTrajectorySplicingAllowed:false,exactPrefixParityRequiredBeforeAcceptingResult:true,
        modelTestOpened:false,diagnosticOnly:true,formalTrainingEligible:false};
    const physicalContextHash=digest(json(context)),output=resolve(root,'output/horizon120-diagnostic/p53b-v1',physicalContextHash.slice(0,16));
    need(stable(horizonProtectedSnapshot())===stable(oldArtifacts),'parent-changed-during-prepare');mkdirSync(output,{recursive:true});
    const freeze=resolve(output,'freeze-record.json'),frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),
        plan={version:VERSION,parentContextHash:P53_HASH,rows:base.rows,authorization,diagnosticOnly:true,formalTrainingEligible:false},
        files={'context-manifest.json':json(context),'frozen-plan.json':json(plan),'freeze-record.json':json({physicalContextHash,frozenAtUtc,beforeAnyClaim:true,
            authorizedIds:context.authorizedIds,maxNewTrials:12,trainOnly:true,diagnosticOnly:true,formalTrainingEligible:false})};
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c);
    immutable(resolve(output,'plan-manifest.json'),json({physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}));
    const state={...base,context,physicalContextHash,output},ledger=ledgerFor(state);
    return{output:relative(root,output).replaceAll('\\','/'),physicalContextHash,executedThisRun:0,...publish(state,ledger,ledger.recover().projection,false)};
}
export async function loadHorizonDiagnostic(directory){
    const allowed=realpathSync(resolve(root,'output/horizon120-diagnostic/p53b-v1')),output=realpathSync(resolve(root,directory));
    need(dirname(output)===allowed&&/^[a-f0-9]{16}$/.test(basename(output)),'directory-outside-scope');
    const context=read(resolve(output,'context-manifest.json')),physicalContextHash=digest(json(context)),manifest=read(resolve(output,'plan-manifest.json'));
    need(manifest.physicalContextHash===physicalContextHash&&output===resolve(allowed,physicalContextHash.slice(0,16)),'context-hash');
    for(const[f,h]of Object.entries(manifest.files))need(dirname(resolve(output,f))===output&&digest(readFileSync(resolve(output,f)))===h,'frozen-file-hash');
    need(stable(sources())===stable(context.sourceHashes)&&stable(horizonProtectedSnapshot())===stable(context.oldArtifacts),'source-or-parent-changed');
    const base=await loadHorizonParent();await initializeChannelRapier();
    need(context.version===VERSION&&context.parentDirectory===P53_DIRECTORY&&context.parentContextHash===P53_HASH
        &&stable(context.authorization)===stable(authorization)&&stable(context.physics)===stable(DIAGNOSTIC_PHYSICS)&&stable(context.parentPhysics)===stable(GENERAL_PHYSICS)
        &&stable(context.assetHashes)===stable(base.assets)&&context.basinSHA256===digest(json(base.args.basinEvidence))
        &&context.geometryEvidenceContextHash===base.args.evidence.evidenceContextHash&&stable(context.candidateContexts)===stable(bindings(base))
        &&context.parentQaManifestSHA256===digest(readFileSync(resolve(root,P53_QA,'output-manifest.json')))
        &&context.maxNewTrials===12&&context.diagnosticOnly&&context.trajectoriesRecomputedFromTimeZero&&context.oldTrajectorySplicingAllowed===false
        &&context.exactPrefixParityRequiredBeforeAcceptingResult===true&&context.runtimeVersion===HORIZON_RUNTIME_VERSION
        &&context.observerVersion===HORIZON_OBSERVER_VERSION&&context.labelVersion===HORIZON_LABEL_VERSION&&context.scopeVersion===EXTENDED_SCOPE_VERSION
        &&stable(context.authorizedIds)===stable(base.rows.map(r=>r.candidate.candidateId))
        &&stable(context.runtime)===stable({node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()}),'plan-or-runtime-mismatch');
    const plan=read(resolve(output,'frozen-plan.json')),freeze=read(resolve(output,'freeze-record.json'));
    need(stable(plan)===stable({version:VERSION,parentContextHash:P53_HASH,rows:base.rows,authorization,diagnosticOnly:true,formalTrainingEligible:false})
        &&freeze.physicalContextHash===physicalContextHash&&freeze.beforeAnyClaim&&freeze.trainOnly&&freeze.maxNewTrials===12
        &&stable(freeze.authorizedIds)===stable(context.authorizedIds)&&Number.isFinite(Date.parse(freeze.frozenAtUtc)),'frozen-plan-or-time');
    return{...base,context,physicalContextHash,output};
}
export async function runHorizonDiagnostic({directory,verifyOnly=false,maxNew=12,log=console.log,...extra}={}){
    need(directory&&typeof verifyOnly==='boolean'&&Number.isInteger(maxNew)&&maxNew>=1&&maxNew<=12&&typeof log==='function'&&!Object.keys(extra).length,'invalid-options');
    const state=await loadHorizonDiagnostic(directory),ledger=ledgerFor(state,verifyOnly),recovered=ledger.recover();
    need(!recovered.projection.counts['interrupted-unresolved'],'unresolved-claim-no-auto-rerun');
    const reusedThisRun=recovered.projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).length;let executedThisRun=0;
    if(!verifyOnly)for(const row of state.rows){const id=row.candidate.candidateId;
        if(existsSync(ledger.file('results/'+id+'.json'))){need(ledger.result(id).runStatus!=='execution-error','prior-error-needs-diagnosis');continue;}
        if(executedThisRun>=maxNew)break;
        need(stable(sources())===stable(state.context.sourceHashes),'source-changed-during-run');
        for(const[m,h]of Object.entries(state.context.assetHashes))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h,'asset-changed-during-run');
        const attempt=ledger.claim(id);need(attempt.status==='claimed','claim-refused');log('120s Rapier '+(row.runIndex+1)+'/12 '+id+' '+row.facts.mechanism);
        let record;try{record=await runHorizonDiagnosticTrial(row.candidate,horizonRuntimeOptions(state,row));}
        catch(error){record=horizonExecutionError(row.candidate,horizonRuntimeOptions(state,row),error);}
        let projection;try{projection=ledger.commit(id,record,attempt.claim);}
        catch(error){immutable(resolve(state.output,id+'-unvalidated-'+randomUUID()+'.json'),json({record,error:error.stack??String(error)}));throw error;}
        executedThisRun++;publish(state,ledger,projection,false);log('saved '+(projection.counts.completed??0)+'/12; '+(record.termination??record.runStatus));
        need(record.runStatus!=='execution-error','execution-error-preserved-stop-for-diagnosis');
    }
    need(stable(horizonProtectedSnapshot())===stable(state.context.oldArtifacts),'old-results-changed');
    return{output:relative(root,state.output).replaceAll('\\','/'),physicalContextHash:state.physicalContextHash,executedThisRun,reusedThisRun,
        ...publish(state,ledger,ledger.projection(),verifyOnly)};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);let result;
    if(a.length===1&&a[0]==='--prepare-only')result=await prepareHorizonDiagnostic();
    else if(['--run','--verify-only'].includes(a[0])&&[3,5].includes(a.length)&&a[1]==='--directory'&&(a.length===3||a[3]==='--max-new'&&/^\d+$/.test(a[4])))
        result=await runHorizonDiagnostic({directory:a[2],verifyOnly:a[0]==='--verify-only',maxNew:a.length===5?Number(a[4]):12,log:v=>process.stderr.write(v+'\n')});
    else throw Error('P53B-usage: --prepare-only | --run/--verify-only --directory DIR [--max-new1..12]');
    const{index,pairs,...summary}=result;console.log(JSON.stringify(summary,null,2));
}catch(error){console.error(error.stack);process.exitCode=1;}}
