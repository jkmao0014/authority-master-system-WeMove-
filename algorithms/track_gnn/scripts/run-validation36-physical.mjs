// P54-T: newly approved fixed36 validation trials, never old TRAIN ledgers or models.
import * as RAPIER from '../src/rapier.es.js';
import {readFileSync,existsSync,mkdirSync,realpathSync,renameSync,readdirSync} from 'node:fs';
import {resolve,relative,dirname} from 'node:path';import {randomUUID} from 'node:crypto';import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';import {protectedSnapshot as priorProtected} from './prepare-validation36-runtime.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {pin} from './prepare-horizon120-supplement.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';import {stable,MECHANISMS} from './lib/extended-scope-data-protocol.mjs';
import {finite} from './lib/horizon120-prefix-diagnosis.mjs';import {DurablePhysicalLedger} from './lib/durable-physical-ledger.mjs';
import {loadValidation36Interface,optionsForCandidate,assertCandidateBinding,PLAN} from './lib/validation36-runtime-interface.mjs';
import {initializeChannelRapier} from './lib/physical-channel-rapier.mjs';
import {runHorizonValidationTrial,validateHorizonValidationRecord,validationExecutionError,VALIDATION_RUNTIME_VERSION} from './lib/horizon-validation-rapier.mjs';
import {DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION} from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const VERSION='fixed36-independent-validation-real-physics-p54t-v1';
export const INTERFACE='output/validation36-runtime/p54s-v1/b18510a4916f04d2';
export const INTERFACE_QA='output/validation36-runtime-qa/p54s-v1/2026-10-23T15-10-56-834Z';
const PARENT='output/validation36-physical/p54t-v1',entry=fileURLToPath(import.meta.url),sources=()=>sourceTreeHashes(entry);
const need=(ok,msg)=>{if(!ok)throw Error('P54T-'+msg);};
export const AUTHORIZATION=Object.freeze({source:'user reply 继续 following explicit fixed36-only execution approval request after P54S',
    userReply:'继续',maximumPhysicalTrials:36,validationRuns:36,perCandidateTrials:1,maximumBatchSize:12,
    trainRuns:0,otherTrain60Runs:0,testRuns:0,trainingRuns:0,modelInferenceRuns:0,candidateGeneration:0,
    oldLedgerWrites:false,physicsOverrides:false,automaticRetries:false,formalTrainingEligible:false});
export const physicalProtectedSnapshot=()=>({old:priorProtected(),interface:treeHashes(resolve(root,INTERFACE)),interfaceQa:treeHashes(resolve(root,INTERFACE_QA))});
export function assertAllowed(state,row){
    need(row.reservedRole==='validation-new'&&state.context.authorizedIds.includes(row.candidateId)
        &&state.context.runRows.some(r=>r.candidateId===row.candidateId&&r.reservedRole==='validation-new')
        &&stable(state.context.authorization)===stable(AUTHORIZATION),'candidate-or-authorization');
    const b=state.interface.bindingById.get(row.candidateId);
    assertCandidateBinding(state.interface,row.candidateId,state.interface.byId.get(row.candidateId),b?.prospectiveSemanticContextSHA256);return row;
}
export function runtimeOptions(state,row){assertAllowed(state,row);return optionsForCandidate(state.interface,row.candidateId,
    {physicalContextHash:state.physicalContextHash,prospectiveSemanticContextSHA256:state.interface.bindingById.get(row.candidateId).prospectiveSemanticContextSHA256});}
export function ledgerFor(state,verifyOnly=false){
    const cache=new Map();return new DurablePhysicalLedger({directory:resolve(state.output,'ledger'),contextHash:state.physicalContextHash,
        candidateIds:state.context.authorizedIds,purpose:VERSION,verifyOnly,validateRecord:(r,id)=>{
            const row=state.context.runRows.find(r=>r.candidateId===id);assertAllowed(state,row);const h=digest(json(r));
            if(cache.get(id)!==h){validateHorizonValidationRecord(r,state.interface.byId.get(id),runtimeOptions(state,row));cache.set(id,h);}
        }});
}
export function checkResumeRows(rows){
    need(rows.length===36&&new Set(rows.map(r=>r.candidateId)).size===36,'resume36');let stopped=false;
    for(const r of rows){need(['completed','not-run','execution-error','interrupted-unresolved'].includes(r.runStatus),'resume-status');
        if(r.runStatus==='completed')need(!stopped,'out-of-order-records');
        else if(r.runStatus==='not-run')stopped=true;
        else throw Error('P54T-'+r.runStatus+'-requires-review-no-auto-rerun');}
    return rows.filter(r=>r.runStatus==='not-run').map(r=>r.candidateId);
}
export function pairedOutcomes(groups,records){
    need(new Set(records.map(r=>r.candidateId)).size===records.length,'duplicate-record');
    const allowed=new Set(groups.flatMap(g=>g.staticSpatialPairs.flat()));need(records.every(r=>allowed.has(r.candidateId)),'unexpected-pair-record');
    const byId=new Map(records.map(r=>[r.candidateId,r]));
    return groups.flatMap(g=>g.staticSpatialPairs.map(ids=>{
        const [a,b]=ids.map(id=>byId.get(id)),observed=a?.runStatus==='completed'&&b?.runStatus==='completed',
            both=Boolean(observed&&a.evaluation.captured&&b.evaluation.captured),gap=both?a.evaluation.effectiveMotionTime-b.evaluation.effectiveMotionTime:null;
        return{poolId:g.poolId,componentId:g.componentId,mechanism:g.mechanism,candidateIds:ids,
            pairObserved:Boolean(observed),captureContrast:!observed?null:a.evaluation.captured?(b.evaluation.captured?'both-captured':'first-only'):(b.evaluation.captured?'second-only':'neither-captured'),
            successfulTimeComparisonMask:both,firstMinusSecondSuccessfulTime:gap,usableObservedTimePair:both&&Math.abs(gap)>=.5,
            rankingTarget:both&&Math.abs(gap)>=.5?Math.sign(gap):null,reservedRole:'validation-new',formalTrainingEligible:false};
    }));
}
const histogram=values=>values.reduce((a,k)=>(a[k]=(a[k]??0)+1,a),{}),stats=values=>({count:values.length,min:values.length?Math.min(...values):null,
    max:values.length?Math.max(...values):null,mean:values.length?values.reduce((s,x)=>s+x,0)/values.length:null});
export function summarize(state,records,projection){
    const byId=new Map(records.map(r=>[r.candidateId,r])),valid=records.filter(r=>r.runStatus==='completed'),
        index=state.context.runRows.map(row=>{const r=byId.get(row.candidateId),p=projection.rows.find(p=>p.candidateId===row.candidateId),e=r?.evaluation;
            return{...row,sourcePreflightExecutionAuthorized:row.executionAuthorized,executionAuthorized:true,runStatus:p.runStatus,labelMask:e?.labelMask??false,captured:e?.captured??null,termination:r?.termination??null,
                observedEffectiveMotionTime:e?.effectiveMotionTime??null,successfulEffectiveMotionTime:e?.captured?e.effectiveMotionTime:null,
                observedTrajectoryLength:e?.trajectoryLength??null,successfulTrajectoryLength:e?.captured?e.trajectoryLength:null,
                observedTimeCensored:e?.effectiveMotionTimeCensored??null,firstUncompletedVisit:e?.firstUncompletedVisit??null,
                failureSequenceIndex:e?.failureSequenceIndex??null,lastSample:r?.trajectory?.at(-1)??null,actualReusedEntities:e?.actualReusedEntities??[],
                evaluation:e??null,executionError:r?.executionError??null,sourceRecordSHA256:r?digest(json(r)):null,
                physicalContextHash:state.physicalContextHash,formalTrainingEligible:false};}),
        groups=read(resolve(root,PLAN,'matched-pool-plan.json')),pairs=pairedOutcomes(groups,records),aggregate=rows=>{
            const complete=rows.filter(r=>r.runStatus==='completed'),captured=complete.filter(r=>r.captured);
            return{planned:rows.length,completed:complete.length,captured:captured.length,captureRate:complete.length?captured.length/complete.length:null,
                terminations:histogram(complete.map(r=>r.termination)),successfulTime:stats(captured.map(r=>r.successfulEffectiveMotionTime)),
                observedTime:stats(complete.map(r=>r.observedEffectiveMotionTime)),trajectoryLength:stats(complete.map(r=>r.observedTrajectoryLength)),
                actualReuseObserved:complete.filter(r=>r.actualReusedEntities.length>0).length};},
        report={version:VERSION,physicalContextHash:state.physicalContextHash,planContextHash:state.interface.planContextHash,
            planned:36,completed:valid.length,notRun:projection.counts['not-run']??0,executionErrors:projection.counts['execution-error']??0,
            unresolved:projection.counts['interrupted-unresolved']??0,physicalComplete:valid.length===36&&(projection.counts['execution-error']??0)===0,
            overall:aggregate(index),byMechanism:Object.fromEntries(MECHANISMS.map(m=>[m,aggregate(index.filter(r=>r.mechanism===m))])),
            byBatch:Object.fromEntries([0,1,2].map(n=>[n,aggregate(index.filter(r=>r.batchIndex===n))])),
            byFunctionalEntities:Object.fromEntries([...new Set(index.map(r=>r.functionalEntities))].sort((a,b)=>a-b).map(n=>[n,aggregate(index.filter(r=>r.functionalEntities===n))])),
            terminations:histogram(valid.map(r=>r.termination)),trajectorySamples:valid.reduce((s,r)=>s+r.trajectory.length,0),
            plannedStaticPairs:pairs.length,bothCapturedPairs:pairs.filter(p=>p.successfulTimeComparisonMask).length,
            usefulObservedTimePairs:pairs.filter(p=>p.usableObservedTimePair).length,
            usefulPairComponents:new Set(pairs.filter(p=>p.usableObservedTimePair).map(p=>p.componentId)).size,
            validationComponents:9,allFailuresAndFullTrajectoriesRetained:true,observationHorizonSeconds:120,
            newValidationTrialsStored:records.length,old108LedgerNotRun:96,otherTrain60Executed:0,oldTrain120Unchanged:true,
            modelEvaluationPerformed:false,optimizerSteps:0,gnnInferenceRuns:0,testOpened:false,readyForLabelQA:valid.length===36,
            readyForTraining:false,readyForModelSelection:false,
            limitations:['validation observations only, no GNN or test metrics',
                'four layouts per conservative component are correlated;54 pairs are not54 independent trials',
                'one deterministic trial per candidate is not a measured real-world success probability',
                'no outcome-based candidate replacement or physical parameter adjustment',
                'old108 progress remains historical;36 new validation labels are stored only in this new ledger'],formalTrainingEligible:false};
    return finite({report,index,pairs,failures:index.filter(r=>r.runStatus==='completed'&&!r.captured)});
}
function publish(state,ledger,projection,verifyOnly){
    const records=projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).map(r=>ledger.result(r.candidateId)),v=summarize(state,records,projection),
        files={'quality-report.json':json(v.report),'progress-index.jsonl':v.index.map(json).join(''),'paired-results.json':json(v.pairs),
            'failure-report.jsonl':v.failures.map(json).join('')},manifest={physicalContextHash:state.physicalContextHash,
                files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),resultEnvelopes:Object.fromEntries(records.map(r=>['ledger/results/'+r.candidateId+'.json',digest(readFileSync(ledger.file('results/'+r.candidateId+'.json')))]))},
        hash=digest(json(manifest)),dir=resolve(state.output,'reports',hash);
    if(!verifyOnly)mkdirSync(dir,{recursive:true});for(const[f,c]of Object.entries({...files,'output-manifest.json':json(manifest)}))immutable(resolve(dir,f),c,verifyOnly);
    const pointer=json({physicalContextHash:state.physicalContextHash,reportDirectory:'reports/'+hash,manifestSHA256:hash}),target=resolve(state.output,'latest-report.json');
    if(verifyOnly)need(readFileSync(target,'utf8')===pointer,'report-pointer');else if(!existsSync(target)||readFileSync(target,'utf8')!==pointer){
        const next=target+'.'+randomUUID()+'.next';immutable(next,pointer);renameSync(next,target);}
    return{reportDirectory:relative(root,dir).replaceAll('\\','/'),...v.report};
}
function loadPrerequisites(){
    pin(INTERFACE);pin(INTERFACE_QA);const proof=read(resolve(root,INTERFACE_QA,'verification-report.json'));
    need(proof.allEngineeringChecksPassed&&proof.freshChecks===165&&proof.readyForSeparateBoundedExecutionApproval
        &&proof.newPhysicalRuns===0&&proof.executionAuthorized===false,'P54S-prerequisite');
    for(const[f,h]of Object.entries(proof.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'QA-code-drift');
    const face=loadValidation36Interface();need(face.bindings.length===36,'fixed36');return face;
}
function rejectDuplicatePlan(hash,planHash){
    const parent=resolve(root,PARENT);if(!existsSync(parent))return;
    for(const d of readdirSync(parent,{withFileTypes:true}).filter(d=>d.isDirectory())){
        const file=resolve(parent,d.name,'context-manifest.json');need(existsSync(file),'incomplete-plan-requires-review');const old=read(file);
        need(old.planContextHash!==planHash||digest(json(old))===hash,'existing-fixed36-context-refuse-duplicate-trials');}
}
export async function preparePhysical(options={}){
    need(options&&typeof options==='object'&&!Array.isArray(options)&&!Object.keys(options).length,'prepare-no-overrides');
    const face=loadPrerequisites(),before=physicalProtectedSnapshot();await initializeChannelRapier();
    const context={version:VERSION,authorization:AUTHORIZATION,planDirectory:PLAN,planContextHash:face.planContextHash,planManifestSHA256:face.planManifestSHA256,
        interfaceDirectory:INTERFACE,interfaceManifestSHA256:digest(readFileSync(resolve(root,INTERFACE,'output-manifest.json'))),
        interfaceQaDirectory:INTERFACE_QA,interfaceQaManifestSHA256:digest(readFileSync(resolve(root,INTERFACE_QA,'output-manifest.json'))),
        runRows:face.bindings,authorizedIds:face.bindings.map(r=>r.candidateId),physics:DIAGNOSTIC_PHYSICS,runtimeVersion:VALIDATION_RUNTIME_VERSION,
        observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        runtime:{node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()},sourceHashes:sources(),
        protectedSnapshotSHA256:digest(json(before)),testOpened:false,formalTrainingEligible:false},hash=digest(json(context));
    rejectDuplicatePlan(hash,face.planContextHash);const output=resolve(root,PARENT,hash.slice(0,16)),freeze=resolve(output,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),files={'context-manifest.json':json(context),'protected-before.json':json(before),
            'freeze-record.json':json({physicalContextHash:hash,frozenAtUtc,beforeAnyClaim:true,maximumPhysicalTrials:36,authorizedIds:context.authorizedIds,formalTrainingEligible:false})};
    mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c);
    immutable(resolve(output,'plan-manifest.json'),json({physicalContextHash:hash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}));
    need(stable(before)===stable(physicalProtectedSnapshot()),'history-mutated');const state={interface:face,context,physicalContextHash:hash,output},ledger=ledgerFor(state);
    return{output:relative(root,output).replaceAll('\\','/'),executedThisRun:0,...publish(state,ledger,ledger.recover().projection,false)};
}
export async function loadPhysical(directory){
    const output=realpathSync(resolve(root,directory));need(dirname(output)===realpathSync(resolve(root,PARENT)),'physical-directory-scope');
    const manifest=pin(output,'plan-manifest.json'),context=read(resolve(output,'context-manifest.json')),hash=digest(json(context));
    need(context.version===VERSION&&hash===manifest.physicalContextHash&&output.endsWith(hash.slice(0,16)),'physical-context');
    need(stable(context.sourceHashes)===stable(sources())&&stable(context.authorization)===stable(AUTHORIZATION),'code-or-authorization-drift');
    const face=loadPrerequisites();await initializeChannelRapier();
    need(context.planContextHash===face.planContextHash&&context.planManifestSHA256===face.planManifestSHA256
        &&context.interfaceManifestSHA256===digest(readFileSync(resolve(root,INTERFACE,'output-manifest.json')))
        &&context.interfaceQaManifestSHA256===digest(readFileSync(resolve(root,INTERFACE_QA,'output-manifest.json')))
        &&stable(context.runRows)===stable(face.bindings)&&stable(context.authorizedIds)===stable(face.bindings.map(r=>r.candidateId))
        &&stable(context.physics)===stable(DIAGNOSTIC_PHYSICS)&&context.runtimeVersion===VALIDATION_RUNTIME_VERSION
        &&context.observerVersion===HORIZON_OBSERVER_VERSION&&context.labelVersion===HORIZON_LABEL_VERSION&&context.scopeVersion===EXTENDED_SCOPE_VERSION
        &&stable(context.runtime)===stable({node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()}),'frozen-context-drift');
    const before=read(resolve(output,'protected-before.json'));need(digest(json(before))===context.protectedSnapshotSHA256&&stable(before)===stable(physicalProtectedSnapshot()),'protected-history-drift');
    return{interface:face,context,physicalContextHash:hash,output};
}
export async function runPhysical({directory,maxNew=12,verifyOnly=false,log=()=>{},...extra}){
    need(Number.isInteger(maxNew)&&maxNew>=1&&maxNew<=12&&typeof verifyOnly==='boolean'&&!Object.keys(extra).length,'run-options');
    const state=await loadPhysical(directory),ledger=ledgerFor(state,verifyOnly),recovery=ledger.recover(),pending=checkResumeRows(recovery.projection.rows),
        first=state.context.runRows.find(r=>pending.includes(r.candidateId)),batch=first?.batchIndex;
    let executedThisRun=0;const reusedThisRun=recovery.projection.counts.completed??0;
    if(!verifyOnly)for(const row of state.context.runRows){
        if(!pending.includes(row.candidateId))continue;if(executedThisRun===maxNew||row.batchIndex!==batch)break;
        need(stable(sources())===stable(state.context.sourceHashes),'source-changed-during-run');
        for(const[m,h]of Object.entries(state.interface.runtime.assetMeshes))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h.sha256,'mesh-changed-during-run');
        const attempt=ledger.claim(row.candidateId);need(attempt.status==='claimed','claim-refused');
        log('真实验证Rapier '+(row.runIndex+1)+'/36；批次'+(row.batchIndex+1)+' '+row.mechanism+' '+row.candidateId);
        const candidate=state.interface.byId.get(row.candidateId);let record;
        try{record=await runHorizonValidationTrial(candidate,runtimeOptions(state,row));}
        catch(error){record=validationExecutionError(candidate,runtimeOptions(state,row),error);}
        let projection;try{projection=ledger.commit(row.candidateId,record,attempt.claim);}
        catch(error){immutable(resolve(state.output,row.candidateId+'-unvalidated-'+randomUUID()+'.json'),json({record,error:error.stack??String(error)}));throw error;}
        executedThisRun++;const progress=publish(state,ledger,projection,false);
        log('已保存 '+progress.completed+'/36；本条 '+(record.termination??record.runStatus));need(record.runStatus!=='execution-error','execution-error-preserved-stop');
    }
    need(digest(json(physicalProtectedSnapshot()))===state.context.protectedSnapshotSHA256,'protected-history-mutated');
    return{output:relative(root,state.output).replaceAll('\\','/'),executedThisRun,reusedThisRun,batchIndex:batch??null,...publish(state,ledger,ledger.projection(),verifyOnly)};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const a=process.argv.slice(2);let result;if(a.length===1&&a[0]==='--prepare-only')result=await preparePhysical();
    else if(['--run','--verify-only'].includes(a[0])&&[3,5].includes(a.length)&&a[1]==='--directory'&&(a.length===3||a[3]==='--max-new'&&/^\d+$/.test(a[4])))
        result=await runPhysical({directory:a[2],verifyOnly:a[0]==='--verify-only',maxNew:a.length===5?Number(a[4]):12,log:s=>console.error(s)});
    else throw Error('usage --prepare-only | --run/--verify-only --directory DIR [--max-new 1..12]');
    console.log(JSON.stringify(result,null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
