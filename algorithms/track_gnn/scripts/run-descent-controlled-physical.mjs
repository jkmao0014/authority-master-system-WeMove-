// P54-J: exactly the fixed P54-I twelve TRAIN diagnostic routes, frozen baseline physics.
import * as RAPIER from '../src/rapier.es.js';
import { readFileSync,existsSync,mkdirSync,realpathSync,renameSync,readdirSync } from 'node:fs';
import { resolve,relative,dirname } from 'node:path';import { randomUUID } from 'node:crypto';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { controlledSnapshot } from './prepare-descent-controlled-pilot.mjs';
import { pin } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable } from './lib/extended-scope-data-protocol.mjs';
import { pairAudit } from './lib/descent-controlled-geometry.mjs';
import { auditRoute } from './lib/horizon120-prefix-diagnosis.mjs';
import { initializeChannelRapier } from './lib/physical-channel-rapier.mjs';
import { DurablePhysicalLedger } from './lib/durable-physical-ledger.mjs';
import { runHorizonDiagnosticTrial,validateHorizonDiagnosticRecord,horizonExecutionError,HORIZON_RUNTIME_VERSION } from './lib/horizon-diagnostic-rapier.mjs';
import { DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const VERSION='fixed12-same-stock-descent-real-physics-p54j-v1';
export const GEOMETRY='output/descent-controlled-geometry/p54i-v1/00ae71b54cb50200';
export const GEOMETRY_QA='output/descent-controlled-geometry-qa/p54i-v1/2026-10-23T05-48-06-650Z';
export const POLICY='all fixed12 once, no substitutes or physics changes; compare capture on complete paired observations; compare successful time only when BOTH capture; gap>=0.5s for a useful time pair; descriptive TRAIN diagnostic only, never auto-authorize training or old96';
const PARENT='output/descent-controlled-physical/p54j-v1',entry=fileURLToPath(import.meta.url),sources=()=>sourceTreeHashes(entry),
    need=(ok,why)=>{if(!ok)throw Error('P54J-'+why);};
export function runOrder(pairs){
    need(pairs.length===6&&new Set(pairs.map(p=>p.pairId)).size===6,'six-unique-pairs');
    const kinds=['reuse-before-lower-ground-receiver','registered-drop-to-ground-receiver'],groups=kinds.map(k=>pairs.filter(p=>p.mechanism===k));
    need(groups.every(g=>g.length===3),'three-pairs-each-mechanism');
    const ordered=[0,1,2].flatMap(i=>groups.map(g=>g[i]));
    const rows=ordered.flatMap((p,i)=>((Math.floor(i/2)+i%2)%2?['late','early']:['early','late']).map(arm=>({candidateId:p[arm+'CandidateId'],
        pairId:p.pairId,mechanism:p.mechanism,arm,reservedRole:'train-new'})));
    need(new Set(rows.map(r=>r.candidateId)).size===12,'unique12');return rows.map((r,runIndex)=>({...r,runIndex}));
}
function loadGeometry(){
    const output=realpathSync(resolve(root,GEOMETRY)),manifest=pin(output),context=read(resolve(output,'context.json'));
    need(manifest.contextHash===digest(json(context))&&manifest.contextHash==='00ae71b54cb502006aef5bf57f296c053d3556560f8a9b96725f2aa89b852d8c','fixed-geometry-context');
    for(const[f,h]of Object.entries(context.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'geometry-source-drift');
    const result=read(resolve(output,'generated-pairs.json')),runtimeInputs=read(resolve(output,'runtime-inputs.json')),
        entries=result.entries,pairs=result.pairs,byId=new Map(entries.map(e=>[e.row.candidateId,e]));
    need(entries.length===12&&byId.size===12&&result.geometryCapacityComplete&&result.physicalTrials===0,'fixed12-geometry');
    for(const p of pairs)need(stable(pairAudit(byId.get(p.earlyCandidateId),byId.get(p.lateCandidateId)))===stable(p),'pair-controls');
    need(stable(context.physics)===stable(DIAGNOSTIC_PHYSICS),'geometry-physics');
    for(const e of entries)need(e.row.reservedRole==='train-new'&&e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null,'geometry-prelabel-only');
    for(const[m,h]of Object.entries(runtimeInputs.assetMeshes))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h.sha256,'asset-drift');
    return{output,context,contextHash:manifest.contextHash,entries,pairs,byId,runtimeInputs};
}
export const physicalProtectedSnapshot=()=>({old:controlledSnapshot(),geometry:treeHashes(resolve(root,GEOMETRY)),geometryQa:treeHashes(resolve(root,GEOMETRY_QA))});
export function assertAllowed(state,row){
    need(row.reservedRole==='train-new'&&state.context.authorizedIds.includes(row.candidateId)
        &&state.context.runRows.some(r=>r.candidateId===row.candidateId&&r.reservedRole==='train-new'),'unauthorized-candidate-or-role');return row;
}
export function runtimeOptions(state,row){assertAllowed(state,row);return{root,basinEvidence:state.geometry.runtimeInputs.basinEvidence,
    physicalContextHash:state.physicalContextHash,sourceContextHash:state.geometry.contextHash,reservedRole:'train-new'};}
export function ledgerFor(state,verifyOnly=false){
    const cache=new Map();return new DurablePhysicalLedger({directory:resolve(state.output,'ledger'),contextHash:state.physicalContextHash,
        candidateIds:state.context.authorizedIds,purpose:VERSION,verifyOnly,validateRecord:(record,id)=>{
            const e=state.geometry.byId.get(id);assertAllowed(state,{candidateId:id,reservedRole:e?.row.reservedRole});
            const h=digest(json(record));if(cache.get(id)!==h){validateHorizonDiagnosticRecord(record,e.candidate,runtimeOptions(state,e.row));cache.set(id,h);}
        }});
}
export function pairedOutcomes(pairs,records){
    need(new Set(records.map(r=>r.candidateId)).size===records.length,'duplicate-record');
    const ids=new Set(pairs.flatMap(p=>[p.earlyCandidateId,p.lateCandidateId]));need(records.every(r=>ids.has(r.candidateId)),'unexpected-record');
    const byId=new Map(records.map(r=>[r.candidateId,r]));
    return pairs.map(p=>{
        const a=byId.get(p.earlyCandidateId),b=byId.get(p.lateCandidateId),
            observed=a?.runStatus==='completed'&&b?.runStatus==='completed',
            earlyCaptured=observed?Boolean(a.evaluation.captured):null,lateCaptured=observed?Boolean(b.evaluation.captured):null,
            both=Boolean(observed&&earlyCaptured&&lateCaptured),gap=both?a.evaluation.effectiveMotionTime-b.evaluation.effectiveMotionTime:null;
        return{...p,physicalStatus:observed?'both-observed':'incomplete-or-execution-error',pairObserved:Boolean(observed),
            earlyCaptured,lateCaptured,captureContrast:observed?(earlyCaptured?(lateCaptured?'both-captured':'early-only'):(lateCaptured?'late-only':'neither-captured')):null,
            earlySuccessfulTime:observed&&earlyCaptured?a.evaluation.effectiveMotionTime:null,
            lateSuccessfulTime:observed&&lateCaptured?b.evaluation.effectiveMotionTime:null,
            timeComparisonMask:both,earlyMinusLateSuccessfulTime:gap,usableTimePair:both&&Math.abs(gap)>=0.5,formalTrainingEligible:false};
    });
}
const histogram=items=>items.reduce((a,k)=>(a[k]=(a[k]??0)+1,a),{}),
    stats=items=>({count:items.length,min:items.length?Math.min(...items):null,max:items.length?Math.max(...items):null,
        mean:items.length?items.reduce((s,x)=>s+x,0)/items.length:null});
export function summarize(state,records,projection){
    const byId=new Map(records.map(r=>[r.candidateId,r])),valid=records.filter(r=>r.runStatus==='completed'),
        diagnostics=valid.map(r=>({...auditRoute(state.geometry.byId.get(r.candidateId).row,r,'P54J-fixed12-control'),sourceRecordSHA256:digest(json(r))})),
        index=state.context.runRows.map(row=>{const r=byId.get(row.candidateId),progress=projection.rows.find(p=>p.candidateId===row.candidateId);
            return{...row,runStatus:progress.runStatus,labelMask:r?.evaluation?.labelMask??false,captured:r?.evaluation?.captured??null,
                successfulEffectiveMotionTime:r?.evaluation?.captured?r.evaluation.effectiveMotionTime:null,
                observedEffectiveMotionTime:r?.evaluation?.effectiveMotionTime??null,evaluation:r?.evaluation??null,
                termination:r?.termination??null,executionError:r?.executionError??null,sourceRecordSHA256:r?digest(json(r)):null,
                physicalContextHash:state.physicalContextHash,formalTrainingEligible:false};}),
        paired=pairedOutcomes(state.geometry.pairs,records),aggregate=rows=>{
            const completed=rows.filter(r=>r.runStatus==='completed'),success=completed.filter(r=>r.captured),
                evidence=diagnostics.filter(d=>completed.some(r=>r.candidateId===d.candidateId));
            return{planned:rows.length,completed:completed.length,captured:success.length,
                captureRate:completed.length?success.length/completed.length:null,terminations:histogram(completed.map(r=>r.termination)),
                descentReached:evidence.filter(d=>d.descentReached).length,descentExited:evidence.filter(d=>d.descentExitObserved).length,
                stalledBeforeDescent:evidence.filter(d=>d.stalledBeforeDescent).length,
                successfulTime:stats(success.map(r=>r.successfulEffectiveMotionTime))};
        },byArm=Object.fromEntries(['early','late'].map(arm=>[arm,aggregate(index.filter(r=>r.arm===arm))])),
        byMechanism=Object.fromEntries([...new Set(index.map(r=>r.mechanism))].map(m=>[m,Object.fromEntries(['early','late'].map(a=>[a,aggregate(index.filter(r=>r.mechanism===m&&r.arm===a))]))]));
    const report={version:VERSION,physicalContextHash:state.physicalContextHash,geometryContextHash:state.geometry.contextHash,
        planned:12,plannedPairs:6,completed:valid.length,notRun:projection.counts['not-run']??0,executionErrors:projection.counts['execution-error']??0,
        unresolved:projection.counts['interrupted-unresolved']??0,physicalComplete:valid.length===12,
        captured:valid.filter(r=>r.evaluation.captured).length,terminations:histogram(valid.map(r=>r.termination)),byArm,byMechanism,
        pairedCaptureContrasts:histogram(paired.filter(p=>p.pairObserved).map(p=>p.captureContrast)),
        bothCapturedPairs:paired.filter(p=>p.timeComparisonMask).length,usableObservedTimePairs:paired.filter(p=>p.usableTimePair).length,
        trajectorySamples:valid.reduce((s,r)=>s+r.trajectory.length,0),successfulEffectiveMotionTime:stats(valid.filter(r=>r.evaluation.captured).map(r=>r.evaluation.effectiveMotionTime)),
        observationHorizonSeconds:120,oldRemainingNotRun:96,old96Authorized:false,reviewPolicy:POLICY,
        suitableForDiagnosticReview:valid.length===12&&(projection.counts['execution-error']??0)===0&&(projection.counts['interrupted-unresolved']??0)===0,
        readyForTraining:false,optimizerSteps:0,newModelsTrained:0,validationLabelsRead:0,testOpened:false,
        allFailuresAndFullTrajectoriesRetained:true,strictCausalOrIndependentGeneralizationClaim:false,
        limitations:['six matched layouts belong to two conservative metadata components, not six independent tasks',
            'support count and loop geometry/MK position differ as disclosed before labels',
            'single deterministic simulation per candidate does not estimate real-world success probability',
            'first uncompleted visit is not a proved exact causal failure location'],formalTrainingEligible:false};
    return{report,index,paired,diagnostics};
}
function publish(state,ledger,projection,verifyOnly){
    const records=projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).map(r=>ledger.result(r.candidateId)),result=summarize(state,records,projection),
        files={'quality-report.json':json(result.report),'progress-index.jsonl':result.index.map(json).join(''),
            'paired-results.json':json(result.paired),'route-diagnostics.jsonl':result.diagnostics.map(json).join('')},
        manifest={physicalContextHash:state.physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            resultEnvelopes:Object.fromEntries(records.map(r=>['ledger/results/'+r.candidateId+'.json',digest(readFileSync(ledger.file('results/'+r.candidateId+'.json')))]))},
        hash=digest(json(manifest)),directory=resolve(state.output,'reports',hash);
    if(!verifyOnly)mkdirSync(directory,{recursive:true});for(const[f,c]of Object.entries({...files,'output-manifest.json':json(manifest)}))immutable(resolve(directory,f),c,verifyOnly);
    const target=resolve(state.output,'latest-report.json'),pointer=json({physicalContextHash:state.physicalContextHash,reportDirectory:'reports/'+hash,manifestSHA256:hash});
    if(verifyOnly)need(readFileSync(target,'utf8')===pointer,'report-pointer-mismatch');
    else if(!existsSync(target)||readFileSync(target,'utf8')!==pointer){const next=target+'.'+randomUUID()+'.next';immutable(next,pointer);renameSync(next,target);}
    return{reportDirectory:relative(root,directory).replaceAll('\\','/'),...result.report};
}
function rejectDuplicatePlan(contextHash,geometryHash){
    const parent=resolve(root,PARENT);if(!existsSync(parent))return;
    for(const d of readdirSync(parent,{withFileTypes:true}).filter(d=>d.isDirectory())){
        const context=resolve(parent,d.name,'context-manifest.json');need(existsSync(context),'incomplete-existing-plan-needs-audit');
        const old=read(context);need(old.geometryContextHash!==geometryHash||digest(json(old))===contextHash,'same-geometry-existing-plan-refuse-duplicate-trials');
    }
}
export async function preparePhysical(){
    const geometry=loadGeometry();pin(GEOMETRY_QA);const proof=read(resolve(root,GEOMETRY_QA,'verification-report.json'));
    need(proof.allEngineeringChecksPassed&&proof.freshChecks===97&&proof.geometryContextHash===geometry.contextHash&&proof.readyForSeparate12TrialExecutionPlan,'geometry-QA');
    for(const[f,h]of Object.entries(proof.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'preflight-source-drift');
    const before=physicalProtectedSnapshot();await initializeChannelRapier();
    const rows=runOrder(geometry.pairs),context={version:VERSION,geometryDirectory:GEOMETRY,geometryContextHash:geometry.contextHash,
        geometryManifestSHA256:digest(readFileSync(resolve(geometry.output,'output-manifest.json'))),geometryQaDirectory:GEOMETRY_QA,
        geometryQaManifestSHA256:digest(readFileSync(resolve(root,GEOMETRY_QA,'output-manifest.json'))),
        authorization:{source:'user-continue-after-P54I-fixed12-geometry-QA',maximumPhysicalTrials:12,candidateGeneration:0,
            validationRuns:0,testRuns:0,trainingRuns:0,oldRemaining96Authorized:false},runRows:rows,authorizedIds:rows.map(r=>r.candidateId),
        physics:DIAGNOSTIC_PHYSICS,runtimeVersion:HORIZON_RUNTIME_VERSION,observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        runtime:{node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()},reviewPolicy:POLICY,
        sourceHashes:sources(),protectedSnapshotSHA256:digest(json(before)),testOpened:false,formalTrainingEligible:false};
    const physicalContextHash=digest(json(context));rejectDuplicatePlan(physicalContextHash,geometry.contextHash);
    const output=resolve(root,PARENT,physicalContextHash.slice(0,16)),freeze=resolve(output,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),files={'context-manifest.json':json(context),'protected-before.json':json(before),
            'freeze-record.json':json({physicalContextHash,frozenAtUtc,beforeAnyClaim:true,maxPhysicalTrials:12,authorizedIds:context.authorizedIds,formalTrainingEligible:false})};
    mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c);
    immutable(resolve(output,'plan-manifest.json'),json({physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}));
    need(stable(physicalProtectedSnapshot())===stable(before),'history-mutated-before-physics');
    const state={geometry,context,physicalContextHash,output},ledger=ledgerFor(state);
    return{output:relative(root,output).replaceAll('\\','/'),executedThisRun:0,...publish(state,ledger,ledger.recover().projection,false)};
}
export async function loadPhysical(directory){
    const output=realpathSync(resolve(root,directory));need(dirname(output)===realpathSync(resolve(root,PARENT)),'physical-directory-scope');
    const manifest=pin(output,'plan-manifest.json'),context=read(resolve(output,'context-manifest.json')),physicalContextHash=digest(json(context));
    need(context.version===VERSION&&physicalContextHash===manifest.physicalContextHash&&output.endsWith(physicalContextHash.slice(0,16)),'physical-context-hash');
    need(stable(sources())===stable(context.sourceHashes),'source-drift');
    const geometry=loadGeometry();pin(GEOMETRY_QA);await initializeChannelRapier();
    need(context.geometryDirectory===GEOMETRY&&context.geometryQaDirectory===GEOMETRY_QA&&context.geometryContextHash===geometry.contextHash
        &&context.geometryManifestSHA256===digest(readFileSync(resolve(geometry.output,'output-manifest.json')))
        &&context.geometryQaManifestSHA256===digest(readFileSync(resolve(root,GEOMETRY_QA,'output-manifest.json'))),'geometry-or-QA-drift');
    need(stable(context.runRows)===stable(runOrder(geometry.pairs))&&stable(context.authorizedIds)===stable(context.runRows.map(r=>r.candidateId))
        &&context.authorization.maximumPhysicalTrials===12&&context.authorization.candidateGeneration===0&&context.authorization.validationRuns===0
        &&context.authorization.testRuns===0&&context.authorization.trainingRuns===0&&context.authorization.oldRemaining96Authorized===false
        &&stable(context.physics)===stable(DIAGNOSTIC_PHYSICS)&&context.runtimeVersion===HORIZON_RUNTIME_VERSION&&context.reviewPolicy===POLICY
        &&stable(context.runtime)===stable({node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()}),'frozen-runtime-policy');
    const before=read(resolve(output,'protected-before.json'));need(digest(json(before))===context.protectedSnapshotSHA256
        &&stable(physicalProtectedSnapshot())===stable(before),'protected-history-drift');
    return{geometry,context,physicalContextHash,output};
}
export async function runPhysical({directory,maxNew=12,verifyOnly=false,log=()=>{},...extra}){
    need(Number.isInteger(maxNew)&&maxNew>=1&&maxNew<=12&&typeof verifyOnly==='boolean'&&!Object.keys(extra).length,'run-options');
    const state=await loadPhysical(directory),ledger=ledgerFor(state,verifyOnly),recovery=ledger.recover();
    need(!recovery.projection.counts['interrupted-unresolved'],'unresolved-attempt-needs-audit-no-auto-rerun');
    let executedThisRun=0;const reusedThisRun=recovery.projection.counts.completed??0;
    if(!verifyOnly)for(const row of state.context.runRows){
        if(existsSync(ledger.file('results/'+row.candidateId+'.json'))){need(ledger.result(row.candidateId).runStatus!=='execution-error','stored-execution-error-stop');continue;}
        if(executedThisRun===maxNew)break;
        need(stable(sources())===stable(state.context.sourceHashes),'source-changed-during-run');
        for(const[m,h]of Object.entries(state.geometry.runtimeInputs.assetMeshes))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h.sha256,'mesh-changed-during-run');
        const attempt=ledger.claim(row.candidateId);need(attempt.status==='claimed','claim-refused');
        log('真实Rapier '+(row.runIndex+1)+'/12 '+row.arm+' '+row.candidateId);
        const e=state.geometry.byId.get(row.candidateId);let record;
        try{record=await runHorizonDiagnosticTrial(e.candidate,runtimeOptions(state,row));}
        catch(error){record=horizonExecutionError(e.candidate,runtimeOptions(state,row),error);}
        let projection;try{projection=ledger.commit(row.candidateId,record,attempt.claim);}
        catch(error){immutable(resolve(state.output,row.candidateId+'-unvalidated-'+randomUUID()+'.json'),json({record,error:error.stack??String(error)}));throw error;}
        executedThisRun++;const progress=publish(state,ledger,projection,false);
        log('已保存 '+progress.completed+'/12；本条 '+(record.termination??record.runStatus));
        need(record.runStatus!=='execution-error','execution-error-preserved-stop');
    }
    need(digest(json(physicalProtectedSnapshot()))===state.context.protectedSnapshotSHA256,'protected-history-changed');
    return{output:relative(root,state.output).replaceAll('\\','/'),executedThisRun,reusedThisRun,...publish(state,ledger,ledger.projection(),verifyOnly)};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);let result;
    if(a.length===1&&a[0]==='--prepare-only')result=await preparePhysical();
    else if(['--run','--verify-only'].includes(a[0])&&[3,5].includes(a.length)&&a[1]==='--directory'
        &&(a.length===3||a[3]==='--max-new'&&/^\d+$/.test(a[4])))result=await runPhysical({directory:a[2],
            verifyOnly:a[0]==='--verify-only',maxNew:a.length===5?Number(a[4]):12,log:s=>process.stderr.write(s+'\n')});
    else throw Error('usage --prepare-only | --run/--verify-only --directory DIR [--max-new1..12]');
    console.log(JSON.stringify(result,null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
