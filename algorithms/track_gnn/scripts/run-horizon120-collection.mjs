import * as RAPIER from '../src/rapier.es.js';
import { readFileSync,existsSync,mkdirSync,realpathSync } from 'node:fs';
import { resolve,dirname,basename,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadFull120Inputs,full120Snapshot,P53B_HASH } from './prepare-horizon120-data-protocol.mjs';
import { initializeChannelRapier } from './lib/physical-channel-rapier.mjs';
import { runCollectionTrial,validateCollectionRecord,collectionExecutionError,COLLECTION_RUNTIME_VERSION } from './lib/horizon120-collection-rapier.mjs';
import { CollectionLedger,updatePointer } from './lib/horizon120-collection-ledger.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,finite } from './lib/horizon120-data-protocol.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';

export const VERSION='fixed144-horizon120-physical-collection-p54b-v1';
export const P54A_DIRECTORY='output/horizon120-data-protocol/p54a-v1/e00faf6bc7d1f79a';
export const P54A_HASH='e00faf6bc7d1f79a969ac6d157802dd5b7022dae1a8a23d942313c10173a1fbb';
export const P54A_QA='output/horizon120-data-protocol-qa/p54a-v1/2026-10-22T15-33-24-725Z';
const need=(ok,why)=>{if(!ok)throw Error('P54B-'+why);},entry=fileURLToPath(import.meta.url),sources=()=>sourceTreeHashes(entry),
    directoryRoot='output/horizon120-collection/p54b-v1';
export const collectionProtectedSnapshot=()=>({old:full120Snapshot(),protocol:treeHashes(resolve(root,P54A_DIRECTORY)),qa:treeHashes(resolve(root,P54A_QA))});
export function pinManifest(directory,name='output-manifest.json'){
    const d=resolve(root,directory),m=read(resolve(d,name));for(const[f,h]of Object.entries(m.files))
        need(dirname(resolve(d,f))===d&&digest(readFileSync(resolve(d,f)))===h,'manifest:'+f);return m;
}
export async function loadCollectionParent(){
    pinManifest(P54A_QA);const qa=read(resolve(root,P54A_QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===1792&&qa.readyForExecutionPlanFreeze&&qa.actualLabelsAdmitted===0&&qa.newPhysicalTrials===0,'prerequisite-QA');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'QA-source-drift');
    const manifest=pinManifest(P54A_DIRECTORY),context=read(resolve(root,P54A_DIRECTORY,'context.json'));
    need(manifest.contextHash===P54A_HASH&&digest(json(context))===P54A_HASH,'protocol-context');
    for(const[f,h]of Object.entries(context.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'protocol-source-drift');
    const inputs=await loadFull120Inputs(),bindings=read(resolve(root,P54A_DIRECTORY,'candidate-bindings.json')),
        template=read(resolve(root,P54A_DIRECTORY,'execution-plan-template.json')),qualification=read(resolve(root,P54A_DIRECTORY,'diagnostic-reference-qualification.json')),
        graphRows=readFileSync(resolve(root,P54A_DIRECTORY,'graph-inputs.jsonl'),'utf8').trim().split('\n').map(JSON.parse),
        admitted=qualification.records.map(q=>{
            const record=inputs.records[q.candidateId],binding=bindings.find(b=>b.candidateId===q.candidateId);
            need(q.physicalContextHash===P53B_HASH&&q.actualLabelsAdmitted===0&&binding.reservedRole==='train-new'
                &&q.sourceRecordEnvelopeSHA256===digest(readFileSync(resolve(root,q.sourceRecordEnvelope)))
                &&q.sourceEvaluationSHA256===digest(json(record.evaluation))&&binding.proposedReferencePhysicalContextHash===P53B_HASH,'reference-admission-drift');
            return{candidateId:q.candidateId,reservedRole:'train-new',admission:'accepted-development-reference',admittedBy:VERSION,
                datasetProtocolContextHash:P54A_HASH,sourcePhysicalContextHash:q.physicalContextHash,sourceContextHash:q.sourceContextHash,
                sourceRecordEnvelope:q.sourceRecordEnvelope,sourceRecordEnvelopeSHA256:q.sourceRecordEnvelopeSHA256,sourceRecordSHA256:digest(json(record)),
                sourceEvaluationSHA256:q.sourceEvaluationSHA256,sourceDiagnosticOnly:true,sourceTrainingEligible:false,
                evaluation:record.evaluation,termination:record.termination,runStatus:'completed',formalTrainingEligible:false};
        }),rows=template.rows.filter(r=>r.proposedAction==='needs-future-new-execution').map((r,i)=>({
            candidateId:r.candidateId,reservedRole:r.reservedRole,mechanism:r.mechanism,functionalEntities:r.functionalEntities,runIndex:i}));
    need(admitted.length===12&&rows.length===132&&bindings.length===144&&new Set([...admitted,...rows].map(r=>r.candidateId)).size===144,'fixed144-counts');
    need(stable(rows.reduce((a,r)=>(a[r.reservedRole]=(a[r.reservedRole]??0)+1,a),{}))===stable({'train-new':60,'validation-new':36,'test-sealed-new':36}),'fixed-role-counts');
    for(const b of bindings){const old=inputs.sourceRows.find(r=>r.candidate.candidateId===b.candidateId),g=graphRows.find(r=>r.candidateId===b.candidateId);
        need(b.candidateArtifactSHA256===digest(json(old.candidate))&&b.reservedRole===inputs.reservation.candidateAssignments[b.candidateId]
            &&b.graphInputSHA256===digest(json(g))&&g.static.physics.maxTime===120,'candidate-or-role-binding');}
    return{inputs,bindings,rows,admitted,graphRows,sourceRows:inputs.sourceRows,args:inputs.source.args,assets:inputs.source.assets};
}
export function collectionOptions(state,row){
    need(state.context.authorizedIds.includes(row.candidateId)&&state.rows.some(r=>r.candidateId===row.candidateId&&r.reservedRole===row.reservedRole),'unauthorized-candidate-or-role');
    return{root,basinEvidence:state.args.basinEvidence,physicalContextHash:state.physicalContextHash,sourceContextHash:P54A_HASH,reservedRole:row.reservedRole};
}
export function assertFrozen(state){
    need(stable(sources())===stable(state.context.sourceHashes),'execution-source-drift');
    for(const[m,h]of Object.entries(state.assets))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h,'asset-drift');
    need(digest(readFileSync(resolve(root,P54A_DIRECTORY,'output-manifest.json')))===state.context.protocolManifestSHA256,'protocol-manifest-drift');
}
export function ledgerFor(state,readOnly=false){
    const cached=new Map();return new CollectionLedger({directory:resolve(state.output,'ledger'),contextHash:state.physicalContextHash,rows:state.rows,readOnly,
        keyPath:resolve(root,'.local-data/sealed-physical/p54b-v1',state.physicalContextHash,'test-key.bin'),validateRecord:(record,row)=>{
            const h=digest(json(record));if(cached.get(row.candidateId)===h)return;
            const candidate=state.sourceRows.find(e=>e.candidate.candidateId===row.candidateId).candidate;
            validateCollectionRecord(record,candidate,collectionOptions(state,row));cached.set(row.candidateId,h);
        }});
}
const histogram=values=>values.reduce((a,v)=>(a[v]=(a[v]??0)+1,a),{}),stats=values=>values.length?{count:values.length,min:Math.min(...values),max:Math.max(...values),mean:values.reduce((a,b)=>a+b,0)/values.length}:null;
export function collectionReport(state,ledger,projection){
    const publicRows=[...state.admitted.map(r=>({candidateId:r.candidateId,reservedRole:r.reservedRole,runStatus:r.runStatus,
        source:'admitted-P53B-reference-not-reexecuted',physicalContextHash:r.sourcePhysicalContextHash,recordSHA256:r.sourceRecordSHA256,
        sourceRecordEnvelopeSHA256:r.sourceRecordEnvelopeSHA256,sealed:false})),
        ...projection.rows.map(r=>({...r,physicalContextHash:state.physicalContextHash,source:'new-120s-Rapier-execution'}))],
        developmentRecords=[...state.admitted,...projection.rows.filter(r=>r.reservedRole!=='test-sealed-new'&&r.runStatus==='completed')
            .map(r=>ledger.result(r.candidateId).record)],valid=developmentRecords.filter(r=>r.runStatus==='completed'&&r.evaluation?.labelMask===true),
        captured=valid.filter(r=>r.evaluation.captured),roleProgress={};
    for(const role of['train-new','validation-new','test-sealed-new']){const rows=publicRows.filter(r=>r.reservedRole===role);roleProgress[role]={
        total:rows.length,completed:rows.filter(r=>r.runStatus==='completed').length,notRun:rows.filter(r=>r.runStatus==='not-run').length,
        executionErrors:rows.filter(r=>r.runStatus==='execution-error').length,unresolved:rows.filter(r=>r.runStatus==='interrupted-unresolved').length,
        outcomesSealed:role==='test-sealed-new'};}
    const completed=publicRows.filter(r=>r.runStatus==='completed').length,errors=publicRows.filter(r=>r.runStatus==='execution-error').length,
        unresolved=publicRows.filter(r=>r.runStatus==='interrupted-unresolved').length,notRun=publicRows.filter(r=>r.runStatus==='not-run').length;
    need(valid.every(r=>['captured','stalled','wrong-order','timeout','fell-out'].includes(r.termination)),'missing-development-termination');
    const byRole={};for(const role of['train-new','validation-new']){const selected=valid.filter(r=>r.reservedRole===role);byRole[role]={completed:selected.length,
        captured:selected.filter(r=>r.evaluation.captured).length,terminations:histogram(selected.map(r=>r.termination))};}
    const report={version:VERSION,physicalContextHash:state.physicalContextHash,datasetProtocolContextHash:P54A_HASH,totalCandidates:144,
        diagnosticReferencesAdmitted:12,newTrialsRecorded:projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).length,
        newValidRapierResults:projection.rows.filter(r=>r.runStatus==='completed').length,completed,notRun,executionErrors:errors,unresolved,roleProgress,
        physicalComplete:completed===144&&notRun===0&&errors===0&&unresolved===0,
        developmentOnlyMetrics:{scope:'train-plus-validation-only-NOT-full144',completed:valid.length,captured:captured.length,
            captureRate:valid.length?captured.length/valid.length:null,byRole,
            terminations:histogram(valid.map(r=>r.termination)),
            successfulEffectiveMotionTime:stats(captured.map(r=>r.evaluation.effectiveMotionTime)),
            observedEffectiveMotionTime:stats(valid.map(r=>r.evaluation.effectiveMotionTime)),trajectoryLength:stats(valid.map(r=>r.evaluation.trajectoryLength))},
        testLabels:{total:36,completed:roleProgress['test-sealed-new'].completed,storage:'AES-256-GCM-envelope-plus-HMAC-separate-local-key',
            labelsOpenedForModelEvaluation:false,metricsPublished:false,plaintextOutcomesInPublicIndex:false,keyIncludedInExports:false,
            accessProtection:'workflow-and-encryption-not-an-adversarial-security-boundary-for-machine-owner'},
        gates:{all144ResultsPresent:completed===144,noExecutionErrors:errors===0,noUnresolvedClaims:unresolved===0,
            candidateAndRoleBindingsVerified:true,sourceReferencesPreserved:true,physicsAndObserverFrozen:true,sealedTestWithoutMetrics:true},
        old60sDataLabelsModelsAndSplitsUnchanged:true,newModelsTrained:0,normalizationFitted:false,modelTestOpened:false,
        readyForObservedGraphConversion:completed===144&&errors===0&&unresolved===0,readyForTraining:false,formalTrainingEligible:false};
    finite(report);return{report,publicRows,developmentRecords};
}
export function publishCollection(state,ledger,projection,readOnly=false){
    const result=collectionReport(state,ledger,projection),files={'quality-report.json':json(result.report),'progress-index.jsonl':result.publicRows.map(json).join(''),
        'development-evaluations.jsonl':result.developmentRecords.map(r=>json({candidateId:r.candidateId,reservedRole:r.reservedRole,evaluation:r.evaluation,
            physicalContextHash:r.sourcePhysicalContextHash??r.physicalContextHash,formalTrainingEligible:false})).join('')},
        manifest={physicalContextHash:state.physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            resultEnvelopes:Object.fromEntries(projection.rows.filter(r=>['completed','execution-error'].includes(r.runStatus)).map(r=>['ledger/results/'+r.candidateId+'.json',r.envelopeSHA256]))},
        hash=digest(json(manifest)),directory=resolve(state.output,'reports',hash);
    if(!readOnly)mkdirSync(directory,{recursive:true});for(const[f,c]of Object.entries({...files,'output-manifest.json':json(manifest)}))immutable(resolve(directory,f),c,readOnly);
    updatePointer(resolve(state.output,'latest-report.json'),{physicalContextHash:state.physicalContextHash,reportDirectory:'reports/'+hash,manifestSHA256:hash},readOnly);
    return{reportDirectory:relative(root,directory).replaceAll('\\','/'),...result.report};
}
export async function prepareCollection(){
    const parent=await loadCollectionParent(),protectedBefore=collectionProtectedSnapshot();await initializeChannelRapier();
    const context={version:VERSION,authorization:{source:'user-continue-after-P54A-next-step',candidateGeneration:0,newPhysicalTrials:132,
            explicitDevelopmentReferencesAdmitted:12,trainingRuns:0,modelTestOpenings:0,physicsOverridesAllowed:false},
        datasetProtocolContextHash:P54A_HASH,protocolManifestSHA256:digest(readFileSync(resolve(root,P54A_DIRECTORY,'output-manifest.json'))),
        prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,P54A_QA,'output-manifest.json'))),sourceHashes:sources(),protectedSnapshotSHA256:digest(json(protectedBefore)),
        runtimeVersion:COLLECTION_RUNTIME_VERSION,runtime:{node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()},
        physics:DIAGNOSTIC_PHYSICS,observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        assetHashes:parent.assets,basinSHA256:digest(json(parent.args.basinEvidence)),candidateBindingsSHA256:digest(json(parent.bindings)),
        executionRowsSHA256:digest(json(parent.rows)),admissionSHA256:digest(json(parent.admitted)),authorizedIds:parent.rows.map(r=>r.candidateId),
        fullDatasetIds:parent.bindings.map(r=>r.candidateId),testLabelsEncrypted:true,sourceDiagnosticFlagsUnmodified:true,formalTrainingEligible:false},
        physicalContextHash=digest(json(context)),output=resolve(root,directoryRoot,physicalContextHash.slice(0,16));mkdirSync(output,{recursive:true});
    const freeze=resolve(output,'freeze-record.json'),frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),
        files={'context-manifest.json':json(context),'execution-plan.json':json({version:VERSION,physicalContextHash,rows:parent.rows,formalTrainingEligible:false}),
            'admitted-references.jsonl':parent.admitted.map(json).join(''),'protected-before.json':json(protectedBefore),
            'freeze-record.json':json({physicalContextHash,frozenAtUtc,beforeAnyNewClaim:true,newTrialsAuthorized:132,referencesAdmitted:12,
                modelTestOpened:false,formalTrainingEligible:false})};
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c);
    immutable(resolve(output,'plan-manifest.json'),json({physicalContextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}));
    const state={...parent,context,physicalContextHash,output};assertFrozen(state);need(stable(collectionProtectedSnapshot())===stable(protectedBefore),'protected-input-changed');
    const ledger=ledgerFor(state);return{output:relative(root,output).replaceAll('\\','/'),executedThisRun:0,...publishCollection(state,ledger,ledger.recover())};
}
export async function loadCollection(directory){
    const output=realpathSync(resolve(root,directory)),allowed=realpathSync(resolve(root,directoryRoot));
    need(dirname(output)===allowed&&/^[a-f0-9]{16}$/.test(basename(output)),'directory-scope');
    const context=read(resolve(output,'context-manifest.json')),physicalContextHash=digest(json(context)),manifest=pinManifest(output,'plan-manifest.json');
    need(manifest.physicalContextHash===physicalContextHash&&basename(output)===physicalContextHash.slice(0,16),'execution-context-hash');
    const parent=await loadCollectionParent();await initializeChannelRapier();
    need(context.version===VERSION&&context.datasetProtocolContextHash===P54A_HASH&&context.authorization.newPhysicalTrials===132
        &&context.authorization.explicitDevelopmentReferencesAdmitted===12&&context.authorization.trainingRuns===0&&context.authorization.modelTestOpenings===0
        &&context.authorization.physicsOverridesAllowed===false&&context.runtimeVersion===COLLECTION_RUNTIME_VERSION
        &&stable(context.runtime)===stable({node:process.version,platform:process.platform,arch:process.arch,engine:RAPIER.version()})
        &&stable(context.physics)===stable(DIAGNOSTIC_PHYSICS)&&context.observerVersion===HORIZON_OBSERVER_VERSION&&context.labelVersion===HORIZON_LABEL_VERSION
        &&context.scopeVersion===EXTENDED_SCOPE_VERSION&&context.assetHashes&&stable(context.assetHashes)===stable(parent.assets)
        &&context.basinSHA256===digest(json(parent.args.basinEvidence))&&context.candidateBindingsSHA256===digest(json(parent.bindings))
        &&context.executionRowsSHA256===digest(json(parent.rows))&&context.admissionSHA256===digest(json(parent.admitted))
        &&stable(context.authorizedIds)===stable(parent.rows.map(r=>r.candidateId))&&stable(context.fullDatasetIds)===stable(parent.bindings.map(r=>r.candidateId))
        &&context.testLabelsEncrypted===true&&context.sourceDiagnosticFlagsUnmodified===true&&context.formalTrainingEligible===false,'plan-context-drift');
    const before=read(resolve(output,'protected-before.json')),plan=read(resolve(output,'execution-plan.json')),freeze=read(resolve(output,'freeze-record.json'));
    need(digest(json(before))===context.protectedSnapshotSHA256&&stable(collectionProtectedSnapshot())===stable(before)
        &&stable(plan.rows)===stable(parent.rows)&&plan.physicalContextHash===physicalContextHash
        &&readFileSync(resolve(output,'admitted-references.jsonl'),'utf8')===parent.admitted.map(json).join('')
        &&freeze.physicalContextHash===physicalContextHash&&freeze.beforeAnyNewClaim&&freeze.newTrialsAuthorized===132&&freeze.referencesAdmitted===12
        &&Number.isFinite(Date.parse(freeze.frozenAtUtc)),'frozen-plan-or-protected-data-drift');
    const state={...parent,context,physicalContextHash,output};assertFrozen(state);return state;
}
export async function runCollection({directory,verifyOnly=false,maxNew=12,log=console.log,...extra}={}){
    need(directory&&typeof verifyOnly==='boolean'&&Number.isInteger(maxNew)&&maxNew>=1&&maxNew<=132&&typeof log==='function'&&!Object.keys(extra).length,'invalid-options');
    const state=await loadCollection(directory),ledger=ledgerFor(state,verifyOnly),before=collectionProtectedSnapshot();let projection=ledger.recover(),executedThisRun=0;
    need(!projection.counts['interrupted-unresolved'],'unresolved-claim-no-auto-rerun');
    if(!verifyOnly)for(const row of state.rows){
        if(executedThisRun>=maxNew)break;if(projection.rows.find(r=>r.candidateId===row.candidateId).runStatus!=='not-run')continue;
        assertFrozen(state);const claim=ledger.claim(row.candidateId);need(claim,'concurrent-or-existing-result');
        const candidate=state.sourceRows.find(e=>e.candidate.candidateId===row.candidateId).candidate,options=collectionOptions(state,row);let record;
        try{record=await runCollectionTrial(candidate,options);validateCollectionRecord(record,candidate,options);}
        catch(error){record=collectionExecutionError(candidate,options,error);}
        ledger.commit(row.candidateId,record,claim);executedThisRun++;projection=ledger.recover();
        const progress=publishCollection(state,ledger,projection);log(json({candidateId:row.candidateId,reservedRole:row.reservedRole,
            runStatus:record.runStatus,newTrialsRecorded:progress.newTrialsRecorded,completed:progress.completed,notRun:progress.notRun,
            sealed:row.reservedRole==='test-sealed-new'}).trim());
        if(record.runStatus==='execution-error')break;
    }
    assertFrozen(state);need(stable(collectionProtectedSnapshot())===stable(before),'protected-input-changed');
    return{output:relative(root,state.output).replaceAll('\\','/'),executedThisRun,...publishCollection(state,ledger,projection,verifyOnly)};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const args=process.argv.slice(2);let result;
    if(args.length===1&&args[0]==='--prepare-only')result=await prepareCollection();
    else{need(['--run','--verify-only'].includes(args[0])&&args[1]==='--directory'&&args[2]
        &&(args.length===3||args.length===5&&args[3]==='--max-new'&&args[0]==='--run'),'usage: --prepare-only | --run --directory DIR [--max-new N] | --verify-only --directory DIR');
        result=await runCollection({directory:args[2],verifyOnly:args[0]==='--verify-only',maxNew:args.length===5?Number(args[4]):12,log:value=>process.stderr.write(value+'\n')});}
    console.log(JSON.stringify(result,null,2));if(result.executionErrors||result.unresolved)process.exitCode=1;
}catch(error){console.error(error.stack);process.exitCode=1;}}
