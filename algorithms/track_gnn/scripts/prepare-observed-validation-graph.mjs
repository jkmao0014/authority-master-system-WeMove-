// P54-U: join fixed TRAIN120 with the separately collected VAL36, without physics/model execution.
import {readFileSync,mkdirSync} from 'node:fs';
import {resolve,relative} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';
import {physicalProtectedSnapshot} from './run-validation36-physical.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {pin} from './prepare-horizon120-supplement.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';
import {stable,finite} from './lib/extended-scope-data-protocol.mjs';
export const VERSION='physical120-validation36-observed-source-p54u-v1';
export const SOURCE='output/physical120-graph-source/p54q-v1/95ae6df5d10eb4a9';
export const GRAPHS='ml/data/physical120-graph/p54q-v1/701dbb5e6a741209';
export const PHYSICAL='output/validation36-physical/p54t-v1/72c4d7b9d7fee9f1';
export const QA='output/validation36-physical-qa/p54t-v1/2026-10-23T15-37-33-268Z';
export const PLAN='output/independent-validation36-plan/p54r-v1/3e474f07dc0e0d0f';
export const protectedSnapshot=()=>({old:physicalProtectedSnapshot(),physical:treeHashes(resolve(root,PHYSICAL)),qa:treeHashes(resolve(root,QA))});
const need=(ok,msg)=>{if(!ok)throw Error('P54U-'+msg);};
export function validateObservation(row,envelope,context,binding,candidate){
    const {envelopeSHA256,...body}=envelope,r=envelope.record;
    need(row.reservedRole==='validation-new'&&binding.reservedRole===row.reservedRole,'validation-role');
    need(envelopeSHA256===digest(json(body))&&envelope.recordSHA256===digest(json(r)),'envelope-record-hash');
    need(envelope.candidateId===row.candidateId&&r.candidateId===row.candidateId&&binding.candidateId===row.candidateId,'candidate-binding');
    need(envelope.contextHash===context&&r.physicalContextHash===context,'physical-context');
    // Runtime hashes JSON without a newline; artifact manifests include one. Verify both, never conflate them.
    need(candidate?.candidateId===row.candidateId&&digest(json(candidate))===binding.candidateArtifactSHA256
        &&r.candidateSHA256===digest(JSON.stringify(candidate))&&r.reservedRole===row.reservedRole,'candidate-artifact-binding');
    need(r.runStatus==='completed'&&r.executionError===null&&r.trialIndex===0,'completed-once');
    need(r.diagnosticOnly===true&&r.trainingEligible===false&&r.formalTrainingEligible===false,'raw-flags');
    need(stable(r.physics)===stable(row.static.physics)&&r.physics.maxTime===120,'frozen-physics');
    need(r.evaluation.labelMask===true&&r.evaluation.observationHorizonSeconds===120
        &&r.evaluation.labelVersion==='ordered-registered-transfers-first-MK-active-scope-120s-diagnostic-p53b-v1'
        &&typeof r.evaluation.captured==='boolean'&&r.evaluation.captureLabel===Number(r.evaluation.captured)
        &&r.termination===r.evaluation.termination&&(r.termination==='captured')===r.evaluation.captured,'raw-label-contract');
    need(Array.isArray(r.trajectory)&&r.trajectory.length>0,'full-trajectory-retained');finite(r);return r;
}
export function validateRoles(values,audit){
    need(values.length===156&&new Set(values.map(v=>v.geometry.candidateId)).size===156,'156-unique');
    const owners=new Map(audit.allComponents.flatMap(c=>c.candidateIds.map(id=>[id,c.componentId]))),roles=new Map(),counts={};
    need(owners.size===1689&&audit.ancestorResourceShapeClosureApplied&&audit.noHeldoutOrQuarantineOverlap,'full-closure');
    for(const v of values){const r=v.geometry,o=v.observation;
        need(['train-new','validation-new'].includes(r.reservedRole)&&o.candidateId===r.candidateId&&o.reservedRole===r.reservedRole,'id-role');
        need(owners.get(r.candidateId)===v.componentId&&(!roles.has(v.componentId)||roles.get(v.componentId)===r.reservedRole),'component-leakage');
        need(o.runStatus==='completed'&&o.rawSourceFlagsNotRewritten&&v.trainingAuthorized===false&&v.formalTrainingEligible===false,'source-admission');
        roles.set(v.componentId,r.reservedRole);counts[r.reservedRole]=(counts[r.reservedRole]??0)+1;
    }
    need(counts['train-new']===120&&counts['validation-new']===36,'frozen-counts');return true;
}
export function prepare({verifyOnly=false}={}){
    const before=protectedSnapshot(),old=pin(SOURCE),proof=read(resolve(root,QA,'verification-report.json'));pin(QA);pin(PLAN);
    need(old.contextHash===digest(readFileSync(resolve(root,SOURCE,'context.json'))),'old-context');
    need(proof.allEngineeringChecksPassed&&proof.physicalComplete&&proof.completed===36&&proof.executionErrors===0
        &&proof.readyForVersionedObservedValidationGraphs&&!proof.testOpened,'physical-QA');
    for(const[f,h]of Object.entries(proof.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'physical-QA-code-drift');
    const gm=read(resolve(root,GRAPHS,'data-manifest.json'));
    need(gm.contextHash===digest(readFileSync(resolve(root,GRAPHS,'context.json'))),'frozen-graph-context');
    for(const[f,h]of Object.entries(gm.files))need(digest(readFileSync(resolve(root,GRAPHS,f)))===h,'frozen-graph-file');
    const pc=read(resolve(root,PHYSICAL,'context-manifest.json')),physicalHash=digest(json(pc)),pointer=read(resolve(root,PHYSICAL,'latest-report.json')),
        report=resolve(root,PHYSICAL,pointer.reportDirectory);
    need(physicalHash===proof.physicalContextHash&&physicalHash===pointer.physicalContextHash&&pc.authorizedIds.length===36,'physical-context-pin');
    need(pointer.manifestSHA256===digest(readFileSync(resolve(report,'output-manifest.json'))),'final-report-pointer');
    const pm=pin(report),quality=read(resolve(report,'quality-report.json')),audit=read(resolve(root,SOURCE,'component-audit.json')),
        original=readFileSync(resolve(root,SOURCE,'graph-inputs.jsonl'),'utf8').trim().split('\n').map(JSON.parse),
        byId=new Map(pc.runRows.map(r=>[r.candidateId,r])),candidates=new Map(read(resolve(root,PLAN,'candidate-artifacts.json')).map(r=>[r.candidateId,r.candidate])),bindings=[];
    need(quality.completed===36&&quality.notRun===0&&quality.executionErrors===0&&quality.physicalComplete,'physical-complete');
    need(Object.keys(pm.resultEnvelopes).length===36,'36-result-envelopes');
    const values=original.map(v=>{
        if(v.geometry.reservedRole==='train-new')return {...v,version:VERSION};
        const id=v.geometry.candidateId,binding=byId.get(id),name='ledger/results/'+id+'.json',sourceEnvelope=PHYSICAL+'/'+name,
            bytes=readFileSync(resolve(root,sourceEnvelope)),envelope=JSON.parse(bytes);
        need(binding&&digest(bytes)===pm.resultEnvelopes[name],'final-envelope-hash');
        need(binding.graphInputSHA256===digest(json(v.geometry))&&binding.componentId===v.componentId,'original-geometry-binding');
        const r=validateObservation(v.geometry,envelope,physicalHash,binding,candidates.get(id)),obs={candidateId:id,reservedRole:'validation-new',
            runStatus:r.runStatus,evaluation:r.evaluation,termination:r.termination,executionError:r.executionError,
            sourceEnvelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:envelope.recordSHA256,sourcePhysicalContextHash:physicalHash,
            sourceCandidateSHA256:r.candidateSHA256,sourceDiagnosticOnly:r.diagnosticOnly,sourceTrainingEligible:r.trainingEligible,
            sourceFormalTrainingEligible:r.formalTrainingEligible,labelAvailability:'observed-development',rawSourceFlagsNotRewritten:true,
            cohort:'independent-validation36',sourceRuntimeVersion:r.runtimeVersion};bindings.push(obs);
        return {...v,version:VERSION,observation:obs};
    });validateRoles(values,audit);
    need(new Set(bindings.map(b=>b.candidateId)).size===36&&pc.authorizedIds.every(id=>bindings.some(b=>b.candidateId===id)),'exact36-correspondence');
    const valPairs=read(resolve(report,'paired-results.json')).map((p,i)=>({...p,pairId:'p54u-validation-pair-'+i,
        timeComparisonMask:p.successfulTimeComparisonMask,rankingLabelMask:p.usableObservedTimePair,trainingAuthorized:false}));
    need(valPairs.length===54&&valPairs.filter(p=>p.rankingLabelMask).length===6,'validation-pair-coverage');
    const files={'graph-inputs.jsonl':values.map(json).join(''),
        'input-index.json':json(values.map(v=>({candidateId:v.geometry.candidateId,reservedRole:v.geometry.reservedRole,componentId:v.componentId,inputLineSHA256:digest(json(v))}))),
        'validation-source-bindings.json':json(bindings),'validation-pairs.json':json(valPairs),'protected-before.json':json(before)};
    for(const f of ['vocabulary.json','train-normalization.json'])files[f]=readFileSync(resolve(root,GRAPHS,f),'utf8');
    files['train-pairs.json']=readFileSync(resolve(root,SOURCE,'spatial-pairs.json'),'utf8');
    files['component-audit.json']=readFileSync(resolve(root,SOURCE,'component-audit.json'),'utf8');
    const q={version:VERSION,trainingGraphs:120,labelledValidationGraphs:36,testExported:0,validationCaptured:8,
        validationFailures:28,trainPairs:74,validationPairs:54,usefulTrainPairs:27,usefulValidationPairs:6,usefulValidationPairComponents:2,
        rawFlagsUnchanged:true,geometryAndSplitOrderUnchanged:true,noClosureLeakage:true,normalizerAndVocabularyByteIdenticalToQ:true,
        newPhysicalRuns:0,optimizerSteps:0,testOpened:false,trainingAuthorized:false,formalTrainingEligible:false};
    files['quality-report.json']=json(q);
    const paths=[SOURCE+'/output-manifest.json',GRAPHS+'/data-manifest.json',QA+'/output-manifest.json',PLAN+'/output-manifest.json',PHYSICAL+'/context-manifest.json',
        relative(root,resolve(report,'output-manifest.json')).replaceAll('\\','/')],
        context={version:VERSION,sourceDirectory:SOURCE,previousGraphDirectory:GRAPHS,physicalDirectory:PHYSICAL,physicalContextHash:physicalHash,
            sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),upstreamHashes:Object.fromEntries(paths.map(f=>[f,digest(readFileSync(resolve(root,f)))])),
            dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            splitCounts:{'train-new':120,'validation-new':36},testPolicy:'old36 sealed; no test features or labels exported',
            normalizationPolicy:'reuse Q TRAIN120-only bytes; validation labels are evaluation-only',
            modelSelectionWarning:'8 validation successes and6 useful pairs in2 components; exploratory development only',trainingAuthorized:false,formalTrainingEligible:false},
        hash=digest(json(context)),output=resolve(root,'output/observed-validation-graph-source/p54u-v1',hash.slice(0,16));
    files['context.json']=json(context);if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash:hash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(before)===stable(protectedSnapshot()),'protected-history-mutated');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash:hash,...q};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const args=process.argv.slice(2);need(args.length===0||args.length===1&&args[0]==='--verify-only','usage [--verify-only]');
    console.log(JSON.stringify(prepare({verifyOnly:args.length===1}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
