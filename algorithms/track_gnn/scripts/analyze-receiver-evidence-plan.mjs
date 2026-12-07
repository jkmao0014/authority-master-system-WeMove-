import {readFileSync,existsSync,mkdirSync} from 'node:fs';
import {resolve,relative} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';
import {snapshot as history} from './prepare-hard-ranking-gap-fill.mjs';
import {pin,STATIC} from './prepare-hard-ranking-geometry.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';
import {stable,finite} from './lib/extended-scope-data-protocol.mjs';
import {createHorizonContract,DIAGNOSTIC_PHYSICS} from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import {VERSION,DROP,need,trainingRowView,envelopeContext,analyzeRecordedRoute,summarize,curvePlan} from './lib/receiver-evidence-plan.mjs';
export const GRAPH='ml/data/observed-validation-graph/p54u-v1/9c65047325a2f4d3',
    AJ='ml/diagnostics/physical120-mechanism-errors/p54aj-v1/9040f924b2d6ffd0',
    AJQA='output/weak-mechanism-diagnosis-qa/p54aj-v1/2026-10-24T08-19-40-497Z',
    AG='output/hard-ranking-gap-fill/p54ag-v1/fc81b36f64720df1',
    AI='ml/experiments/observed-validation-development/p54ai-v1/884015bd41ee67f1',
    K='output/descent-landing-diagnosis/p54k-v1/c5c51665d4271260',
    RUNTIME='output/horizon120-supplement-geometry/p54g-v1/81b0da5adc56c041/runtime-inputs.json';
export const protectedSnapshot=()=>({history:history(),ai:treeHashes(resolve(root,AI)),aj:treeHashes(resolve(root,AJ)),
    ajqa:treeHashes(resolve(root,AJQA)),ag:treeHashes(resolve(root,AG))});
const parseLines=path=>readFileSync(resolve(root,path),'utf8').trim().split('\n').map(JSON.parse);
export function loadSources(){
    pin(GRAPH,'data-manifest.json');pin(AJ);pin(AJQA);pin(AG);pin(K);
    const q=read(resolve(root,AJQA,'verification-report.json'));
    need(q.allChecksPassed&&q.unitAndFrozenEvidenceTests===20&&!q.testOpened&&q.newPhysicalRuns===0,'AJ-QA');
    for(const[f,h]of Object.entries(q.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'AJ-source-drift');
    const ajProtocol=read(resolve(root,AJ,'protocol.json'));
    for(const[f,h]of Object.entries(ajProtocol.inputHashes))need(digest(readFileSync(resolve(root,f)))===h,'AJ-input-drift');
    const graphs=parseLines(GRAPH+'/train-new.jsonl');need(graphs.length===120&&graphs.every(g=>g.reservedRole==='train-new'),'TRAIN120-only');
    const inputs={},bindFile=f=>{inputs[f]=digest(readFileSync(resolve(root,f)));};
    for(const[d,name]of [[GRAPH,'data-manifest.json'],[AJ,'output-manifest.json'],[AJQA,'output-manifest.json'],[AG,'output-manifest.json'],[K,'output-manifest.json']]){
        bindFile(d+'/'+name);for(const f of Object.keys(read(resolve(root,d,name)).files))bindFile(d+'/'+f);}
    const entries=[];
    for(const[d,f]of STATIC){pin(d);bindFile(d+'/output-manifest.json');bindFile(d+'/'+f);const v=read(resolve(root,d,f));entries.push(...v.entries,...(v.unpooledEntries??[]));}
    const byId=new Map(entries.map(e=>[e.row.candidateId,e])),runtime=read(resolve(root,RUNTIME));bindFile(RUNTIME);
    need(digest(readFileSync(resolve(root,RUNTIME)))===digest(readFileSync(resolve(root,AG,'runtime-inputs.json'))),'frozen-runtime-byte-parity');
    for(const[f,h]of Object.entries(runtime.assetMeshes)){
        // assetMeshes is a map of model names to pinned mesh hashes/metadata;
        // exact runtime bytes are bound above; actual execution assets stay frozen.
        need(h!==null&&f.length>0,'runtime-asset-binding');
    }
    const drop=graphs.filter(g=>g.mechanism===DROP),bindings=[];
    need(drop.length===40&&drop.filter(g=>g.labels.classificationRaw[0]).length===24,'fixed40drop24captured');
    for(const g of drop){
        const obs=g.observationProvenance,file=obs.sourceEnvelope,path=resolve(root,file),bytes=readFileSync(path),envelope=JSON.parse(bytes),r=envelope.record,e=byId.get(g.candidateId);
        need(e&&r.reservedRole==='train-new','candidate-role');trainingRowView(e.row,g);
        need(digest(bytes)===obs.sourceEnvelopeSHA256&&digest(json(r))===obs.sourceRecordSHA256&&envelope.recordSHA256===obs.sourceRecordSHA256,'raw-envelope-record-binding');
        const {envelopeSHA256,...body}=envelope;need(envelopeSHA256===digest(json(body)),'envelope-self-hash');
        need(r.candidateId===g.candidateId&&r.candidateSHA256===digest(JSON.stringify(e.candidate)),'candidate-physical-binding');
        need(r.physicalContextHash===obs.sourcePhysicalContextHash&&envelopeContext(envelope)===r.physicalContextHash,'physical-context');
        need(r.runStatus==='completed'&&r.executionError===null&&r.trialIndex===0,'valid-completed-once');
        need(stable(r.evaluation)===stable(obs.evaluation)&&stable(r.physics)===stable(DIAGNOSTIC_PHYSICS),'label-and-physics-match');
        need(r.formalTrainingEligible===false&&r.trainingEligible===false,'raw-eligibility-preserved');
        bindFile(file);bindings.push({candidateId:g.candidateId,sourceEnvelope:file,envelopeSHA256:digest(bytes),recordSHA256:digest(json(r)),
            candidateArtifactSHA256:digest(json(e.candidate)),physicalContextHash:r.physicalContextHash,trajectorySamples:r.trajectory.length,
            cohort:obs.cohort,reservedRole:'train-new',sourceStaticRole:e.row.reservedRole});
    }
    return{graphs,drop,byId,runtime,bindings,inputs,prior:parseLines(K+'/case-diagnostics.jsonl'),
        proposal:read(resolve(root,AJ,'diagnosis-report.json')).proposedNextEvidence,
        pending:read(resolve(root,AG,'combined-selected-entries.json')),closure:read(resolve(root,AG,'component-audit.json'))};
}
export function analyze({verifyOnly=false,log=()=>{}}={}){
    const before=protectedSnapshot(),s=loadSources(),sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url)),
        extraFiles=['tests/receiver-evidence-plan.test.mjs','scripts/verify-receiver-evidence-plan.mjs'],
        extraHashes=Object.fromEntries(extraFiles.map(f=>[f,digest(readFileSync(resolve(root,f)))])),
        protocol={version:VERSION,inputHashes:s.inputs,sourceHashes,extraHashes,sourceBindings:s.bindings,
            selectedCandidateIds:s.drop.map(g=>g.candidateId),selection:'all40 completed TRAIN drop routes including24 capture references, not failure-only',
            curveCandidateIds:s.proposal.proposedCandidateIds,physics:DIAGNOSTIC_PHYSICS,
            newPhysicalRunsAuthorized:0,trainingRunsAuthorized:0,posthocReadOnlyDiagnostic:true,testOpened:false,formalTrainingEligible:false},
        h=digest(json(protocol)),output=resolve(root,'output/receiver-evidence-curve-plan/p54ak-v1',h.slice(0,16));
    if(verifyOnly)need(existsSync(resolve(output,'freeze-record.json')),'completed-plan-required');else mkdirSync(output,{recursive:true});
    immutable(resolve(output,'protocol.json'),json(protocol),verifyOnly);
    if(!existsSync(resolve(output,'freeze-record.json')))immutable(resolve(output,'freeze-record.json'),json({protocolSHA256:h,
        frozenAtUtc:new Date().toISOString(),beforeSavedTrajectoryReplay:true,priorOutcomesKnown:true,physicalExecutionAuthorized:false}),verifyOnly);
    const cases=[];
    for(const g of s.drop){
        const record=read(resolve(root,g.observationProvenance.sourceEnvelope)).record,e=s.byId.get(g.candidateId),
            contract=createHorizonContract(e.candidate,s.runtime.basinEvidence),c=analyzeRecordedRoute(record,contract,trainingRowView(e.row,g)),
            prior=s.prior.find(p=>p.candidateId===g.candidateId);
        if(prior)for(const key of ['receiverExitCrossingsAfterLanding','eventTransitions','futureExitFailureTriggers','terminalExitPosition'])
            need(stable(c.detail[key])===stable(prior[key]),'prior-K-evidence-parity');
        cases.push({...c,cohort:g.observationProvenance.cohort,priorKComparisonPassed:prior?true:null});
        log('已保存轨迹核对 '+cases.length+'/40：'+g.candidateId);
    }
    const summary=summarize(cases),plan=curvePlan(s.proposal,s.pending,s.closure,new Set(s.graphs.map(g=>g.candidateId)),
        s.runtime.basinEvidence,createHorizonContract,DIAGNOSTIC_PHYSICS);
    for(const batch of plan.batches)for(const row of batch.rows){
        const e=s.pending.find(e=>e.row.candidateId===row.candidateId);row.candidateArtifactSHA256=digest(json(e.candidate));
        row.plannedContractInputSHA256=digest(json(createHorizonContract(e.candidate,s.runtime.basinEvidence).semanticInput));}
    const planBytes=json(plan),quality={version:VERSION,routes:40,capturedReferences:24,noncapturedRoutes:16,
        uniqueCandidateIds:new Set(cases.map(c=>c.candidateId)).size===40,
        fullStoredSamplesReplayed:s.bindings.reduce((n,b)=>n+b.trajectorySamples,0),
        all40OriginalEvaluationsExactlyReproduced:summary.replayExactlyMatches,
        comparedPriorKDropRoutes:cases.filter(c=>c.priorKComparisonPassed).length,
        rawEnvelopeAndCandidateContextsVerified:true,plannedCurveCandidates:plan.plannedTrials,plannedWholePools:plan.batches.length,
        curvePlanSHA256:digest(planBytes),physicsExecutionAuthorized:false,newPhysicalRuns:0,modelForwards:0,optimizerSteps:0,
        validationLabelReads:0,testOpened:false,readyForPhysics:false,formalTrainingEligible:false};
    finite([cases,summary,plan,quality]);
    const files={'source-bindings.json':json(s.bindings),'receiver-cases.jsonl':cases.map(json).join(''),
        'receiver-summary.json':json(summary),'curve-annotation-plan.json':planBytes,'quality-report.json':json(quality)};
    need(stable(protectedSnapshot())===stable(before),'history-mutated');
    for(const[f,hash]of Object.entries({...s.inputs,...sourceHashes,...extraHashes}))need(digest(readFileSync(resolve(root,f)))===hash,'source-during-analysis-mutated');
    for(const[f,bytes]of Object.entries(files))immutable(resolve(output,f),bytes,verifyOnly);
    const all=['protocol.json','freeze-record.json',...Object.keys(files)],manifest={protocolSHA256:h,
        files:Object.fromEntries(all.map(f=>[f,digest(readFileSync(resolve(output,f)))]))};
    immutable(resolve(output,'output-manifest.json'),json(manifest),verifyOnly);
    return{output:relative(root,output).replaceAll('\\','/'),protocolSHA256:h,...quality,summary:summary.categories,
        byteReproduced:verifyOnly,protectedHistoryUnchanged:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const args=process.argv.slice(2);need(args.length===1&&['--analyze','--verify-only'].includes(args[0]),'usage --analyze | --verify-only');
    console.log(JSON.stringify(analyze({verifyOnly:args[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
