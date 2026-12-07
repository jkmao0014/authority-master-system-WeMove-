// P54-Q: new graph-preparation view, never relabel raw diagnostics or run physics.
import {readFileSync,mkdirSync} from 'node:fs';
import {resolve,relative} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';
import {loadSources,validateClosure,PATHS} from './audit-physical-training-admission.mjs';
import {loadTrainRows,loadRecord} from './analyze-horizon120-prefix-reachability.mjs';
import {exclusions} from './prepare-descent-controlled-pilot.mjs';
import {physicalProtectedSnapshot,GEOMETRY} from './run-short-prefix-reuse-physical.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {pin} from './prepare-horizon120-supplement.mjs';
import {reviewObservation,auditPairs,coverageSummary,need} from './lib/physical-training-admission.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';
import {stable,finite} from './lib/extended-scope-data-protocol.mjs';
export const VERSION='physical120-graph-preparation-source-p54q-v1';
export const PHYSICAL='output/short-prefix-reuse-physical/p54p-v1/488ed72998a931cd';
export const QA='output/short-prefix-reuse-physical-qa/p54p-v1/2026-10-23T13-11-52-664Z';
export const VOCAB='ml/data/horizon120-observed-graph/p54c-v1/6c508967c02659ba/vocabulary.json';
export const protectedSnapshot=()=>({old:physicalProtectedSnapshot(),physical:treeHashes(resolve(root,PHYSICAL)),qa:treeHashes(resolve(root,QA))});
export function validateRoles(values,components){
    const ids=new Set(),roles=new Map();
    for(const v of values){const r=v.geometry,id=r.candidateId,c=components.get(id);
        need(!ids.has(id)&&c&&['train-new','validation-new'].includes(r.reservedRole),'graph-source-identity-role');ids.add(id);
        need(!roles.has(c)||roles.get(c)===r.reservedRole,'graph-component-leakage');roles.set(c,r.reservedRole);
        need(v.observation.candidateId===id&&v.observation.reservedRole===r.reservedRole,'graph-observation-correspondence');
        if(r.reservedRole==='validation-new')need(v.observation.runStatus==='not-run'&&v.observation.evaluation===null,'validation-outcomes-forbidden');
    }
    return true;
}
export function prepare({verifyOnly=false}={}){
    const before=protectedSnapshot(),source=loadSources();pin(GEOMETRY);pin(QA);
    const proof=read(resolve(root,QA,'verification-report.json'));
    need(proof.allEngineeringChecksPassed&&proof.physicalComplete&&!proof.testOpened,'P54P-prerequisite');
    for(const[f,h]of Object.entries(proof.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'P54P-code-drift');
    const o=read(resolve(root,GEOMETRY,'generated-controls.json')),
        allFacts=[...source.allFacts,...o.entries.map(e=>e.facts)],exclude=exclusions(),
        rows=new Map(loadTrainRows().map(v=>[v.geometry.candidateId,v.geometry]));
    for(const e of read(resolve(root,PATHS.supplementGeometry,'rebuilt-entries.json')))rows.set(e.row.candidateId,e.row);
    for(const e of [...source.descent.entries,...source.tail.entries,...o.entries])rows.set(e.row.candidateId,e.row);
    const observations=[...source.observations],bindings=[...source.rawBindings],
        pointer=read(resolve(root,PHYSICAL,'latest-report.json')),reportDir=resolve(root,PHYSICAL,pointer.reportDirectory);
    need(digest(readFileSync(resolve(reportDir,'output-manifest.json')))===pointer.manifestSHA256,'P54P-report-hash');
    const manifest=pin(reportDir),physicalContext=read(resolve(root,PHYSICAL,'context-manifest.json'));
    need(digest(json(physicalContext))===pointer.physicalContextHash&&physicalContext.authorizedIds.length===12,'P54P-context');
    for(const e of o.entries){
        const id=e.row.candidateId;need(e.row.reservedRole==='train-new'&&physicalContext.authorizedIds.includes(id),'P54P-role-before-label-open');
        const envelope='ledger/results/'+id+'.json',sourceEnvelope=PHYSICAL+'/'+envelope,bytes=readFileSync(resolve(root,sourceEnvelope)),saved=JSON.parse(bytes);
        need(manifest.resultEnvelopes[envelope]===digest(bytes),'P54P-envelope-hash');
        const provenance={candidateId:id,cohort:'short-prefix-reuse12',sourceEnvelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:saved.recordSHA256,sourcePhysicalContextHash:pointer.physicalContextHash},
            record=loadRecord(e.row,provenance);
        observations.push(reviewObservation({row:e.row,facts:e.facts,record,cohort:provenance.cohort,provenance,candidate:e.candidate}));bindings.push(provenance);
    }
    need(observations.length===120&&observations.every(r=>r.runStatus==='completed'),'complete120-no-failure-dropping');
    const closure=validateClosure(allFacts,observations.map(o=>o.candidateId),exclude.blockedAliases,source.reserved.map(r=>r.candidateId)),
        inputs=bindings.map(b=>{const row=rows.get(b.candidateId),r=loadRecord(row,b);return {version:VERSION,geometry:row,
            observation:{...b,candidateId:r.candidateId,reservedRole:row.reservedRole,runStatus:r.runStatus,evaluation:r.evaluation,termination:r.termination,executionError:r.executionError,
                sourceCandidateSHA256:r.candidateSHA256,sourceDiagnosticOnly:r.diagnosticOnly,sourceTrainingEligible:r.trainingEligible,sourceFormalTrainingEligible:r.formalTrainingEligible,
                labelAvailability:'observed-development',rawSourceFlagsNotRewritten:true},
            componentId:closure.byId.get(row.candidateId),graphPreparationEligible:true,trainingAuthorized:false,formalTrainingEligible:false};});
    for(const item of source.reserved){const row=rows.get(item.candidateId);need(row?.reservedRole==='validation-new','reserved-validation-static-role');
        inputs.push({version:VERSION,geometry:row,observation:{candidateId:row.candidateId,reservedRole:'validation-new',runStatus:'not-run',evaluation:null,executionError:null,labelAvailability:'not-run'},
            componentId:closure.byId.get(row.candidateId),graphPreparationEligible:true,trainingAuthorized:false,formalTrainingEligible:false});}
    validateRoles(inputs,closure.byId);
    const paired=auditPairs(observations,closure.byId),coverage=coverageSummary(observations,paired.pairs,closure.byId),
        pairs=paired.pairs.map(p=>({...p,rankingLabelMask:p.usableObservedTimePair,rankingTarget:p.usableObservedTimePair?Math.sign(p.firstMinusSecondSuccessfulTime):null,
            labelMeaning:'observed successful effective-time order; not globally optimal',graphPreparationEligible:true,trainingAuthorized:false})),
        componentAudit={allComponents:closure.components,observedTrainComponents:closure.touched.map(c=>c.componentId),
            validationComponents:[...new Set(source.reserved.map(r=>closure.byId.get(r.candidateId)))],ancestorResourceShapeClosureApplied:true,
            noHeldoutOrQuarantineOverlap:true,statisticalIndependenceProven:false},
        quality={version:VERSION,trainingObservations:120,unlabelledValidationGraphs:36,testGraphsExported:0,validationLabelReads:0,testLabelReads:0,
            sourceStaticCandidates:allFacts.length,sourceComponents:closure.components.length,trainComponents:closure.touched.length,
            independentValidationComponents:componentAudit.validationComponents.length,completed:120,retainedFailures:coverage.overall.physicalFailures,
            captured:coverage.overall.captured,notRunTrain:0,executionErrorTrain:0,old96StillNotRun:source.remaining.length,
            strictPairs:pairs.length,rankingLabelledPairs:pairs.filter(p=>p.rankingLabelMask).length,
            rawFlagsPreserved:true,sourceContextAndRecordHashesVerified:true,noComponentLeakage:true,
            vocabularyPolicy:'unchanged frozen static catalogue; no outcome/heldout fitting',newPhysicalRuns:0,optimizerSteps:0,newModelsTrained:0,
            readyForInterfaceSmoke:true,readyForIndependentModelSelection:false,trainingAuthorized:false,formalTrainingEligible:false},
        vocabularyBytes=readFileSync(resolve(root,VOCAB),'utf8'),registry=JSON.parse(vocabularyBytes);
    need(registry.validationOrTestUsedToFit===false&&registry.outcomeLabelsUsedToFit===false,'frozen-catalogue-origin');
    finite({inputs,pairs,quality});
    const files={'graph-inputs.jsonl':inputs.map(json).join(''),'input-index.json':json(inputs.map(v=>({candidateId:v.geometry.candidateId,reservedRole:v.geometry.reservedRole,
            componentId:v.componentId,inputLineSHA256:digest(json(v))}))),
        'source-bindings.json':json(bindings),'spatial-pairs.json':json(pairs),'coverage-summary.json':json(coverage),
        'component-audit.json':json(componentAudit),'quality-report.json':json(quality),'vocabulary.json':vocabularyBytes,'protected-before.json':json(before)},
        context={version:VERSION,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),sourceManifests:source.manifests,
            additionalInputHashes:Object.fromEntries([GEOMETRY+'/output-manifest.json',QA+'/output-manifest.json',relative(root,resolve(reportDir,'output-manifest.json')).replaceAll('\\','/'),VOCAB].map(f=>[f,digest(readFileSync(resolve(root,f)))])),
            dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),sourceProtocols:[...new Set(inputs.map(v=>v.geometry.provenance.protocolVersion))].sort(),
            splitCounts:{'train-new':120,'validation-new':36},testPolicy:'old36 sealed; no test features or labels exported',validationPolicy:'new36 static only; no independent evaluation labels collected',
            trainingAuthorized:false,formalTrainingEligible:false},hash=digest(json(context)),output=resolve(root,'output/physical120-graph-source/p54q-v1',hash.slice(0,16));
    files['context.json']=json(context);if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash:hash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(before)===stable(protectedSnapshot()),'protected-history-mutated');
    return {output:relative(root,output).replaceAll('\\','/'),contextHash:hash,...quality};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const args=process.argv.slice(2);need(args.length===0||args.length===1&&args[0]==='--verify-only','usage [--verify-only]');
    console.log(JSON.stringify(prepare({verifyOnly:args.length===1}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
