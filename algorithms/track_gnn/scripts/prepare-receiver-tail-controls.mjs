import { readFileSync,mkdirSync,existsSync,realpathSync } from 'node:fs';import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadLongInputs } from './prepare-long-matched-geometry.mjs';
import { exclusions } from './prepare-descent-controlled-pilot.mjs';
import { landingProtectedSnapshot } from './analyze-descent-landing-gates.mjs';
import { pin } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,componentsFor } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,LIMITS,need,generate } from './lib/receiver-tail-control.mjs';
export const DIAGNOSIS='output/descent-landing-diagnosis/p54k-v1/c5c51665d4271260';
export const DIAGNOSIS_QA='output/descent-landing-diagnosis-qa/p54k-v1/2026-10-23T06-22-23-181Z';
export const SOURCE='output/descent-controlled-geometry/p54i-v1/00ae71b54cb50200';
export const PHYSICAL='output/descent-controlled-physical/p54j-v1/204b54e11daae3e8';
export const tailProtectedSnapshot=()=>({old:landingProtectedSnapshot(),diagnosis:treeHashes(resolve(root,DIAGNOSIS)),diagnosisQa:treeHashes(resolve(root,DIAGNOSIS_QA))});
export function loadParents(){
    pin(SOURCE);const all=read(resolve(root,SOURCE,'generated-pairs.json')),byId=new Map(all.entries.map(e=>[e.row.candidateId,e])),
        ids=all.pairs.map(p=>p.earlyCandidateId),parents=ids.map(id=>byId.get(id));
    need(ids.length===6&&new Set(ids).size===6&&parents.every(e=>e?.row.reservedRole==='train-new'&&e.candidate.recipe.arm==='early'),'fixed-early-parent-set');
    return{parents,allEntries:all.entries};
}
export function prepare({verifyOnly=false,log=()=>{}}={}){
    pin(DIAGNOSIS);pin(DIAGNOSIS_QA);const proof=read(resolve(root,DIAGNOSIS_QA,'verification-report.json'));
    need(proof.allEngineeringChecksPassed&&proof.freshChecks===154&&proof.newPhysicalRuns===0&&proof.sourceLabelChanges===0,'P54K-prerequisite');
    for(const[f,h]of Object.entries(proof.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'P54K-source-drift');
    need(digest(json(landingProtectedSnapshot()))===read(resolve(root,DIAGNOSIS,'context.json')).protectedSnapshotSHA256,'history-drift-since-P54K');
    const before=tailProtectedSnapshot(),{parents,allEntries}=loadParents(),{args}=loadLongInputs(),exclude=exclusions();
    for(const e of allEntries)exclude.oldLayouts.add(e.facts.layoutHash);
    const result=generate(parents,args,exclude),ids=new Set(result.entries.map(e=>e.row.candidateId)),
        closure=componentsFor([...exclude.rows.map(r=>r.facts),...allEntries.map(e=>e.facts),...result.entries.map(e=>e.facts)]),
        touched=closure.filter(c=>c.candidateIds.some(id=>ids.has(id)));
    need(touched.every(c=>!c.aliases.some(a=>exclude.blockedAliases.has(a))),'full-transitive-heldout-leakage');
    const runtimeInputs=read(resolve(root,SOURCE,'runtime-inputs.json'));
    need(runtimeInputs.geometryEvidenceContextHash===args.evidence.evidenceContextHash
        &&stable(runtimeInputs.basinEvidence)===stable(args.basinEvidence),'geometry-or-basin-evidence-drift');
    for(const m of new Set(result.entries.flatMap(e=>e.row.static.entities.map(x=>x.modelName))))
        need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===runtimeInputs.assetMeshes[m]?.sha256,'GLB-mesh-drift');
    log('真实几何配对 '+result.pairs.length+'/6；新候选 '+result.entries.length+'/12；缺口 '+result.deficits.length);
    const pointer=read(resolve(root,PHYSICAL,'latest-report.json')),report=resolve(root,PHYSICAL,pointer.reportDirectory);
    need(digest(readFileSync(resolve(report,'output-manifest.json')))===pointer.manifestSHA256,'historical-control-manifest');
    const physicalManifest=pin(report),controlRefs=allEntries.map(e=>{
        const envelope='ledger/results/'+e.row.candidateId+'.json',sourceEnvelopeSHA256=physicalManifest.resultEnvelopes[envelope];
        need(sourceEnvelopeSHA256&&digest(readFileSync(resolve(root,PHYSICAL,envelope)))===sourceEnvelopeSHA256,'historical-control-source');
        return{candidateId:e.row.candidateId,reservedRole:'train-new',sourcePhysicalContextHash:pointer.physicalContextHash,
            sourceEnvelope:PHYSICAL+'/'+envelope,sourceEnvelopeSHA256,
            purpose:'all12 fixed historical diagnostic references; never counted as new physical trials or independently randomized controls',
            rerunAuthorized:false,formalTrainingEligible:false};
    });
    const protocol={version:VERSION,seed:LIMITS.seed,selection:'all six P54I early-arm parents by geometry structure, not success/failure; fixed RL then LR static checks',
        scope:{layers:2,functionalEntitiesIncludingMK:23,maximumVisits:32},targetNewCandidates:12,targetPairs:6,
        newCandidateCount:result.entries.length,actualPairCount:result.pairs.length,historicalReferenceCount:12,
        objective:'study first-turn versus one-straight-before-turn tail after identical receiver prefix under frozen real physics',
        arms:{'first-turn':'RLS or LRS','straight-first':'SRL or SLR'},
        pairControls:['entire prefix and collider entities through receiver identical to parent',
            'same available inventory and actual used inventory including supports','same23 functional entities and total visits',
            'same initial state, descent, registered flight and receiver','same ordered turn word and exact MK endpoint',
            'identical raw136 globals and a genuine spatial hard pair'],
        referenceLimitations:'new variants replace two historical straight4.glb with two7.glb curves; only the two new arms are fully model-count matched to each other',
        role:'TRAIN-only diagnostic, all children inherit historical parent family and lineage; no independent validation',
        physics:parents[0].row.static.physics,runPlan:{physicalTrialsAuthorizedNow:0,trainingRuns:0,testLabelReads:0,old96Authorized:false,
            nextGate:'geometry QA then a separately frozen bounded real-Rapier plan for exactly actual accepted new IDs, without historical reruns'},
        futureComparisons:{retainAllFailures:true,noOutcomeBasedReplacement:true,captureAndQualifiedReceiverExitSeparately:true,
            fullPhysicalWorldFromInitialStatePerCandidate:true,savedPrefixTrajectorySplicingForbidden:true,
            successfulTimePairsOnlyWhenBothCaptured:true,minimumObservedSuccessTimeGapSeconds:0.5,
            gateHeightToleranceUnchanged:0.16,gateHorizontalToleranceUnchanged:0.25,horizonSecondsUnchanged:120},formalTrainingEligible:false};
    const quality={version:VERSION,geometryCapacityComplete:result.geometryCapacityComplete,newCandidates:result.entries.length,pairs:result.pairs.length,
        deficits:result.deficits,historicalReferences:12,allNewLabelsNotRun:true,newPhysicalRuns:0,gnnInvocations:0,optimizerSteps:0,
        strictGlobalParityHardPairs:result.pairs.length,fixedPrefixThroughReceiver:true,pairMKPositionEqual:true,
        sourceComponentsAudited:106,blockedSourceComponents:exclude.blockedComponents.size,touchedCombinedComponents:touched.length,
        independentStatisticalTasksProven:false,heldoutAndQuarantineOverlap:false,geometryDoesNotProveCapture:true,
        readyForGeometryQA:result.geometryCapacityComplete,readyForPhysics:false,readyForTraining:false,testOpened:false,formalTrainingEligible:false};
    const files={'protocol.json':json(protocol),'generated-controls.json':json(result),'pair-controls.json':json(result.pairs),
        'graph-inputs.jsonl':result.entries.map(e=>json({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
        'historical-control-references.json':json(controlRefs),'component-audit.json':json({blockedSourceComponentIds:[...exclude.blockedComponents].sort(),
            touchedCombinedComponents:touched,newCandidateIds:[...ids].sort(),parentCandidateIds:parents.map(e=>e.row.candidateId),selectionUsesPhysicalLabels:false}),
        'runtime-inputs.json':readFileSync(resolve(root,SOURCE,'runtime-inputs.json'),'utf8'),
        'geometry-quality-report.json':json(quality),'protected-before.json':json(before)};
    const context={version:VERSION,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),
        sourceGeometryManifestSHA256:digest(readFileSync(resolve(root,SOURCE,'output-manifest.json'))),
        sourceDiagnosisQaManifestSHA256:digest(readFileSync(resolve(root,DIAGNOSIS_QA,'output-manifest.json'))),
        dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),physics:protocol.physics,
        newPhysicalRuns:0,testOpened:false,formalTrainingEligible:false},contextHash=digest(json(context)),
        output=resolve(root,'output/receiver-tail-controls/p54l-v1',contextHash.slice(0,16)),freeze=resolve(output,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString();
    files['context.json']=json(context);files['freeze-record.json']=json({contextHash,frozenAtUtc,beforeAnyNewPhysicalRun:true,physicalRunsAuthorized:0,formalTrainingEligible:false});
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(tailProtectedSnapshot())===stable(before),'protected-history-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...quality,staticPairAttempts:result.attempts,rejectedPairs:result.rejections.length};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
