import { readFileSync,mkdirSync,existsSync,realpathSync } from 'node:fs';import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadLongInputs } from './prepare-long-matched-geometry.mjs';
import { protectedSnapshot as priorSnapshot } from './analyze-horizon120-prefix-reachability.mjs';
import { pin } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,componentsFor,factAliases } from './lib/extended-scope-data-protocol.mjs';
import { loadGlbCollisionMesh } from './lib/glb-collision-mesh.mjs';
import { DIAGNOSTIC_PHYSICS } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { VERSION,STOCK,LIMITS,need,generateControlledPairs } from './lib/descent-controlled-geometry.mjs';
export const PRIOR='output/horizon120-prefix-diagnosis/p54h-v1/0e0c41e94028386b';
export const PRIOR_QA='output/horizon120-prefix-diagnosis-qa/p54h-v1/2026-10-23T05-28-56-731Z';
export const COVERAGE='output/horizon120-coverage-source/p54f-v1/ac5784f6292890ac';
export const controlledSnapshot=()=>({old:priorSnapshot(),prior:treeHashes(resolve(root,PRIOR)),priorQa:treeHashes(resolve(root,PRIOR_QA))});
export function exclusions(){
    pin(COVERAGE);
    const rows=readFileSync(resolve(root,COVERAGE,'static-index.jsonl'),'utf8').trim().split('\n').map(JSON.parse),
        capacity=read(resolve(root,COVERAGE,'component-capacity.json')),proposal=read(resolve(root,COVERAGE,'supplement-proposal.json')),
        blockedComponents=new Set(rows.filter(r=>!['unused-unexposed-component','same-train-component-reserve'].includes(r.reserveClass)).map(r=>r.componentId));
    for(const r of proposal.proposedRows)if(r.proposedRole==='proposed-independent-validation')blockedComponents.add(r.componentId);
    const blockedAliases=new Set(capacity.components.filter(c=>blockedComponents.has(c.componentId)).flatMap(c=>c.aliases)),
        oldLayouts=new Set(rows.map(r=>r.facts.layoutHash));
    need(rows.length===1653&&capacity.components.length===106,'full-static-closure');
    return{blockedAliases,oldLayouts,rows,capacity,blockedComponents};
}
export function prepare({verifyOnly=false,log=()=>{}}={}){
    pin(PRIOR);pin(PRIOR_QA);const prior=read(resolve(root,PRIOR_QA,'verification-report.json'));
    need(prior.allEngineeringChecksPassed&&prior.freshTests===52&&prior.testOpened===false,'prior-qa');
    for(const[f,h]of Object.entries(prior.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'prior-source-drift');
    const before=controlledSnapshot(),inputs=loadLongInputs(),exclude=exclusions();
    for(const alias of inputs.history.aliases)if(alias.startsWith('layout:'))exclude.oldLayouts.add(alias.slice(7));
    const result=generateControlledPairs(inputs.args,{...exclude,log}),
        closure=componentsFor([...exclude.rows.map(r=>r.facts),...result.entries.map(e=>e.facts)]),selected=new Set(result.entries.map(e=>e.row.candidateId)),
        touched=closure.filter(c=>c.candidateIds.some(id=>selected.has(id)));
    need(touched.every(c=>!c.aliases.some(a=>exclude.blockedAliases.has(a))),'transitive-holdout-overlap');
    const models=[...new Set(result.entries.flatMap(e=>e.candidate.graph.entities.map(e=>e.modelName)))].sort(),
        oldMeshes=read(resolve(root,'output/horizon120-supplement-geometry/p54g-v1/81b0da5adc56c041/runtime-inputs.json')).assetMeshes,
        assetMeshes=Object.fromEntries(models.map(m=>{const mesh=loadGlbCollisionMesh(resolve(root,'assets/models/edited',m));
            need(mesh.sha256===oldMeshes[m]?.sha256&&mesh.triangleCount===oldMeshes[m]?.triangles,'unchanged-GLB-mesh');
            return[m,{sha256:mesh.sha256,triangles:mesh.triangleCount}];}));
    const protocol={version:VERSION,rootSeed:LIMITS.seed,scope:{layers:2,functionalEntitiesIncludingMK:[6,24],maximumVisits:32},
        commonAvailableStock:STOCK,roles:'all-train-only-diagnostic-not-admitted-training',
        target:{candidates:12,pairs:6,mechanisms:{'registered-drop-to-ground-receiver':3,'reuse-before-lower-ground-receiver':3}},
        controls:['same available inventory and per-model used functional inventory','same functional entity and ordered visit counts',
            'same initial position, start channel, physics, mechanism, task and ordered turn word','planned first descent index17 vs19'],
        residuals:'support counts differ; loop spatial turn spacing and MK position can differ; not a strict single-variable causal study or existing global-parity hard pair',
        selection:'deterministic geometry-only first eligible paired recipes, no GNN or physics outcomes',
        sourceAllocation:'old training components or unexposed components only; old/new validation, old test and quarantine components excluded via complete alias closure',
        runPlan:{physicalTrialsAuthorizedNow:0,trainingRuns:0,testLabelOpenings:0,remaining96Authorized:false,
            nextGate:'independent geometry QA, then separately freeze a maximum12 TRAIN-only real-Rapier execution plan'},
        futurePhysicalPolicy:{oneTrialPerFrozenCandidate:true,physicsOverridesAllowed:false,
            stopOnExecutionErrorOrUnresolvedClaim:true,keepAllFailures:true,noOutcomeBasedReselection:true,
            compareCaptureWithinEachFixedPair:true,successfulTimeComparisonOnlyIfBothCaptured:true,
            successTimeGapForUsefulRankingPairSeconds:0.5,noValidationOrPerformanceClaim:true},
        newIndependentValidationBuilt:false,formalTrainingEligible:false};
    const quality={version:VERSION,geometryCapacityComplete:result.geometryCapacityComplete,candidates:result.entries.length,pairs:result.pairs.length,
        byMechanism:Object.fromEntries(Object.keys(protocol.target.mechanisms).map(m=>[m,result.pairs.filter(p=>p.mechanism===m).length])),
        functionalEntities:[...new Set(result.entries.map(e=>e.facts.functionalEntities))],orderedVisits:[...new Set(result.entries.map(e=>e.facts.orderedVisits))],
        allPairsSameAvailableAndUsedFunctionalStock:true,allPairsSameInitialPhysicsAndTurnWord:true,
        completeSourceComponentsAudited:106,blockedSourceComponents:exclude.blockedComponents.size,
        touchedCombinedComponents:touched.length,independentStatisticalTasksProven:false,heldoutAndQuarantineOverlap:false,
        sourceUsesStaticMetadataOnly:true,physicalResults:0,notRun:result.entries.length,
        labelsAllNullAndMasked:true,old108AndRemaining96Unchanged:true,readyForGeometryQA:result.geometryCapacityComplete,
        readyForPhysics:false,readyForTraining:false,testOpened:false,formalTrainingEligible:false};
    const files={'protocol.json':json(protocol),'generated-pairs.json':json(result),'pair-controls.json':json(result.pairs),
        'graph-inputs.jsonl':result.entries.map(e=>json({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
        'component-audit.json':json({blockedSourceComponentIds:[...exclude.blockedComponents].sort(),
            newCandidateIds:[...selected].sort(),touchedCombinedComponents:touched,excludedAliasSHA256:digest(json([...exclude.blockedAliases].sort())),
            oldStaticIndexSHA256:digest(readFileSync(resolve(root,COVERAGE,'static-index.jsonl'))),outcomeFieldsUsed:false}),
        'geometry-quality-report.json':json(quality),'protected-before.json':json(before),
        'runtime-inputs.json':json({basinEvidence:inputs.args.basinEvidence,geometryEvidenceContextHash:inputs.args.evidence.evidenceContextHash,assetMeshes})};
    const context={version:VERSION,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),
        priorQaSHA256:digest(readFileSync(resolve(root,PRIOR_QA,'output-manifest.json'))),
        dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),physics:DIAGNOSTIC_PHYSICS,physicalTrialsAuthorized:0,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/descent-controlled-geometry/p54i-v1',contextHash.slice(0,16)),
        freeze=resolve(output,'freeze-record.json'),frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString();
    files['context.json']=json(context);files['freeze-record.json']=json({contextHash,frozenAtUtc,beforeAnyPhysicalRun:true,physicalRunsAuthorized:0,formalTrainingEligible:false});
    if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(controlledSnapshot())===stable(before),'protected-history-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...quality,graphPairAttempts:result.attempts,rejectedPairs:result.rejections.length};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
