import { readFileSync,existsSync,mkdirSync,realpathSync } from 'node:fs';
import { resolve,relative,dirname } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadLongInputs } from './prepare-long-matched-geometry.mjs';
import { coverageSnapshot,P52 } from './prepare-horizon120-coverage.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { loadGlbCollisionMesh } from './lib/glb-collision-mesh.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,finite } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,rebuildEntry,auditMatchedGroups,need } from './lib/horizon120-supplement-geometry.mjs';
import { DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const SOURCE='output/horizon120-coverage-source/p54f-v1/ac5784f6292890ac';
export const AUDIT='output/horizon120-coverage-audit/p54f-v1/421e9eed09c83e4b';
export const QA='output/horizon120-coverage-qa/p54f-v1/2026-10-23T04-36-31-161Z';
export const supplementSnapshot=()=>({old:coverageSnapshot(),source:treeHashes(resolve(root,SOURCE)),audit:treeHashes(resolve(root,AUDIT)),qa:treeHashes(resolve(root,QA))});
export function pin(directory,name='output-manifest.json'){
    const d=resolve(root,directory),m=read(resolve(d,name));
    for(const[f,h]of Object.entries(m.files)){const p=resolve(d,f);need(p.startsWith(d+'/')||p.startsWith(d+'\\'),'manifest-scope');need(digest(readFileSync(p))===h,'manifest:'+f);}
    return m;
}

export function prepareSupplement({verifyOnly=false,log=()=>{}}={}){
    const before=supplementSnapshot();pin(SOURCE);pin(AUDIT);pin(QA);pin(P52);
    const qa=read(resolve(root,QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===2010&&qa.readyForVersionedRebuildReview&&qa.newPhysicalLabels===0&&qa.testOpened===false,'P54F-prerequisite');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'P54F-source-changed');
    const proposal=read(resolve(root,SOURCE,'supplement-proposal.json')),index=readFileSync(resolve(root,SOURCE,'static-index.jsonl'),'utf8').trim().split('\n').map(JSON.parse),
        ids=new Set(proposal.proposedRows.map(r=>r.candidateId)),byId=new Map(index.map(r=>[r.candidateId,r]));
    need(proposal.capacityComplete&&ids.size===108&&proposal.smokeRows.length===12&&proposal.proposedRows.every(r=>r.runStatus==='not-run'&&!r.labelMask&&!r.executionAuthorized),'fixed-proposal');
    const original=read(resolve(root,P52,'generated-geometries.json')),selected=[...original.entries,...original.unpooledEntries].filter(e=>ids.has(e.candidate.candidateId)),
        candidates=new Map(selected.map(e=>[e.candidate.candidateId,e])),{args}=loadLongInputs(),entries=[];
    need(candidates.size===108,'missing-fixed-source');
    for(const row of proposal.proposedRows){entries.push(rebuildEntry(candidates.get(row.candidateId),row,byId.get(row.candidateId),args));
        if(entries.length%12===0)log('真实GLB/端口重建 '+entries.length+'/108');}
    const groups=auditMatchedGroups(entries,proposal),models=[...new Set(entries.flatMap(e=>e.candidate.graph.entities.map(x=>x.modelName)))].sort(),
        meshes=Object.fromEntries(models.map(model=>{const m=loadGlbCollisionMesh(resolve(root,'assets/models/edited',model));return[model,{sha256:m.sha256,triangles:m.triangleCount}];})),
        runtimeInputs={basinEvidence:args.basinEvidence,geometryEvidenceContextHash:args.evidence.evidenceContextHash,assetMeshes:meshes},
        bindings=entries.map(e=>({candidateId:e.row.candidateId,taskId:e.row.taskId,reservedRole:e.row.reservedRole,componentId:e.componentId,
            poolId:e.row.poolId,mechanism:e.row.mechanism,candidateArtifactSHA256:digest(json(e.candidate)),
            source60StaticSHA256:e.source60StaticSHA256,graphInputSHA256:digest(json(e.row)),contractSHA256:e.contractSHA256,
            initialPosition:e.row.static.initialPosition,functionalEntities:e.facts.functionalEntities,orderedVisits:e.facts.orderedVisits,
            geometryVerified:true,physicalVerified:false,runStatus:'not-run',labelMask:false,formalTrainingEligible:false})),
        smoke=proposal.smokeRows.map((r,i)=>({...bindings.find(b=>b.candidateId===r.candidateId),runIndex:i}));
    need(smoke.length===12&&smoke.every(r=>r.reservedRole==='train-new')&&new Set(smoke.map(r=>r.candidateId)).size===12,'train-only-smoke');
    const protocol={version:VERSION,candidates:108,roles:{'train-new':72,'validation-new':36},oldValidationIsHistoricalOnly:true,
        prelabelOnly:true,candidateGeneration:0,physicalRunsAuthorizedNow:0,trainingRunsAuthorized:0,
        futureTrainOnlySmokeIds:smoke.map(r=>r.candidateId),futureSmokeMaximum:12,futureRemainingNotAuthorized:96,
        physics:DIAGNOSTIC_PHYSICS,observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        oldCandidatesLabelsModelsAndSplitsPreserved:true,newIndependentValidationComponents:9,formalTrainingEligible:false};
    const quality={version:VERSION,geometryVerified:108,roles:{'train-new':72,'validation-new':36},matchedGroups:27,
        all120sGlobalParity:true,geometryRequiresRegisteredFlightEvidence:true,staticGeometryDoesNotProveCapture:true,
        uniqueCandidateIds:108,newCandidateGeneration:0,allLabelsNotRunAndMasked:true,noGeometryOrInitializationChanged:true,
        noFamilyOrComponentLeakage:true,realMeshes:meshes,releasesVerified:108,newPhysicalResults:0,newModelsTrained:0,
        readyForTrainOnlySmokeExecutionPlan:true,bulkPhysicsAuthorized:false,formalTrainingEligible:false};
    const contents={'protocol.json':json(protocol),'rebuilt-entries.json':json(entries),'candidate-bindings.json':json(bindings),
        'graph-inputs.jsonl':entries.map(e=>json({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
        'matched-group-audit.json':json(groups),'smoke-selection.json':json(smoke),'runtime-inputs.json':json(runtimeInputs),
        'geometry-quality-report.json':json(quality),'protected-before.json':json(before)};
    const context={version:VERSION,sourceProposalManifestSHA256:digest(readFileSync(resolve(root,SOURCE,'output-manifest.json'))),
        prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,QA,'output-manifest.json'))),
        sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),dataHashes:Object.fromEntries(Object.entries(contents).map(([f,c])=>[f,digest(c)])),
        physics:DIAGNOSTIC_PHYSICS,oldDataSHA256:digest(json(before)),newPhysicalResults:0,testOpened:false,formalTrainingEligible:false};
    finite(context);const contextHash=digest(json(context)),output=resolve(root,'output/horizon120-supplement-geometry/p54g-v1',contextHash.slice(0,16)),
        freeze=resolve(output,'freeze-record.json'),frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString();
    const files={...contents,'context.json':json(context),'freeze-record.json':json({contextHash,frozenAtUtc,beforeAnyPhysicalRun:true,physicalRunsAuthorized:0,formalTrainingEligible:false})};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(supplementSnapshot())===stable(before),'protected-artifacts-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...quality};
}

export function loadSupplement(directory){
    const output=realpathSync(resolve(root,directory));need(dirname(output)===realpathSync(resolve(root,'output/horizon120-supplement-geometry/p54g-v1')),'geometry-directory-scope');
    const manifest=pin(output),context=read(resolve(output,'context.json'));need(manifest.contextHash===digest(json(context))&&output.endsWith(manifest.contextHash.slice(0,16)),'geometry-context');
    for(const[f,h]of Object.entries(context.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'geometry-source');
    need(stable(context.physics)===stable(DIAGNOSTIC_PHYSICS),'frozen-physics');
    const entries=read(resolve(output,'rebuilt-entries.json')),smoke=read(resolve(output,'smoke-selection.json')),runtimeInputs=read(resolve(output,'runtime-inputs.json'));
    need(entries.length===108&&smoke.length===12&&smoke.every(r=>r.reservedRole==='train-new'),'frozen108-and12');
    for(const[model,evidence]of Object.entries(runtimeInputs.assetMeshes))need(digest(readFileSync(resolve(root,'assets/models/edited',model)))===evidence.sha256,'asset-changed');
    return{output,context,contextHash:manifest.contextHash,entries,smoke,runtimeInputs};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(prepareSupplement({verifyOnly:a[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));
}catch(error){console.error(error.stack);process.exitCode=1;}}
