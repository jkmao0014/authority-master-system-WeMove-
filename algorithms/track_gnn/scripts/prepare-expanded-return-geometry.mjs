import { readFileSync,mkdirSync,realpathSync } from 'node:fs';
import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { matchedGeometrySnapshot,loadGeometryPreflightInputs } from './prepare-matched-time-geometry.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,finite } from './lib/matched-time-data-protocol.mjs';
import { structuralHardPairs } from './lib/matched-time-geometry.mjs';
import { VERSION,LIMITS,generateExpandedReturns } from './lib/expanded-return-geometry.mjs';

export const P48_DIRECTORY='output/matched-time-geometry/p48-v1/c4751c3feec1d619';
export const P48_QA='output/matched-time-geometry-qa/p48-v1/2026-10-22T09-29-11-872Z';
export const expandedGeometrySnapshot=()=>({old:matchedGeometrySnapshot(),p48:treeHashes(resolve(root,P48_DIRECTORY)),qa:treeHashes(resolve(root,P48_QA))});
export function loadExpandedInputs(){
    for(const directory of[P48_DIRECTORY,P48_QA])for(const[f,h]of Object.entries(read(resolve(root,directory,'output-manifest.json')).files))
        if(digest(readFileSync(resolve(root,directory,f)))!==h)throw Error('P49-P48-prerequisite-hash');
    const qa=read(resolve(root,P48_QA,'verification-report.json'));
    if(!qa.allEngineeringChecksPassed||qa.totalTests!==873||qa.capacityGatePassed!==false||!qa.oldDataModelsLabelsSplitsP47AndNewGeometriesUnchanged)throw Error('P49-P48-prerequisite-QA');
    const inputs=loadGeometryPreflightInputs(),base=read(resolve(root,P48_DIRECTORY,'frozen-candidates.json')).entries;
    if(base.length!==164||base.some(e=>e.facts.runStatus!=='not-run'||e.row.reservedRole!=='unassigned-before-capacity-and-labels'))throw Error('P49-frozen-base-not-unlabelled');
    return{...inputs,base};
}
export function poolReports(entries){const pools=new Map();for(const e of entries){if(!pools.has(e.facts.poolId))pools.set(e.facts.poolId,[]);pools.get(e.facts.poolId).push(e);}
    return[...pools].map(([poolId,rows])=>({poolId,mechanism:rows[0].facts.mechanism,candidateIds:rows.map(e=>e.facts.candidateId),
        candidates:rows.length,structuralHardPairs:structuralHardPairs(rows),taskContextHash:rows[0].facts.taskContextHash,
        initialContextConsistent:new Set(rows.map(e=>e.facts.taskContextHash)).size===1,formalTrainingEligible:false}));}
export function prepareExpandedGeometry({verifyOnly=false,progress=()=>{},...extra}={}){
    if(typeof verifyOnly!=='boolean'||typeof progress!=='function'||Object.keys(extra).length)throw Error('P49-no-physics-training-protocol-or-initialization-overrides');
    const before=expandedGeometrySnapshot(),{args,history,base}=loadExpandedInputs(),g=generateExpandedReturns(args,history,base,{progress});
    const added=g.entries.slice(base.length),pools=poolReports(added),combined=poolReports(g.entries);
    if(combined.some(p=>p.candidates!==4||!p.initialContextConsistent||!p.structuralHardPairs.length))throw Error('P49-four-route-pool');
    if(new Set(g.entries.map(e=>e.facts.candidateId)).size!==g.entries.length||new Set(g.entries.map(e=>e.facts.layoutHash)).size!==g.entries.length)throw Error('P49-duplicate-candidate-or-layout');
    const quality={version:VERSION,candidateCount:added.length,poolCount:pools.length,inheritedCandidateCount:base.length,
        combinedCandidateCount:g.entries.length,combinedPoolCount:combined.length,pendingReleaseEvidence:g.unadmitted.length,
        unpooledLegalGeometries:g.unpooled.length,realGraphAttempts:g.realGraphAttempts,
        recipesSkippedAtWorkingPoolLimit:g.recipesSkippedAtWorkingPoolLimit,
        byNewMechanism:Object.fromEntries([...new Set(added.map(e=>e.facts.mechanism))].sort().map(m=>[m,added.filter(e=>e.facts.mechanism===m).length])),
        newFunctionalEntityRange:added.length?[Math.min(...added.map(e=>e.facts.functionalEntities)),Math.max(...added.map(e=>e.facts.functionalEntities))]:null,
        gates:{candidateAndLayoutIdsUnique:true,frozenRegisteredGeometryContracts:true,uniqueMK:true,physicalEntityInventoryOnce:true,
            samePhysicalHoleNotRepeated:true,exactContactsExplicitFlight:true,scopeAndSupportAndBounds:true,
            selectedReleaseClearance:true,pendingReleaseExcluded:true,fourRoutesPerPool:true,realSpatialHardPairs:true,
            historicalStructuralRootIdentityRetained:true,noPhysicalLabels:true,noModelInference:true,noNaNOrInfinity:true},
        newValidationTestCapacityPassed:g.capacity.capacityPassed,actualFinalDatasetCandidateCount:g.capacity.selectedCandidateIds.length,
        actualCandidateRoleAssignments:Object.keys(g.capacity.candidateAssignments).length,
        allWorkingCandidatesNotRun:true,physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,
        readyForRapierSmoke:false,readyForTraining:false,formalTrainingEligible:false,
        limitation:'bounded upper walks through registered channels, not an exhaustive proof for every two-layer layout; engineering pass is not capacity pass'};
    const addedOutput={version:VERSION,addedEntries:added,unpooledEntries:g.unpooled},pending=g.unadmitted;
    const generation={version:VERSION,limits:LIMITS,enumeration:g.enumeration,realGraphAttempts:g.realGraphAttempts,
        recipesSkippedAtWorkingPoolLimit:g.recipesSkippedAtWorkingPoolLimit,poolAttempts:g.poolAttempts,
        rejectedCounts:g.rejected.reduce((o,x)=>(o[x.reason]=(o[x.reason]??0)+1,o),{}),
        sourceOfInheritedCandidates:P48_DIRECTORY,sourceOfInheritedLabels:'none',
        physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
    const sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url));
    const context={version:VERSION,limits:LIMITS,sourceHashes,
        parentGeometryDirectory:P48_DIRECTORY,parentManifestSHA256:digest(readFileSync(resolve(root,P48_DIRECTORY,'output-manifest.json'))),
        parentQaManifestSHA256:digest(readFileSync(resolve(root,P48_QA,'output-manifest.json'))),
        evidenceContextHash:args.evidence.evidenceContextHash,basinSHA256:digest(json(args.basinEvidence)),
        graphCodecSHA256:digest(readFileSync(resolve(root,'ml/unified_physical_graph.py'))),
        vocabularySHA256:digest(readFileSync(resolve(root,'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4/vocabulary.json'))),
        generationSHA256:digest(json({addedOutput,pending,generation,capacity:g.capacity})),protectedSnapshotSHA256:digest(json(before)),
        physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/expanded-return-geometry/p49-v1',contextHash.slice(0,16));
    const files={'context.json':json(context),'new-candidates.json':json(addedOutput),'generation-report.json':json(generation),
        'pending-evidence.jsonl':pending.map(json).join(''),'rejections.jsonl':g.rejected.map(json).join(''),
        'graph-preparation.jsonl':added.map(e=>json({...e.row,expectedGlobalRaw:e.globalRaw,spatialWalkFingerprint:e.spatialWalkFingerprint})).join(''),
        'candidate-facts.jsonl':g.entries.map(e=>json(e.facts)).join(''),'pool-report.json':json(pools),'combined-pool-report.json':json(combined),
        'expanded-set-index.json':json(g.entries.map(e=>({candidateId:e.facts.candidateId,layoutHash:e.facts.layoutHash,
            poolId:e.facts.poolId,source:e.candidate.version===VERSION?'new-candidates.json':P48_DIRECTORY+'/frozen-candidates.json'}))),
        'capacity-report.json':json(g.capacity),'geometry-quality-report.json':json(quality),
        'dataset-reservation.json':json({version:VERSION,capacityPassed:g.capacity.capacityPassed,
            assignments:g.capacity.candidateAssignments,selectedCandidateIds:g.capacity.selectedCandidateIds,
            state:g.capacity.capacityPassed?'prelabel-metadata-reserved-physics-still-not-authorized':'blocked-no-roles-created',
            oldRolesChanged:false,physicalRunsAuthorized:0,formalTrainingEligible:false}),
        'protected-before.json':json(before)};
    finite(quality);if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    if(stable(expandedGeometrySnapshot())!==stable(before)||stable(sourceTreeHashes(fileURLToPath(import.meta.url)))!==stable(sourceHashes))throw Error('P49-protected-data-or-code-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...quality,components:g.capacity.components.length,
        capacityByMechanism:g.capacity.byMechanism,capacityDeficits:g.capacity.deficits.length,
        protectedHistoryP47P48AndModelsUnchanged:true,webChanged:false,gitCommitted:false};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);if(a.length!==1||!['--prepare-only','--verify-only'].includes(a[0]))throw Error('P49-usage: --prepare-only | --verify-only');
    console.log(JSON.stringify(prepareExpandedGeometry({verifyOnly:a[0]==='--verify-only',progress:p=>process.stderr.write(json(p))}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
