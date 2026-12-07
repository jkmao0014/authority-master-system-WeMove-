import { readFileSync,mkdirSync,realpathSync } from 'node:fs';
import { resolve,relative,dirname,basename } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { runtimeSnapshot,loadRuntimeInputs,P50_DIRECTORY } from './prepare-extended-scope-runtime.mjs';
import { staticExposure } from './prepare-extended-scope-data-protocol.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,finite } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,generateLongMatchedGeometry } from './lib/long-matched-geometry.mjs';

export const P51_DIRECTORY='output/extended-scope-runtime/p51-v1/497cdf91bc5e4f9c';
export const P51_QA='output/extended-scope-runtime-qa/p51-v1/2026-10-22T12-57-42-684Z';
export const longGeometrySnapshot=()=>({old:runtimeSnapshot(),p51:treeHashes(resolve(root,P51_DIRECTORY)),qa:treeHashes(resolve(root,P51_QA))});
function pinned(directory){
    const base=resolve(root,directory),manifest=read(resolve(base,'output-manifest.json'));
    for(const[f,h]of Object.entries(manifest.files))if(dirname(resolve(base,f))!==base||digest(readFileSync(resolve(base,f)))!==h)throw Error('P52-prerequisite-file:'+f);
    if(manifest.contextHash&&(digest(readFileSync(resolve(base,'context.json')))!==manifest.contextHash||basename(base)!==manifest.contextHash.slice(0,16)))throw Error('P52-prerequisite-context');
    return manifest;
}
export function loadLongInputs(){
    pinned(P51_DIRECTORY);pinned(P51_QA);
    const context=read(resolve(root,P51_DIRECTORY,'context.json')),qa=read(resolve(root,P51_QA,'verification-report.json'));
    for(const[f,h]of Object.entries(context.sourceHashes))if(digest(readFileSync(resolve(root,f)))!==h)throw Error('P52-P51-source-drift:'+f);
    if(!qa.allEngineeringChecksPassed||qa.totalChecks!==1006||!qa.oldDataModelsLabelsSplitsP47ThroughP50AndNewRuntimeUnchanged)throw Error('P52-P51-QA-prerequisite');
    const inputs=loadRuntimeInputs(),history=read(resolve(root,P50_DIRECTORY,'historical-static-exclusion-index.json')),
        fixtures=read(resolve(root,P51_DIRECTORY,'acceptance-fixtures.json')),negative=read(resolve(root,P51_DIRECTORY,'negative-controls.json')).candidate;
    const added=[...fixtures.map(e=>({candidate:e.candidate,admission:'acceptance-only-not-training'})),
        {candidate:negative,admission:'rejected25-entity-negative-control-not-training'}].map(({candidate,admission})=>({...staticExposure(candidate),source:'P51-runtime-fixture',admission}));
    const records=[...history.records,...added],exclusion={...history,version:VERSION,records,totalStaticRecordsIndexed:records.length,
        aliases:[...new Set([...history.aliases,...added.flatMap(e=>e.aliases)])].sort(),
        canonicalLayoutSignatures:[...new Set(records.map(e=>e.canonicalLayoutSignature))].sort(),
        P51FixturesIncluded:10,physicalOutcomeFieldsUsed:false,oldTestLabelsUsed:false};
    if(records.length!==501)throw Error('P52-static-exclusion-count');
    return{...inputs,history:exclusion};
}
export function prepareLongGeometry({verifyOnly=false,...extra}={}){
    if(typeof verifyOnly!=='boolean'||Object.keys(extra).length)throw Error('P52-no-physics-training-or-scope-overrides');
    const before=longGeometrySnapshot(),inputs=loadLongInputs(),sources=sourceTreeHashes(fileURLToPath(import.meta.url)),
        result=generateLongMatchedGeometry(inputs.args,inputs.history,{progress:v=>process.stderr.write(JSON.stringify(v)+'\n')}),
        all=[...result.entries,...result.unpooledEntries],capacity=result.capacity;
    finite(result);
    const report={version:VERSION,approvedScope:{functionalEntitiesIncludingMK:[6,24],placementLayers:2,maximumVisits:32},
        actualGeometryCandidates:all.length,fourRoutePoolCandidates:result.entries.length,fourRoutePools:result.entries.length/4,
        unpooledValidGeometries:result.unpooledEntries.length,graphAttempts:result.graphAttempts,
        candidateCountsByMechanism:Object.fromEntries([...new Set(all.map(e=>e.facts.mechanism))].map(m=>[m,all.filter(e=>e.facts.mechanism===m).length])),
        functionalEntityRange:[Math.min(...all.map(e=>e.facts.functionalEntities)),Math.max(...all.map(e=>e.facts.functionalEntities))],
        visitRange:[Math.min(...all.map(e=>e.facts.orderedVisits)),Math.max(...all.map(e=>e.facts.orderedVisits))],
        allNotRun:true,validPhysicalLabels:0,capacityPassed:capacity.capacityPassed,capacityDeficits:capacity.deficits,
        assignedCandidates:capacity.selectedCandidateIds.length,actualRoleCounts:Object.fromEntries(['train-new','validation-new','test-sealed-new'].map(r=>[r,Object.values(capacity.candidateAssignments).filter(x=>x===r).length])),
        historicalStaticRecordsIndexed:inputs.history.totalStaticRecordsIndexed,
        fullGeneratedGeometryClosureUsedForComponents:true,geometryCertificatesDoNotProveDynamicTransfer:true,
        graphTensorParity:'pending-independent-Python-QA',physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,
        readyForPhysics:false,readyForTraining:false,formalTrainingEligible:false};
    const codeHashes={...sources,'ml/extended_scope_graph.py':digest(readFileSync(resolve(root,'ml/extended_scope_graph.py'))),
        'ml/unified_physical_graph.py':digest(readFileSync(resolve(root,'ml/unified_physical_graph.py')))};
    const context={version:VERSION,sourceHashes:codeHashes,P51ManifestSHA256:digest(readFileSync(resolve(root,P51_DIRECTORY,'output-manifest.json'))),
        P51QaManifestSHA256:digest(readFileSync(resolve(root,P51_QA,'output-manifest.json'))),
        vocabularySHA256:digest(readFileSync(resolve(root,'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4/vocabulary.json'))),
        exclusionIndexSHA256:digest(json(inputs.history)),generatedGeometrySHA256:digest(json(result)),protectedSnapshotSHA256:digest(json(before)),
        physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/long-matched-geometry/p52-v1',contextHash.slice(0,16)),
        files={'context.json':json(context),'generated-geometries.json':json(result),'geometry-quality-report.json':json(report),
            'historical-static-exclusion-index.json':json(inputs.history),
            'graph-inputs.jsonl':all.map(e=>json({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
            'capacity-reservation.json':json(capacity),'protected-before.json':json(before)};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    if(stable(longGeometrySnapshot())!==stable(before)||stable(sourceTreeHashes(fileURLToPath(import.meta.url)))!==stable(sources))throw Error('P52-protected-data-or-code-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...report};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);if(a.length!==1||!['--prepare-only','--verify-only'].includes(a[0]))throw Error('P52-usage: --prepare-only | --verify-only');
    console.log(JSON.stringify(prepareLongGeometry({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
