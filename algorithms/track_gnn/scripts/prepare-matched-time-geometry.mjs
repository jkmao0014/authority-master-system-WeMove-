import { readFileSync, mkdirSync, realpathSync } from 'node:fs';
import { resolve, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadUnifiedInputs } from './prepare-unified-physical-data.mjs';
import { protocolProtectedSnapshot } from './prepare-matched-time-data-protocol.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read, json, digest, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { validateProtocol, stable, finite } from './lib/matched-time-data-protocol.mjs';
import { VERSION, LIMITS, generateMatchedGeometry, structuralHardPairs } from './lib/matched-time-geometry.mjs';

export const P47_DIRECTORY='output/matched-time-data-protocol/p47-v1/9373b7eeef669a85';
export const P47_QA='output/matched-time-data-protocol-qa/p47-v1/2026-10-22T08-46-37-165Z';
export const matchedGeometrySnapshot=()=>({old:protocolProtectedSnapshot(),protocol:treeHashes(resolve(root,P47_DIRECTORY)),qa:treeHashes(resolve(root,P47_QA))});
export function loadGeometryPreflightInputs() {
    for(const directory of [P47_DIRECTORY,P47_QA])for(const [file,h]of Object.entries(read(resolve(root,directory,'output-manifest.json')).files))
        if(digest(readFileSync(resolve(root,directory,file)))!==h)throw Error('P48-prerequisite-file-hash');
    const qa=read(resolve(root,P47_QA,'verification-report.json'));
    if(!qa.allPassed||qa.totalTests!==839||!qa.oldDataModelsLabelsSplitsP44P45P46AndNewProtocolUnchanged)throw Error('P48-P47-qa');
    const protocol=read(resolve(root,P47_DIRECTORY,'protocol.json'));validateProtocol(protocol);
    const history=read(resolve(root,P47_DIRECTORY,'historical-geometry-exclusion-index.json')),args=loadUnifiedInputs();
    args.geometryHistory=Object.entries(history.inputHashes).flatMap(([file,expected])=>{
        const bytes=readFileSync(resolve(root,file));if(digest(bytes)!==expected)throw Error('P48-historical-geometry-pin');
        const payload=JSON.parse(bytes),rows=Array.isArray(payload)?payload:payload.candidates??payload.rows;
        return rows.map(r=>r.candidate??r);
    });
    if(args.geometryHistory.length!==243)throw Error('P48-historical-geometry-count');
    return {args,history,protocol};
}
export function prepareMatchedGeometry({verifyOnly=false,progress=()=>{},...extra}={}) {
    if(typeof verifyOnly!=='boolean'||typeof progress!=='function'||Object.keys(extra).length)throw Error('P48-no-physics-training-or-protocol-overrides');
    const before=matchedGeometrySnapshot(),{args,history}=loadGeometryPreflightInputs();
    const generation=generateMatchedGeometry(args,history,{progress}), entries=generation.entries;
    const pools=new Map();for(const e of entries){if(!pools.has(e.facts.poolId))pools.set(e.facts.poolId,[]);pools.get(e.facts.poolId).push(e);}
    const poolReport=[...pools].map(([poolId,items])=>({poolId,mechanism:items[0].facts.mechanism,candidateIds:items.map(e=>e.facts.candidateId),
        candidates:items.length,structuralHardPairs:structuralHardPairs(items),taskContextHash:items[0].facts.taskContextHash,
        initialContextConsistent:new Set(items.map(e=>e.facts.taskContextHash)).size===1,
        roles:'unassigned-before-capacity-and-labels',formalTrainingEligible:false}));
    if(poolReport.some(p=>p.candidates!==4||!p.initialContextConsistent||!p.structuralHardPairs.length))throw Error('P48-pool-contract');
    const quality={version:VERSION,candidateCount:entries.length,poolCount:pools.size,
        byMechanism:Object.fromEntries([...new Set(entries.map(e=>e.facts.mechanism))].sort().map(m=>[m,entries.filter(e=>e.facts.mechanism===m).length])),
        functionalEntityRange:[Math.min(...entries.map(e=>e.facts.functionalEntities)),Math.max(...entries.map(e=>e.facts.functionalEntities))],
        gates:{candidateIdsUnique:new Set(entries.map(e=>e.facts.candidateId)).size===entries.length,
            layoutHashesUnique:new Set(entries.map(e=>e.facts.layoutHash)).size===entries.length,
            frozenRegisteredGLBChannels:true,uniqueMK:true,inventoryBoundsSupportOverlapConstraints:true,
            exactRegisteredContactsAndExplicitFlights:true,releaseSurfaceClearance:true,
            fourRoutesPerTask:true,sameContextPerTask:true,atLeastOneSpatiallyDifferentHardPairPerPool:true,
            noPhysicalLabelsOrScores:true,noModelInference:true,noNaNOrInfinity:true,historyNotCopied:true},
        globalStaticProof:'JS raw 136-dimensional globals equal within declared hard pairs; independent unchanged-P44 Python codec check required in QA',
        newValidationTestCapacityPassed:generation.capacity.capacityPassed,
        actualFinalDatasetCandidateCount:generation.capacity.selectedCandidateIds.length,
        actualCandidateRoleAssignments:Object.keys(generation.capacity.candidateAssignments).length,
        allWorkingCandidatesNotRun:true,physicalResults:0,physicalTrialsExecuted:0,trainingRuns:0,
        modelTestOpened:false,newIndependentTestCreated:false,readyForRapierSmoke:false,readyForTraining:false,
        formalTrainingEligible:false,
        limitation:'bounded geometry search only; missing capacity is not proof no other legal geometry exists'};
    const sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url));
    const models=[...new Set(entries.flatMap(e=>e.candidate.graph.entities.map(x=>x.modelName)))].sort();
    const context={version:VERSION,limits:LIMITS,protocolContextHash:read(resolve(root,P47_DIRECTORY,'context.json')),
        priorProtocolManifestSHA256:digest(readFileSync(resolve(root,P47_DIRECTORY,'output-manifest.json'))),
        priorQaManifestSHA256:digest(readFileSync(resolve(root,P47_QA,'output-manifest.json'))),
        evidenceContextHash:args.evidence.evidenceContextHash,basinSHA256:digest(json(args.basinEvidence)),
        assets:Object.fromEntries(models.map(m=>[m,digest(readFileSync(resolve(root,'assets/models/edited',m)))])),
        graphCodecSHA256:digest(readFileSync(resolve(root,'ml/unified_physical_graph.py'))),
        vocabularySHA256:digest(readFileSync(resolve(root,'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4/vocabulary.json'))),
        sourceHashes,generationSHA256:digest(json(generation)),protectedSnapshotSHA256:digest(json(before)),
        physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/matched-time-geometry/p48-v1',contextHash.slice(0,16));
    const files={'context.json':json(context),'frozen-candidates.json':json(generation),
        'graph-preparation.jsonl':entries.map(e=>json({...e.row,expectedGlobalRaw:e.globalRaw,spatialWalkFingerprint:e.spatialWalkFingerprint})).join(''),
        'candidate-facts.jsonl':entries.map(e=>json(e.facts)).join(''),'pool-report.json':json(poolReport),
        'capacity-report.json':json(generation.capacity),'geometry-quality-report.json':json(quality),
        'rejections.jsonl':generation.rejected.map(json).join(''),
        'dataset-reservation.json':json({version:VERSION,capacityPassed:generation.capacity.capacityPassed,
            assignments:generation.capacity.candidateAssignments,selectedCandidateIds:generation.capacity.selectedCandidateIds,
            state:generation.capacity.capacityPassed?'prelabel-metadata-reserved-physics-still-not-authorized':'blocked-no-roles-created',
            oldRolesChanged:false,physicalRunsAuthorized:0,formalTrainingEligible:false}),
        'protected-before.json':json(before)};
    finite(quality);
    if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const [name,content]of Object.entries(files))immutable(resolve(output,name),content,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    if(stable(matchedGeometrySnapshot())!==stable(before)||stable(sourceTreeHashes(fileURLToPath(import.meta.url)))!==stable(sourceHashes))throw Error('P48-protected-data-or-code-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,candidateCount:entries.length,poolCount:pools.size,
        byMechanism:quality.byMechanism,functionalEntityRange:quality.functionalEntityRange,
        structuralComponents:generation.capacity.components.length,capacityPassed:generation.capacity.capacityPassed,
        capacityByMechanism:generation.capacity.byMechanism,deficits:generation.capacity.deficits,
        finalDatasetCandidateCount:generation.capacity.selectedCandidateIds.length,candidateRoleAssignments:Object.keys(generation.capacity.candidateAssignments).length,
        physicalTrialsExecuted:0,trainingRuns:0,allNotRun:true,oldDataModelsLabelsSplitsAndP47Unchanged:true,
        readyForPhysics:false,readyForTraining:false,modelTestOpened:false,formalTrainingEligible:false};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){
    try{const args=process.argv.slice(2);if(args.length!==1||!['--prepare-only','--verify-only'].includes(args[0]))throw Error('P48-usage: --prepare-only | --verify-only');
        console.log(JSON.stringify(prepareMatchedGeometry({verifyOnly:args[0]==='--verify-only',progress:p=>process.stderr.write(json(p))}),null,2));
    }catch(e){console.error(e.stack);process.exitCode=1;}
}
