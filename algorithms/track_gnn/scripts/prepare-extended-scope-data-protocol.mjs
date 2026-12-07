import { readFileSync,mkdirSync,existsSync,realpathSync } from 'node:fs';
import { resolve,relative,basename,dirname } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { expandedGeometrySnapshot,loadExpandedInputs } from './prepare-expanded-return-geometry.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { resourceFingerprint,layoutFingerprint,turnWord } from './lib/matched-time-data-protocol.mjs';
import { physicalLayoutSignature } from './lib/multilayer-batch-candidates.mjs';
import { VERSION,buildProtocol,validateProtocol,plannedSlots,scopeReadiness,stable,canonicalTurns } from './lib/extended-scope-data-protocol.mjs';

export const P49_DIRECTORY='output/expanded-return-geometry/p49-v1/c94018687336f0cc';
export const P49_QA='output/expanded-return-geometry-qa/p49-v1/2026-10-22T10-06-43-861Z';
export const extendedScopeSnapshot=()=>({old:expandedGeometrySnapshot(),p49:treeHashes(resolve(root,P49_DIRECTORY)),qa:treeHashes(resolve(root,P49_QA))});
function verifyDirectory(directory){
    const manifest=read(resolve(root,directory,'output-manifest.json'));
    for(const[f,h]of Object.entries(manifest.files)){const target=resolve(root,directory,f);
        if(dirname(target)!==resolve(root,directory)||digest(readFileSync(target))!==h)throw Error('P50-prerequisite-hash:'+f);}
    return manifest;
}
export function loadExtendedProtocolInputs(){
    const parentManifest=verifyDirectory(P49_DIRECTORY);verifyDirectory(P49_QA);
    const contextBytes=readFileSync(resolve(root,P49_DIRECTORY,'context.json'));
    if(digest(contextBytes)!==parentManifest.contextHash||basename(P49_DIRECTORY)!==parentManifest.contextHash.slice(0,16))throw Error('P50-P49-context-hash');
    const qa=read(resolve(root,P49_QA,'verification-report.json'));
    if(!qa.allEngineeringChecksPassed||qa.totalTests!==901||qa.capacityGatePassed!==false
        ||!qa.oldDataModelsLabelsSplitsP47P48AndNewGeometriesUnchanged)throw Error('P50-P49-QA-prerequisite');
    const input=loadExpandedInputs(),added=read(resolve(root,P49_DIRECTORY,'new-candidates.json')).addedEntries,
        pending=readFileSync(resolve(root,P49_DIRECTORY,'pending-evidence.jsonl'),'utf8').trim().split('\n').filter(Boolean).map(JSON.parse);
    if(added.length!==48||pending.length!==36)throw Error('P50-P49-geometry-count');
    return{...input,added,pending};
}

// Pure static exclusion data: outcome fields, old test labels and GNN scores are never accessed.
export function staticExposure(candidate){
    const nodes=candidate.walk.map(id=>candidate.graph.nodes.find(n=>n.channelId===id));
    if(!nodes.length||nodes.some(n=>!n))throw Error('P50-exposure-selected-channel');
    const first=nodes[0],layoutHash=layoutFingerprint(candidate),aliases=[
        'layout:'+layoutHash,'shape:'+canonicalTurns(turnWord(nodes)),
        'resource:'+resourceFingerprint({inventory:candidate.graph.inventory,workspace:candidate.graph.workspace,
            startModel:first.modelName,startMode:first.modeId??first.mode.id})];
    for(const k of['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId']){const v=candidate[k]??candidate.recipe?.[k];if(v)aliases.push(k+':'+v);}
    return{candidateId:candidate.candidateId,layoutHash,canonicalLayoutSignature:physicalLayoutSignature(candidate),aliases:aliases.sort()};
}
export function buildExpandedExclusionIndex(inputs){
    const {args,history,base,added,pending}=inputs;
    const rows=[...args.geometryHistory.map(candidate=>({candidate,source:'P47-pinned-static-history',admission:'legacy-geometry-only'})),
        ...base.map(e=>({candidate:e.candidate,source:'P48-frozen-unlabelled-geometry',admission:'admitted-unlabelled'})),
        ...added.map(e=>({candidate:e.candidate,source:'P49-frozen-unlabelled-geometry',admission:'admitted-unlabelled'})),
        ...pending.map(e=>({candidate:e.candidate,source:'P49-quarantined-release-evidence',admission:'pending-evidence-not-admitted'}))];
    const records=rows.map(({candidate,source,admission})=>({...staticExposure(candidate),source,admission}));
    if(records.length!==491)throw Error('P50-exposure-record-count');
    return{version:VERSION,purpose:'conservative-historical-static-exposure-exclusion-not-training-data',
        legacyGeometryRecords:243,priorAdmittedUnlabelledGeometries:212,pendingEvidenceGeometries:36,totalStaticRecordsIndexed:491,
        aliases:[...new Set([...history.aliases,...records.flatMap(r=>r.aliases)])].sort(),
        canonicalLayoutSignatures:[...new Set(records.map(r=>r.canonicalLayoutSignature))].sort(),records,
        sourceInputHashes:history.inputHashes,legacyAliasIndexPreserved:true,physicalOutcomeFieldsUsed:false,gnnScoresUsed:false,
        sealedCounterflow12Read:false,oldTestLabelsUsed:false,quarantineConvertedToTrainingData:false,
        actualNewCandidates:0,formalTrainingEligible:false};
}
export function prepareExtendedScopeProtocol({verifyOnly=false,...extra}={}){
    if(typeof verifyOnly!=='boolean'||Object.keys(extra).length)throw Error('P50-no-generation-physics-training-or-protocol-overrides');
    const before=extendedScopeSnapshot(),inputs=loadExtendedProtocolInputs(),history=buildExpandedExclusionIndex(inputs),protocol=buildProtocol();validateProtocol(protocol);
    const runtimeSources=['assets/vendor/motion-design/GeneralOrderedBasinObserver.js','assets/vendor/motion-design/IntermediateFlightObserver.js',
        'assets/vendor/motion-design/ReuseThenLandingObserver.js','assets/vendor/motion-design/UnifiedDevelopmentObserver.js','ml/unified_physical_graph.py'];
    const runtimeMigration={version:VERSION,...scopeReadiness(),
        legacySourceHashes:Object.fromEntries(runtimeSources.map(f=>[f,digest(readFileSync(resolve(root,f)))])),
        requiredNextStage:['new versioned <=24-entity observer contracts; preserve ordered semantics and frozen physics',
            'new versioned <=24-entity graph codec; retain32-visit limit and train-only transforms',
            'new geometry-to-facts adapter and raw-global hard-pair parity',
            'positive17/20/24-entity and negative25-entity tests before any new candidates can qualify'],
        forbidden:['edit frozen legacy source','clip entity count or global maximum to16','reuse old labels as24-entity outcomes',
            'replace real physics with ideal path or old GNN scores','change initialization or other physical parameters']};
    const quality={version:VERSION,protocolFrozen:true,protocolSchemaAndArithmeticValid:true,
        approvedScope:{placementLayers:2,functionalEntitiesIncludingMK:[6,24],maximumVisitsIncludingMK:32},
        targets:protocol.targetsNotActualCounts,actual:{candidates:0,roleAssignments:0,train:0,validation:0,test:0,physicalTrials:0,trainingRuns:0},
        plannedSlots:36,slotsAreNotCandidateReservations:true,historicalStaticRecordsIndexed:491,
        physicalParametersAndSuccessDefinitionUnchanged:true,historicalLabelsAndSplitsUnchanged:true,
        oldKnownGeometryCannotBecomeNovelByVersionRename:true,pendingEvidenceQuarantined:true,
        scopeRuntimeImplementation:'pending-new-versioned-observer-and-codec',capacityAudit:'not-run-for-expanded-scope',
        readyForRuntimeMigration:true,readyForGeometryGeneration:false,readyForPhysics:false,readyForTraining:false,
        real24EntityGeometryProven:false,newIndependentTestCreated:false,modelTestOpened:false,formalTrainingEligible:false};
    const sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url)),context={version:VERSION,protocolSHA256:digest(json(protocol)),
        parentGeometryManifestSHA256:digest(readFileSync(resolve(root,P49_DIRECTORY,'output-manifest.json'))),
        parentQaManifestSHA256:digest(readFileSync(resolve(root,P49_QA,'output-manifest.json'))),
        staticExclusionIndexSHA256:digest(json(history)),runtimeMigrationSHA256:digest(json(runtimeMigration)),
        protectedSnapshotSHA256:digest(json(before)),sourceHashes,
        newCandidates:0,physicalTrials:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/extended-scope-data-protocol/p50-v1',contextHash.slice(0,16));
    const freezeAtUtc=existsSync(resolve(output,'freeze-record.json'))?read(resolve(output,'freeze-record.json')).freezeAtUtc:new Date().toISOString();
    const files={'context.json':json(context),'protocol.json':json(protocol),'runtime-migration-plan.json':json(runtimeMigration),
        'historical-static-exclusion-index.json':json(history),'quality-report.json':json(quality),
        'planned-role-slots.json':json({version:VERSION,plannedOnly:true,actualCandidateAssignments:{},slots:plannedSlots()}),
        'freeze-record.json':json({contextHash,freezeAtUtc,protocolSHA256:context.protocolSHA256,
            actualNewCandidates:0,physicalTrials:0,candidateSpecificRolesFrozen:false,newRuntimeImplemented:false,formalTrainingEligible:false}),
        'protected-before.json':json(before)};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    if(stable(extendedScopeSnapshot())!==stable(before)||stable(sourceTreeHashes(fileURLToPath(import.meta.url)))!==stable(sourceHashes))throw Error('P50-protected-data-or-source-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,protocolFrozen:true,approvedScope:quality.approvedScope,
        targetCandidates:144,targetTrain:72,targetValidation:36,targetTest:36,targetComponents:36,
        actualNewCandidates:0,candidateRoleAssignments:0,physicalTrials:0,trainingRuns:0,historicalStaticRecordsIndexed:491,
        oldDataLabelsSplitsModelsP47P48P49Unchanged:true,readyForRuntimeMigration:true,
        readyForGeometryGeneration:false,readyForPhysics:false,readyForTraining:false,modelTestOpened:false,formalTrainingEligible:false};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);if(a.length!==1||!['--prepare-only','--verify-only'].includes(a[0]))throw Error('P50-usage: --prepare-only | --verify-only');
    console.log(JSON.stringify(prepareExtendedScopeProtocol({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
