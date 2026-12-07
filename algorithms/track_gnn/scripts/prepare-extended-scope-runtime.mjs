import { readFileSync,mkdirSync,realpathSync } from 'node:fs';
import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { extendedScopeSnapshot,loadExtendedProtocolInputs } from './prepare-extended-scope-data-protocol.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { validateProtocol,stable } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,makeAcceptanceFixtures,extendedRow,extendedFacts,makeContactFixture } from './lib/extended-scope-geometry.mjs';
import { createExtendedContract } from '../assets/vendor/motion-design/ExtendedScopeObserver.js';

export const P50_DIRECTORY='output/extended-scope-data-protocol/p50-v1/2f0a9efc2853b31a';
export const P50_QA='output/extended-scope-data-protocol-qa/p50-v1/2026-10-22T12-27-09-957Z';
export const runtimeSnapshot=()=>({old:extendedScopeSnapshot(),p50:treeHashes(resolve(root,P50_DIRECTORY)),qa:treeHashes(resolve(root,P50_QA))});
export function loadRuntimeInputs(){
    for(const d of[P50_DIRECTORY,P50_QA])for(const[f,h]of Object.entries(read(resolve(root,d,'output-manifest.json')).files))
        if(digest(readFileSync(resolve(root,d,f)))!==h)throw Error('P51-P50-prerequisite-hash');
    validateProtocol(read(resolve(root,P50_DIRECTORY,'protocol.json')));
    const qa=read(resolve(root,P50_QA,'verification-report.json'));
    if(!qa.allEngineeringChecksPassed||qa.totalTests!==941||!qa.oldDataModelsLabelsSplitsP47P48P49AndNewProtocolUnchanged)throw Error('P51-P50-QA');
    return loadExtendedProtocolInputs();
}
export function prepareRuntime({verifyOnly=false,...extra}={}){
    if(typeof verifyOnly!=='boolean'||Object.keys(extra).length)throw Error('P51-no-bulk-physics-training-or-parameter-overrides');
    const before=runtimeSnapshot(),inputs=loadRuntimeInputs(),entries=makeAcceptanceFixtures(inputs).map(c=>extendedRow(c,inputs.args));
    const negative=makeContactFixture(25,inputs.args);let rejected=null;
    try{createExtendedContract(negative,inputs.args.basinEvidence);}catch(e){rejected=e.message;}
    if(!rejected||!rejected.includes('scope-exceeded'))throw Error('P51-25-entity-negative-control');
    const facts=entries.filter(e=>e.row.mechanism!=='contact-interface-acceptance-only').map(extendedFacts);
    const report={version:VERSION,acceptanceFixtures:entries.length,
        cases:entries.map(e=>({candidateId:e.row.candidateId,...e.contractSummary})),negative25EntityRejected:true,
        ordinaryContactBenches:3,twoLayerTransferFixtures:6,geometryToFactsConverted:6,
        oldPhysicsAndInitializationUnchanged:true,oldObserverAndCodecUnchanged:true,
        fixtureDataPurpose:'runtime-acceptance-only-not-training-data',allFixturesNotRun:true,
        actualTrainingCandidatesGenerated:0,actualCandidateRoleAssignments:0,physicalTrialsExecuted:0,newModelsTrained:0,
        newDatasetCapacityAudit:'not-run',real24EntityStaticGeometryAccepted:true,
        readyForGeometryCapacityPreflight:true,readyForPhysics:false,readyForTraining:false,modelTestOpened:false,formalTrainingEligible:false};
    const codeHashes={...sourceTreeHashes(fileURLToPath(import.meta.url)),
        'ml/extended_scope_graph.py':digest(readFileSync(resolve(root,'ml/extended_scope_graph.py'))),
        'ml/unified_physical_graph.py':digest(readFileSync(resolve(root,'ml/unified_physical_graph.py')))};
    const context={version:VERSION,protocolManifestSHA256:digest(readFileSync(resolve(root,P50_DIRECTORY,'output-manifest.json'))),
        prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,P50_QA,'output-manifest.json'))),sourceHashes:codeHashes,
        vocabularySHA256:digest(readFileSync(resolve(root,'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4/vocabulary.json'))),
        fixturesSHA256:digest(json(entries)),negativeControlSHA256:digest(json(negative)),protectedSnapshotSHA256:digest(json(before)),
        physicalTrialsExecuted:0,newModelsTrained:0,modelTestOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/extended-scope-runtime/p51-v1',contextHash.slice(0,16)),
        files={'context.json':json(context),'acceptance-fixtures.json':json(entries),'scope-runtime-report.json':json(report),
            'graph-inputs.jsonl':entries.map(e=>json({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
            'derived-facts.json':json({facts,acceptanceOnly:true,reservationAllowed:false}),
            'negative-controls.json':json({candidate:negative,expectedRejection:rejected,runStatus:'not-run',labelMask:false,trainingData:false}),
            'protected-before.json':json(before)};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    if(stable(runtimeSnapshot())!==stable(before))throw Error('P51-protected-data-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...report};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);if(a.length!==1||!['--prepare-only','--verify-only'].includes(a[0]))throw Error('P51-usage: --prepare-only | --verify-only');
    console.log(JSON.stringify(prepareRuntime({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
