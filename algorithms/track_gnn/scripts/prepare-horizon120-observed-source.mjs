import { readFileSync,mkdirSync,existsSync,realpathSync } from 'node:fs';
import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadCollection,ledgerFor,pinManifest,collectionProtectedSnapshot,P54A_DIRECTORY,P54A_HASH } from './run-horizon120-collection.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,finite } from './lib/horizon120-data-protocol.mjs';

export const VERSION='horizon120-observed-graph-source-p54c-v1';
export const P54B_DIRECTORY='output/horizon120-collection/p54b-v1/3b4cb2603e8d69d1';
export const P54B_HASH='3b4cb2603e8d69d1133dd0e40203f21a91e34ffd3889c0e9f7efb9a4ebc041bf';
export const P54B_QA='output/horizon120-collection-qa/p54b-v1/2026-10-22T16-19-27-361Z';
export const observedSourceProtectedSnapshot=()=>({old:collectionProtectedSnapshot(),physical:treeHashes(resolve(root,P54B_DIRECTORY)),qa:treeHashes(resolve(root,P54B_QA))});
const need=(ok,why)=>{if(!ok)throw Error('P54C-source-'+why);},entry=fileURLToPath(import.meta.url);
export async function prepareObservedSource({verifyOnly=false,...extra}={}){
    need(typeof verifyOnly==='boolean'&&!Object.keys(extra).length,'no-physics-training-test-opening-or-overrides');
    const before=observedSourceProtectedSnapshot();pinManifest(P54B_QA);const qa=read(resolve(root,P54B_QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===1822&&qa.physicalComplete&&qa.readyForObservedGraphConversion
        &&qa.newRealRapierTrials===132&&qa.totalValidPhysicalResults===144&&qa.testLabelDecryptionsDuringQA===0&&qa.modelTestOpened===false,'prerequisite-QA');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'prerequisite-QA-code');
    const state=await loadCollection(P54B_DIRECTORY),ledger=ledgerFor(state,true),projection=ledger.recover();
    need(state.physicalContextHash===P54B_HASH&&projection.rows.length===132&&projection.rows.every(r=>r.runStatus==='completed'),'physical-completeness');
    const inputs=state.graphRows.map(geometry=>{
        const id=geometry.candidateId,role=geometry.reservedRole,binding=state.bindings.find(b=>b.candidateId===id),reference=state.admitted.find(r=>r.candidateId===id);
        let observation;
        if(role==='test-sealed-new'){
            const envelope=ledger.result(id);need(!reference&&envelope.storage==='encrypted-test-label'&&!('record'in envelope),'test-must-stay-sealed');
            observation={candidateId:id,reservedRole:role,labelAvailability:'sealed-not-opened',runStatus:'completed-sealed',evaluation:null,executionError:null,
                sourcePhysicalContextHash:P54B_HASH,sourceEnvelope:P54B_DIRECTORY+'/ledger/results/'+id+'.json',
                sourceEnvelopeSHA256:digest(readFileSync(ledger.file('results',id))),sourceRecordSHA256:envelope.recordSHA256,
                rawSourceFlagsNotRewritten:true,admission:'static-input-only-labels-not-opened',formalTrainingEligible:false};
        }else{
            const sourceEnvelope=reference?.sourceRecordEnvelope??P54B_DIRECTORY+'/ledger/results/'+id+'.json',bytes=readFileSync(resolve(root,sourceEnvelope)),
                record=reference?JSON.parse(bytes).record:ledger.result(id).record;
            need(record.candidateId===id&&record.reservedRole===role&&record.runStatus==='completed'&&record.executionError===null
                &&record.evaluation.labelMask===true&&stable(record.physics)===stable(geometry.static.physics)
                &&record.evaluation.termination===record.termination&&record.evaluation.observationHorizonSeconds===120,'observed-label-or-physics');
            observation={candidateId:id,reservedRole:role,labelAvailability:'observed-development',runStatus:record.runStatus,
                evaluation:record.evaluation,executionError:null,termination:record.termination,sourcePhysicalContextHash:record.physicalContextHash,
                sourceEnvelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:digest(json(record)),sourceCandidateSHA256:record.candidateSHA256,
                sourceDiagnosticOnly:record.diagnosticOnly,sourceTrainingEligible:record.trainingEligible,rawSourceFlagsNotRewritten:true,
                admission:reference?'accepted-P53B-development-reference':'accepted-P54B-development-observation',formalTrainingEligible:false};
        }
        need(binding.graphInputSHA256===digest(json(geometry))&&binding.reservedRole===role,'geometry-binding');
        return{version:VERSION,geometry,observation,formalTrainingEligible:false};
    }),index=inputs.map(r=>({candidateId:r.geometry.candidateId,reservedRole:r.geometry.reservedRole,
        inputLineSHA256:digest(json(r)),geometryLineSHA256:digest(json(r.geometry)),labelAvailability:r.observation.labelAvailability,
        sourceEnvelope:r.observation.sourceEnvelope,sourceEnvelopeSHA256:r.observation.sourceEnvelopeSHA256,formalTrainingEligible:false}));
    need(inputs.length===144&&index.filter(r=>r.labelAvailability==='observed-development').length===108
        &&index.filter(r=>r.labelAvailability==='sealed-not-opened').length===36,'counts');finite(inputs);
    const vocabularyBytes=readFileSync(resolve(root,'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4/vocabulary.json')),
        proofs=read(resolve(root,P54A_DIRECTORY,'split-and-hard-pair-audit.json')),sourceHashes=sourceTreeHashes(entry),
        context={version:VERSION,datasetProtocolContextHash:P54A_HASH,physicalExecutionContextHash:P54B_HASH,
            prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,P54B_QA,'output-manifest.json'))),
            sourceHashes,inputRowsSHA256:digest(inputs.map(json).join('')),inputIndexSHA256:digest(json(index)),vocabularySHA256:digest(vocabularyBytes),
            staticGeometrySource:P54A_DIRECTORY+'/graph-inputs.jsonl',staticGeometrySourceSHA256:digest(readFileSync(resolve(root,P54A_DIRECTORY,'graph-inputs.jsonl'))),
            fixedRoleAssignmentsSHA256:digest(json(state.bindings.map(b=>({candidateId:b.candidateId,reservedRole:b.reservedRole})))),
            protectedSnapshotSHA256:digest(json(before)),physicalTrialsExecuted:0,modelTestOpened:false,testLabelDecryptions:0,
            normalizationFits:0,trainingRuns:0,formalTrainingEligible:false},contextHash=digest(json(context)),
        output=resolve(root,'output/horizon120-observed-source/p54c-v1',contextHash.slice(0,16)),freeze=resolve(output,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),
        report={version:VERSION,candidates:144,roleCounts:{'train-new':72,'validation-new':36,'test-sealed-new':36},observedDevelopmentLabels:108,
            sealedTestInputs:36,testLabelsOpened:0,physicalTrialsExecuted:0,normalizationFitted:false,trainingRuns:0,
            originalGeometryAndRawLabelsUnchanged:true,newClassificationLossAdapterRequired:true,formalTrainingEligible:false},
        files={'context.json':json(context),'observed-inputs.jsonl':inputs.map(json).join(''),'input-index.json':json(index),
            'vocabulary.json':vocabularyBytes.toString('utf8'),'split-and-hard-pair-audit.json':json(proofs),'protected-before.json':json(before),
            'quality-report.json':json(report),'freeze-record.json':json({contextHash,frozenAtUtc,testLabelsOpened:false,physicalTrialsExecuted:0,formalTrainingEligible:false})};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(observedSourceProtectedSnapshot())===stable(before)&&stable(sourceTreeHashes(entry))===stable(sourceHashes),'protected-input-or-code-drift');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...report};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(await prepareObservedSource({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(error){console.error(error.stack);process.exitCode=1;}}
