import { readFileSync,mkdirSync,realpathSync } from 'node:fs';import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadPhysical,ledgerFor,physicalProtectedSnapshot } from './run-descent-controlled-physical.mjs';
import { pin } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { createHorizonContract } from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { VERSION,need,diagnose,summarizeDiagnoses } from './lib/landing-gate-diagnosis.mjs';
export const PHYSICAL='output/descent-controlled-physical/p54j-v1/204b54e11daae3e8';
export const PHYSICAL_QA='output/descent-controlled-physical-qa/p54j-v1/2026-10-23T06-02-55-645Z';
export const landingProtectedSnapshot=()=>({old:physicalProtectedSnapshot(),physical:treeHashes(resolve(root,PHYSICAL)),physicalQa:treeHashes(resolve(root,PHYSICAL_QA))});
export async function analyze({verifyOnly=false}={}){
    pin(PHYSICAL_QA);const prior=read(resolve(root,PHYSICAL_QA,'verification-report.json'));
    need(prior.allEngineeringChecksPassed&&prior.freshChecks===123&&prior.newPhysicalTrialsDuringQA===0,'P54J-QA');
    for(const[f,h]of Object.entries(prior.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'P54J-source-changed');
    const state=await loadPhysical(PHYSICAL),ledger=ledgerFor(state,true),projection=ledger.recover().projection;
    need(projection.counts.completed===12&&projection.rows.every(r=>r.runStatus==='completed'),'all12-required');
    const before=landingProtectedSnapshot(),cases=[],bindings=[],pointer=read(resolve(state.output,'latest-report.json')),
        reportDirectory=resolve(state.output,pointer.reportDirectory),manifest=pin(reportDirectory);
    need(digest(readFileSync(resolve(reportDirectory,'output-manifest.json')))===pointer.manifestSHA256,'physical-report-hash');
    for(const row of state.context.runRows){
        need(row.reservedRole==='train-new','train-only-before-source-read');
        const record=ledger.result(row.candidateId),e=state.geometry.byId.get(row.candidateId),
            envelope='ledger/results/'+row.candidateId+'.json',bytes=readFileSync(resolve(state.output,envelope));
        need(digest(bytes)===manifest.resultEnvelopes[envelope],'frozen-raw-envelope');
        cases.push({...diagnose(record,createHorizonContract(e.candidate,state.geometry.runtimeInputs.basinEvidence),e.row),
            arm:row.arm,pairId:row.pairId,sourceRecordSHA256:digest(json(record))});
        bindings.push({candidateId:row.candidateId,arm:row.arm,pairId:row.pairId,reservedRole:row.reservedRole,
            sourceEnvelope:PHYSICAL+'/'+envelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:digest(json(record)),
            physicalContextHash:record.physicalContextHash,geometryContextHash:record.sourceContextHash});
    }
    const summary=summarizeDiagnoses(cases),quality={allEngineeringChecksPassed:true,routes:12,
        candidateIdsUnique:new Set(cases.map(c=>c.candidateId)).size===12,rawHashesVerified:true,
        instrumentedReplayExactlyMatchesAll:true,finiteMeasurements:true,newPhysicalRuns:0,optimizerSteps:0,
        sourceLabelsChanged:0,old96NotRun:96,validationLabelsRead:0,testLabelReads:0,testOpened:false,readyForTraining:false,formalTrainingEligible:false},
        context={version:VERSION,physicalDirectory:PHYSICAL,physicalContextHash:state.physicalContextHash,
            physicalQaManifestSHA256:digest(readFileSync(resolve(root,PHYSICAL_QA,'output-manifest.json'))),
            finalPhysicalReportManifestSHA256:pointer.manifestSHA256,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),
            bindingsSHA256:digest(json(bindings)),protectedSnapshotSHA256:digest(json(before)),
            newPhysicalRuns:0,optimizerSteps:0,testOpened:false,formalTrainingEligible:false},
        contextHash=digest(json(context)),output=resolve(root,'output/descent-landing-diagnosis/p54k-v1',contextHash.slice(0,16)),
        next={status:'proposal-only-no-candidate-generation-or-physical-runs',
            observation:'two receiver exits crossed above frozen height band; one low-speed receiver exit uncompleted and one lower return censored at120s',
            nextControlledGeometryStudy:['separate ordinary-drop receiver-window evidence from reused-lower-channel landing evidence',
                'pre-register a small TRAIN-only set of geometry variants changing receiver approach/turn allocation, not gate tolerances or materials',
                'match used functional inventory and total count, disclose support/turn-spacing differences, freeze all variants before labels',
                'include fixed captured references and fixed failure controls; do not pick replacements after failure',
                'require successful completion pairs before claiming time-ranking coverage'],
            forbidden:['do not widen height tolerance0.16 or horizontal tolerance0.25',
                'do not relabel old wrong-order as capture or timeout as successful motion time',
                'do not extend the frozen120s horizon or extrapolate that timeout will eventually capture',
                'do not assume a friction-only cause or reality calibration','do not authorize old96 or train models'],formalTrainingEligible:false};
    need(digest(json(landingProtectedSnapshot()))===context.protectedSnapshotSHA256,'history-or-labels-changed');
    const files={'context.json':json(context),'source-bindings.json':json(bindings),'case-diagnostics.jsonl':cases.map(json).join(''),
        'summary.json':json(summary),'quality-report.json':json(quality),'next-geometry-study-proposal.json':json(next)};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...quality,summary};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const args=process.argv.slice(2);need(args.length===0||args.length===1&&args[0]==='--verify-only','usage [--verify-only]');
    console.log(JSON.stringify(await analyze({verifyOnly:args.length===1}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
