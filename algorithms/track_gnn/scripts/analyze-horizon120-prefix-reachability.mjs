import { readFileSync,mkdirSync,realpathSync } from 'node:fs';
import { resolve,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { read,json,digest,immutable } from './lib/physical-pilot-files.mjs';
import { pin,supplementSnapshot } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { need,auditRoute,summarize,finite } from './lib/horizon120-prefix-diagnosis.mjs';
export const PATHS={
    source:'output/horizon120-observed-source/p54c-v1/949872d1c33dcf10',
    geometry:'output/horizon120-supplement-geometry/p54g-v1/81b0da5adc56c041',
    smoke:'output/horizon120-supplement-smoke/p54g-v1/a12e3122351457c1',
    priorQa:'output/horizon120-supplement-smoke-qa/p54g-v1/2026-10-23T05-06-48-912Z',
    priorAnalysis:'output/horizon120-supplement-smoke-analysis/p54g-v1/58e7257a27a9429a'};
export const protectedSnapshot=()=>({old:supplementSnapshot(),geometry:treeHashes(resolve(root,PATHS.geometry)),
    smoke:treeHashes(resolve(root,PATHS.smoke)),priorQa:treeHashes(resolve(root,PATHS.priorQa)),priorAnalysis:treeHashes(resolve(root,PATHS.priorAnalysis))});
const sourceFiles=['scripts/analyze-horizon120-prefix-reachability.mjs','scripts/lib/horizon120-prefix-diagnosis.mjs'];
export function loadTrainRows(){
    const directory=resolve(root,PATHS.source);pin(directory);
    // Use the public role/hash index to select train lines BEFORE parsing their labels.
    const index=read(resolve(directory,'input-index.json')).filter(r=>r.reservedRole==='train-new');
    need(index.length===72&&new Set(index.map(r=>r.candidateId)).size===72,'old72-index');
    const wanted=new Map(index.map(r=>[r.inputLineSHA256,r])),selected=[];
    for(const line of readFileSync(resolve(directory,'observed-inputs.jsonl'),'utf8').trimEnd().split('\n')){
        const item=wanted.get(digest(line+'\n'));if(!item)continue;
        const value=JSON.parse(line);need(value.geometry.candidateId===item.candidateId&&value.geometry.reservedRole==='train-new','index-binding');
        selected.push(value);
    }
    need(selected.length===72,'old72-lines');return selected;
}
export function loadRecord(row,provenance){
    need(row.reservedRole==='train-new','train-only-before-file-open');
    const file=resolve(root,provenance.sourceEnvelope);
    need(file.startsWith(root+'\\')||file.startsWith(root+'/'),'source-within-root');
    const bytes=readFileSync(file);need(digest(bytes)===provenance.sourceEnvelopeSHA256,'raw-envelope-hash');
    const envelope=JSON.parse(bytes),record=envelope.record;
    need(record&&digest(json(record))===provenance.sourceRecordSHA256&&envelope.recordSHA256===provenance.sourceRecordSHA256,'raw-record-hash');
    need(record.candidateId===row.candidateId&&record.physicalContextHash===provenance.sourcePhysicalContextHash,'raw-context');
    return record;
}
export async function analyze({verifyOnly=false}={}){
    for(const field of ['geometry','priorQa','priorAnalysis'])pin(resolve(root,PATHS[field]));
    const prior=read(resolve(root,PATHS.priorQa,'verification-report.json'));
    need(prior.allEngineeringChecksPassed&&prior.totalChecks===2062&&!prior.readyForRemaining96Review,'prior-gate');
    const before=protectedSnapshot(),routes=[],bindings=[];
    for(const input of loadTrainRows()){
        const record=loadRecord(input.geometry,input.observation);
        routes.push(auditRoute(input.geometry,record,'old-train72'));
        bindings.push({candidateId:record.candidateId,cohort:'old-train72',sourceEnvelope:input.observation.sourceEnvelope,
            sourceEnvelopeSHA256:input.observation.sourceEnvelopeSHA256,sourceRecordSHA256:input.observation.sourceRecordSHA256,
            physicalContextHash:record.physicalContextHash,staticSHA256:digest(json(input.geometry.static))});
    }
    const contextBytes=readFileSync(resolve(root,PATHS.smoke,'context-manifest.json')),smoke=JSON.parse(contextBytes),
        entries=read(resolve(root,PATHS.geometry,'rebuilt-entries.json'));
    need(digest(contextBytes)===prior.physicalContextHash,'frozen-smoke-context');
    const pointer=read(resolve(root,PATHS.smoke,'latest-report.json')),reportDirectory=resolve(root,PATHS.smoke,pointer.reportDirectory);
    need(digest(readFileSync(resolve(reportDirectory,'output-manifest.json')))===pointer.manifestSHA256,'smoke-report-manifest');pin(reportDirectory);
    const progress=readFileSync(resolve(reportDirectory,'progress-index.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
    need(progress.length===108&&progress.filter(r=>r.runStatus==='not-run').length===96,'fixed96-not-run');
    need(smoke.authorizedIds.length===12&&new Set(smoke.authorizedIds).size===12,'fixed12');
    for(const id of smoke.authorizedIds){
        const entry=entries.find(e=>e.row.candidateId===id);need(entry?.row.reservedRole==='train-new','smoke-train-only');
        const sourceEnvelope=PATHS.smoke+'/ledger/results/'+id+'.json',bytes=readFileSync(resolve(root,sourceEnvelope)),envelope=JSON.parse(bytes);
        const proof=progress.find(p=>p.candidateId===id);need(proof?.selectedForSmoke&&proof.runStatus==='completed'&&proof.recordSHA256===envelope.recordSHA256,'smoke-report-binding');
        const record=loadRecord(entry.row,{sourceEnvelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:proof.recordSHA256,
            sourcePhysicalContextHash:digest(contextBytes)});
        need(record.candidateSHA256===digest(JSON.stringify(entry.candidate)),'new-candidate-hash');
        routes.push(auditRoute(entry.row,record,'new-smoke12'));
        bindings.push({candidateId:id,cohort:'new-smoke12',sourceEnvelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:envelope.recordSHA256,
            physicalContextHash:record.physicalContextHash,staticSHA256:digest(json(entry.row.static))});
    }
    need(routes.length===84,'all84');
    const summary=summarize(routes),context={version:'train-only-prefix-reachability-p54h-v1',paths:PATHS,
        sourceHashes:Object.fromEntries(sourceFiles.map(f=>[f,digest(readFileSync(resolve(root,f)))])),
        bindingsSHA256:digest(json(bindings)),protectedSnapshotSHA256:digest(json(before)),
        oldTrainingRoutes:72,newDiagnosticSmokeRoutes:12,remaining96Authorized:false,newPhysicalRuns:0,optimizerSteps:0,testOpened:false,formalTrainingEligible:false};
    need(digest(json(protectedSnapshot()))===context.protectedSnapshotSHA256,'protected-history-changed');
    const contextHash=digest(json(context)),output=resolve(root,'output/horizon120-prefix-diagnosis/p54h-v1',contextHash.slice(0,16));
    const quality={allChecksPassed:true,trainOnly:true,routes:84,uniqueCandidateIds:84,sampleCount:routes.reduce((s,r)=>s+r.sampleCount,0),
        rawHashesAndContextsVerified:true,finiteMeasurements:true,oldRecordsUnchanged:true,
        newPhysicalRuns:0,optimizerSteps:0,testLabelReads:0,validationLabelReads:0,remainingNotRun:96,
        full108PhysicalComplete:false,readyForTraining:false,formalTrainingEligible:false};
    const proposal={status:'proposal-only-not-authorized-no-new-candidates',
        nextStep:'Pre-register a separate TRAIN-only controlled geometry pilot varying descent location while holding total functional inventory/count, physical parameters and mechanism fixed. Rebuild geometry before any small real-Rapier pilot.',
        comparisons:['earlier versus later registered descent with the same total entity inventory/count',
            'layout/turn distribution contrasts matched as closely as geometry permits; report residual differences',
            'score useful pairs only when both fixed candidates actually capture; retain all failures'],
        requiredSafeguards:['Never replace or relabel the frozen108 or run remaining96 automatically',
            'No outcome-based split changes; reserve independent validation by ancestry/component before labels',
            'No velocity resets, artificial seam loss, physics tuning or guided capture',
            'Do not infer a maximum feasible prefix length or friction coefficient from these small correlated groups',
            'Do not reuse old validation/test outcomes for the new training pilot'],
        claim:'Reachability diagnosis is necessary data engineering, not demonstrated GNN improvement or a physical calibration.'};
    const files={'context.json':json(context),'source-bindings.json':json(bindings),'route-diagnostics.jsonl':routes.map(json).join(''),
        'summary.json':json(summary),'next-controlled-pilot-proposal.json':json(proposal),'quality-report.json':json(quality)};
    finite({summary,routes,quality});if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...quality,overall:summary.overall,prefixContrasts:summary.descriptivePrefixContrasts};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const args=process.argv.slice(2);need(args.length===0||args.length===1&&args[0]==='--verify-only','usage [--verify-only]');
    console.log(JSON.stringify(await analyze({verifyOnly:args.length===1}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
