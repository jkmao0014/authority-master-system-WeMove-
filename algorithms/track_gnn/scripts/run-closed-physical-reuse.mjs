import { readFileSync,writeFileSync,mkdirSync,existsSync,realpathSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve,dirname,relative } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { generateClosedReuseCandidates,CLOSED_REUSE_VERSION } from '../assets/vendor/motion-design/ClosedPhysicalReuseSearch.js';
import { UNIFORM_CHANNEL_PHYSICS } from '../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { measureFourLowerGeometry } from './lib/four-lower-geometry-evidence.mjs';
import { runClosedReuseTrial,validateClosedReuseRecord } from './lib/closed-physical-reuse-rapier.mjs';

const root=resolve(dirname(fileURLToPath(import.meta.url)),'..'),sha=x=>createHash('sha256').update(x).digest('hex');
function hashes(){
    const found=new Map();function visit(f){
        if(found.has(f))return;const bytes=readFileSync(f);found.set(f,sha(bytes));
        if(/\.(mjs|js)$/.test(f))for(const m of bytes.toString('utf8').matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g))visit(resolve(dirname(f),m[1]));
    }visit(fileURLToPath(import.meta.url));return Object.fromEntries([...found].map(([f,h])=>[relative(root,f).replaceAll('\\','/'),h]).sort(([a],[b])=>a.localeCompare(b)));
}
function immutable(path,value){
    const text=JSON.stringify(value)+'\n';if(existsSync(path)){if(readFileSync(path,'utf8')!==text)throw Error('immutable-closed-reuse-output-mismatch');}
    else writeFileSync(path,text,{flag:'wx'});
}
export function loadP6Evidence(directory=resolve(root,'output/physical-nonuniform-pilot/v1/7e447119ce0cb01d')){
    const manifest=JSON.parse(readFileSync(resolve(directory,'output-manifest.json'))),context=JSON.parse(readFileSync(resolve(directory,'context-manifest.json')));
    if(sha(JSON.stringify(context))!==manifest.physicalContextHash||Object.entries(manifest.files).some(([f,h])=>sha(readFileSync(resolve(directory,f)))!==h))throw Error('P5-evidence-source-hash-mismatch');
    if(Object.entries(context.assetHashes).some(([model,h])=>sha(readFileSync(resolve(root,'assets/models/edited',model)))!==h))throw Error('P5-measured-assets-have-changed');
    const curveEvidence=Object.fromEntries(['7.glb','8.glb','9.glb','10.glb'].map(model=>[model,JSON.parse(readFileSync(resolve(directory,`clearance-${model}.json`)))]));
    return{fourEvidence:measureFourLowerGeometry(resolve(root,'assets/models/edited/4.glb')),curveEvidence,evidenceContextHash:manifest.physicalContextHash};
}
const row=r=>({candidateId:r.candidateId,taskId:r.taskId,runStatus:r.runStatus,captured:r.captured,captureLabel:r.captureLabel,labelMask:r.labelMask,
    completedPhysicalReuse:r.state?.completedPhysicalReuse??null,visits:r.state?.visits.length??0,
    effectiveMotionTimeCensored:r.effectiveMotionTimeCensored??null,labelMasks:r.labelMasks??null,
    failureType:r.failureType??null,failureModelName:r.failureModelName??null,failureSequenceIndex:r.failureSequenceIndex??null,
    time:r.time??null,effectiveMotionTime:r.effectiveMotionTime??null,trajectoryLength:r.trajectoryLength??null});
const counts=(rows,key)=>rows.reduce((a,r)=>{const k=String(r[key]);a[k]=(a[k]||0)+1;return a;},{});

export async function runClosedPhysicalReuse({taskPath=resolve(root,'assets/data/motion-design/physical_closed_reuse_task_p6_v1.json'),limit=Infinity,
    verifyOnly=false,outputBase=resolve(root,'output/physical-closed-reuse/v1'),log=console.log,evidence=loadP6Evidence()}={}){
    if(limit!==Infinity&&(!Number.isInteger(limit)||limit<0))throw Error('invalid-run-limit');
    const task=JSON.parse(readFileSync(taskPath)),generation=generateClosedReuseCandidates(task,evidence),candidates=generation.candidates;
    const models=[...new Set(candidates.flatMap(c=>c.graph.entities.map(e=>e.modelName)))].sort();
    const context={version:CLOSED_REUSE_VERSION,task,physics:UNIFORM_CHANNEL_PHYSICS,evidenceContextHash:evidence.evidenceContextHash,
        evidenceHashes:Object.fromEntries(Object.entries(evidence.curveEvidence).map(([m,e])=>[m,e.proofSHA256])),
        sourceHashes:hashes(),assetHashes:Object.fromEntries(models.map(m=>[m,sha(readFileSync(resolve(root,'assets/models/edited',m)))])),
        runtime:{node:process.version,platform:process.platform,arch:process.arch},formalTrainingEligible:false};
    const physicalContextHash=sha(JSON.stringify(context)),output=resolve(outputBase,physicalContextHash.slice(0,16));
    if(verifyOnly&&!existsSync(output))throw Error('no-matching-closed-reuse-context');mkdirSync(output,{recursive:true});
    immutable(resolve(output,'context-manifest.json'),context);immutable(resolve(output,'candidates.json'),generation);
    const records=[],notRun=[];let executed=0,reused=0;
    for(const c of candidates){
        const path=resolve(output,`${c.candidateId}-trial-0.json`);let r;
        if(existsSync(path)){r=JSON.parse(readFileSync(path));validateClosedReuseRecord(r,c,physicalContextHash);reused++;}
        else if(verifyOnly||executed>=limit){notRun.push({candidateId:c.candidateId,taskId:c.taskId,runStatus:'not-run',captured:null,captureLabel:null,labelMask:false,formalTrainingEligible:false});continue;}
        else{
            log(`Rapier ${c.candidateId}, seed ${c.seedIndex}, entities ${c.functionalEntityCount}, visits ${c.plannedVisitCount}`);
            try{r=await runClosedReuseTrial(c,{root,evidence});}
            catch(error){r={runStatus:'execution-error',captured:null,captureLabel:null,labelMask:false,executionError:error.stack||String(error),formalTrainingEligible:false,gnnInvoked:false};}
            Object.assign(r,{candidateId:c.candidateId,taskId:c.taskId,physicalContextHash,trialIndex:0});
            writeFileSync(path,JSON.stringify(r)+'\n',{flag:'wx'});executed++;validateClosedReuseRecord(r,c,physicalContextHash);
        }
        records.push(r);if(!verifyOnly)writeFileSync(resolve(output,'checkpoint.json'),JSON.stringify({physicalContextHash,recordedIds:records.map(r=>r.candidateId),remaining:candidates.length-records.length})+'\n');
    }
    const completed=records.filter(r=>r.runStatus==='completed'),captured=completed.filter(r=>r.captured);
    const ranked=[...completed].sort((a,b)=>Number(b.captured)-Number(a.captured)||(a.captured&&b.captured?b.effectiveMotionTime-a.effectiveMotionTime:0)||a.candidateId.localeCompare(b.candidateId));
    const best=ranked.find(r=>r.captured);
    const report={version:CLOSED_REUSE_VERSION,physicalContextHash,geometrySearch:generation.diagnostics,heuristic:generation.heuristic,
        candidateCount:candidates.length,physicalCandidateLimit:task.maxPhysicalCandidates,executedThisRun:executed,reusedThisRun:reused,
        realRapierCompleted:completed.length,notRun:notRun.length,executionErrors:records.filter(r=>r.runStatus==='execution-error').length,
        captured:captured.length,captureRate:completed.length?captured.length/completed.length:null,
        rightCensoredTimeouts:completed.filter(r=>r.effectiveMotionTimeCensored).length,captureLabelMeaning:'capture-within-frozen-30-second-horizon-not-an-unbounded-impossibility-label',
        milestones:{sharedTopExited:completed.filter(r=>r.state.visits[0].exitStep!==null).length,
            sharedLowerContacted:completed.filter(r=>r.state.visits.some(v=>v.sequenceIndex>0&&v.instanceId==='shared'&&v.contactStep!==null)).length,
            completedPhysicalReuse:completed.filter(r=>r.state.completedPhysicalReuse).length,
            released:completed.filter(r=>r.state.released).length,landedOnMK:completed.filter(r=>r.state.landed).length},
        failureTypes:counts(completed.filter(r=>!r.captured),'failureType'),failureModels:counts(completed.filter(r=>!r.captured),'failureModelName'),
        failureSequenceIndices:counts(completed.filter(r=>!r.captured),'failureSequenceIndex'),bestFound:best?row(best):null,
        cases:[...records,...notRun].map(row),
        quality:{uniqueIds:new Set(candidates.map(c=>c.candidateId)).size===candidates.length,allPhysicalComplete:candidates.length>0&&completed.length===candidates.length,
            noInvalidStaticContact:candidates.every(c=>c.walk.slice(1).every((id,i)=>c.graph.edges.some(e=>e.from===c.walk[i]&&e.to===id))),
            flightSeparate:candidates.every(c=>c.proposedFlight.hardConstraintPassed===null),
            uniformFriction:completed.every(r=>[...r.colliderFriction,r.ballFriction].every(f=>Math.abs(f-UNIFORM_CHANNEL_PHYSICS.friction)<1e-6)),
            fullReuseAndCaptureObserved:captured.length>0,singleTaskFamily:new Set(candidates.map(c=>c.taskFamilyId)).size===1,
            failuresRetained:completed.filter(r=>!r.captured).every(r=>r.trajectory.length>1&&r.failurePosition),
            readyForGnnTraining:false,splitsCreated:false},
        scope:'finite-budget geometry search and true Rapier; not global optimum or a trained GNN',gnnInvoked:false,formalTrainingEligible:false};
    if(!verifyOnly){
        const write=(f,v)=>writeFileSync(resolve(output,f),JSON.stringify(v,null,2)+'\n');write('quality-report.json',report);
        write('checkpoint.json',{physicalContextHash,recordedIds:records.map(r=>r.candidateId),notRunIds:notRun.map(r=>r.candidateId)});
        write('ranking.json',{physicalContextHash,bestFound:report.bestFound,ranked:ranked.map(row)});
        writeFileSync(resolve(output,'physical-results.jsonl'),[...records,...notRun].map(r=>JSON.stringify(r)).join('\n')+'\n');
        writeFileSync(resolve(output,'graph-preparation.jsonl'),candidates.map(c=>JSON.stringify({...c,physicalContextHash,physicalResult:row(records.find(r=>r.candidateId===c.candidateId)||notRun.find(r=>r.candidateId===c.candidateId)),split:'unassigned-family-group-required'})).join('\n')+'\n');
        const files=['context-manifest.json','candidates.json','quality-report.json','checkpoint.json','ranking.json','physical-results.jsonl','graph-preparation.jsonl',...records.map(r=>`${r.candidateId}-trial-0.json`)];
        write('output-manifest.json',{physicalContextHash,files:Object.fromEntries(files.map(f=>[f,sha(readFileSync(resolve(output,f)))]))});
    }else{
        const manifest=JSON.parse(readFileSync(resolve(output,'output-manifest.json')));
        if(manifest.physicalContextHash!==physicalContextHash||Object.entries(manifest.files).some(([f,h])=>sha(readFileSync(resolve(output,f)))!==h))throw Error('closed-reuse-output-hash-mismatch');
    }
    return{output,report};
}
if(process.argv[1]&&pathToFileURL(realpathSync(resolve(process.argv[1]))).href===import.meta.url){
    try{
        const options={};for(let i=2;i<process.argv.length;i++){
            if(process.argv[i]==='--limit')options.limit=Number(process.argv[++i]);else if(process.argv[i]==='--verify-only')options.verifyOnly=true;
            else if(process.argv[i]==='--task')options.taskPath=resolve(process.argv[++i]);else throw Error(`unknown-option:${process.argv[i]}`);
        }
        const {output,report}=await runClosedPhysicalReuse(options);console.log(JSON.stringify({output,...report},null,2));if(report.executionErrors)process.exitCode=1;
    }catch(error){console.error(error);process.exitCode=1;}
}
