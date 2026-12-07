import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {randomUUID} from 'node:crypto';
import {loadWebRound,recordView} from './lib/platform-web-v3.mjs';
import {createUnifiedPlatformSimulation} from './lib/platform-simulation-v2.mjs';
import {derivePlatformLabel} from './lib/platform-dataset-labels.mjs';
import {bestMeasuredCandidate} from './lib/physical-candidate-choice-v1.mjs';
import {PROJECT_ROOT as root} from './lib/platform-simulation.mjs';
let text='';for await(const b of process.stdin)text+=b;
const body=JSON.parse(text);assert(Object.keys(body).length===1&&body.searchId);
const round=loadWebRound(body.searchId);assert(round.arm.startsWith('stepwise-'),'只比较逐步搭建候选');
assert(round.entries.length>0&&round.entries.length<=16,'每轮最多比较16个完整候选');
const rt=await createUnifiedPlatformSimulation();assert.equal(round.environmentHash,rt.environmentHash);
const comparisonId=randomUUID(),folder=resolve(root,'output/platform-web/v3/comparisons',body.searchId,comparisonId);mkdirSync(folder,{recursive:true});
const rows=[];let bestPhysical=null,bestTime=-Infinity;
for(const entry of round.entries){
    let record=null,label,error=null;
    try{record=await rt.simulateCandidate(entry.static,{candidateId:entry.candidateId});
        label=derivePlatformLabel(record,{environmentHash:rt.environmentHash,profile:rt.profile,protocolHash:'automatic-count-web-development-only'});
    }catch(e){error=e.message;label={status:'execution-error',captureLabel:null,classificationMask:false,timeRegressionMask:false,successfulEffectiveMotionTime_s:null,reason:error};}
    const row={candidateId:entry.candidateId,functionalEntities:entry.static.entities.filter(e=>e.modelName!=='1.glb').length,
        layers:new Set(entry.static.visits.map(v=>v.baseLayer)).size,label};rows.push(row);
    writeFileSync(resolve(folder,entry.candidateId+'.json.gz'),gzipSync(JSON.stringify({candidateId:entry.candidateId,record,label,error})+'\n'));
    if(record&&label.status==='success'&&label.successfulEffectiveMotionTime_s>bestTime){bestTime=label.successfulEffectiveMotionTime_s;bestPhysical=recordView(record,label);}
}
const best=bestMeasuredCandidate(rows);
// Resolve a possible equal-time ID tie using the exact same selection rule.
if(best&&bestPhysical&&best.label.successfulEffectiveMotionTime_s===bestTime){
    const {gunzipSync}=await import('node:zlib');const{readFileSync}=await import('node:fs');
    const saved=JSON.parse(gunzipSync(readFileSync(resolve(folder,best.candidateId+'.json.gz'))));bestPhysical=recordView(saved.record,saved.label);
}
const result={searchId:body.searchId,comparisonId,environmentHash:rt.environmentHash,modelId:round.modelId,rows,
    bestCandidateId:best?.candidateId??null,bestSuccessfulTime_s:best?.label.successfulEffectiveMotionTime_s??null,
    physicsRuns:rows.length,successfulCandidates:rows.filter(r=>r.label.status==='success').length,
    candidatePoolOnly:true,trainingEligible:false};
writeFileSync(resolve(folder,'comparison.json'),JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify({...result,bestPhysical:best?bestPhysical:null}));
