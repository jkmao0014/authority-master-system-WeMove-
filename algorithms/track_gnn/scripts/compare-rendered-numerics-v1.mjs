import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {randomUUID} from 'node:crypto';
import {loadWebRound,recordView} from './lib/platform-web-v3.mjs';
import{liveNumericsRuntime as liveRuntime,NUMERICS_VERSION as COMPLETION_VERSION}from'./lib/rendered-live-numerics-v1.mjs';
import{LIVE_MODEL}from'./lib/rendered-live-v1.mjs';
import {fixedNumericsLabel as fixedLabel} from './lib/rendered-numerics-labels-v1.mjs';
import {bestMeasuredCandidate} from './lib/physical-candidate-choice-v1.mjs';
import {PROJECT_ROOT as root} from './lib/platform-simulation.mjs';
let text='';for await(const b of process.stdin)text+=b;const body=JSON.parse(text);assert.equal(Object.keys(body).join(','),'searchId');const round=loadWebRound(body.searchId);assert.equal(round.modelId,LIVE_MODEL);assert.equal(round.completionVersion,COMPLETION_VERSION);assert(round.entries.length>0&&round.entries.length<=16);
const rt=await liveRuntime();assert.equal(rt.environmentHash,round.environmentHash);const comparisonId=randomUUID(),folder=resolve(root,'output/platform-web/v8/rendered-comparisons',body.searchId,comparisonId);mkdirSync(folder,{recursive:true});const rows=[],physical=new Map();
for(const entry of round.entries){let record=null,label,error=null;try{record=await rt.simulateCandidate(entry.static,{candidateId:entry.candidateId});label=fixedLabel(record,'rendered-unified-numerics-development-v1');}catch(e){error=e.message;label={status:'execution-error',captureLabel:null,classificationMask:false,timeRegressionMask:false,successfulEffectiveMotionTime_s:null,reason:error};}
 rows.push({candidateId:entry.candidateId,functionalEntities:entry.prediction.functionalEntities,layers:entry.prediction.actualLayers,label});writeFileSync(resolve(folder,entry.candidateId+'.json.gz'),gzipSync(JSON.stringify({candidateId:entry.candidateId,record,label,error})));if(record&&label.status==='success')physical.set(entry.candidateId,recordView(record,label));}
const best=bestMeasuredCandidate(rows),result={searchId:body.searchId,comparisonId,environmentHash:rt.environmentHash,modelId:LIVE_MODEL,completionVersion:COMPLETION_VERSION,geometryFamily:'rendered',rows,bestCandidateId:best?.candidateId??null,bestSuccessfulTime_s:best?.label.successfulEffectiveMotionTime_s??null,physicsRuns:rows.length,successfulCandidates:rows.filter(r=>r.label.status==='success').length,candidatePoolOnly:true,trainingEligible:false};writeFileSync(resolve(folder,'comparison.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({...result,bestPhysical:best?physical.get(best.candidateId):null}));
