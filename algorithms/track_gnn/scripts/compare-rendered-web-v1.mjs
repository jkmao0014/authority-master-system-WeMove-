import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {randomUUID} from 'node:crypto';
import {loadWebRound,recordView} from './lib/platform-web-v3.mjs';
import {createRenderedSimulation} from './lib/rendered-simulation-v1.mjs';
import {derivePlatformLabel} from './lib/platform-dataset-labels.mjs';
import {bestMeasuredCandidate} from './lib/physical-candidate-choice-v1.mjs';
import {PROJECT_ROOT as root} from './lib/platform-simulation.mjs';
let text='';for await(const b of process.stdin)text+=b;
const body=JSON.parse(text);assert.equal(Object.keys(body).join(','),'searchId');
const round=loadWebRound(body.searchId);assert.equal(round.geometryFamily,'rendered');assert(round.entries.length>0&&round.entries.length<=16);
const rt=await createRenderedSimulation();assert.equal(round.environmentHash,rt.environmentHash);
const comparisonId=randomUUID(),folder=resolve(root,'output/platform-web/v4/rendered-comparisons',body.searchId,comparisonId);mkdirSync(folder,{recursive:true});
const rows=[],physical=new Map();
for(const entry of round.entries){assert(/^rendered-web-[a-f0-9]{24}$/.test(entry.candidateId));let record=null,label,error=null;
    try{record=await rt.simulateCandidate(entry.static,{candidateId:entry.candidateId});label=derivePlatformLabel(record,{environmentHash:rt.environmentHash,profile:rt.profile,protocolHash:'rendered-web-development-v1'});}
    catch(e){error=e.message;label={status:'execution-error',captureLabel:null,classificationMask:false,timeRegressionMask:false,successfulEffectiveMotionTime_s:null,reason:error};}
    rows.push({candidateId:entry.candidateId,functionalEntities:entry.prediction.functionalEntities,layers:entry.prediction.actualLayers,label});
    writeFileSync(resolve(folder,entry.candidateId+'.json.gz'),gzipSync(JSON.stringify({candidateId:entry.candidateId,record,label,error})+'\n'));
    if(record&&label.status==='success')physical.set(entry.candidateId,recordView(record,label));
}
const best=bestMeasuredCandidate(rows),result={searchId:body.searchId,comparisonId,environmentHash:rt.environmentHash,modelId:round.modelId,geometryFamily:'rendered',rows,
    bestCandidateId:best?.candidateId??null,bestSuccessfulTime_s:best?.label.successfulEffectiveMotionTime_s??null,physicsRuns:rows.length,
    successfulCandidates:rows.filter(r=>r.label.status==='success').length,candidatePoolOnly:true,trainingEligible:false};
writeFileSync(resolve(folder,'comparison.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify({...result,bestPhysical:best?physical.get(best.candidateId):null}));
