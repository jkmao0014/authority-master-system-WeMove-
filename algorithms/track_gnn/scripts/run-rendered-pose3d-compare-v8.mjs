import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {randomUUID} from 'node:crypto';
import {gzipSync} from 'node:zlib';
import {loadWebRound,recordView} from './lib/platform-web-v3.mjs';
import {simulatePose3dCandidate} from './lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from './lib/rendered-exact-query-cache-v1.mjs';
import {MODEL_ID} from './lib/rendered-pose3d-model-v8.mjs';
import {MODEL_ID as ALL_ACTIONS_MODEL_ID} from './lib/rendered-pose3d-model-v12.mjs';
import {bestMeasuredCandidate} from './lib/physical-candidate-choice-v1.mjs';
import {PROJECT_ROOT as root} from './lib/platform-simulation.mjs';
let text='';for await(const b of process.stdin)text+=b;const body=JSON.parse(text);assert.deepEqual(Object.keys(body),['searchId']);
const round=loadWebRound(body.searchId);assert([MODEL_ID,ALL_ACTIONS_MODEL_ID].includes(round.modelId));assert(round.entries.length<=24);
const version=round.modelId===ALL_ACTIONS_MODEL_ID?'v15':'v14';
installExactQueryCache();const comparisonId=randomUUID(),directory='output/platform-web/'+version+'/comparisons/'+round.searchId+'/'+comparisonId;
mkdirSync(resolve(root,directory),{recursive:true});const rows=[],views=new Map();
for(const entry of round.entries){let value,error=null;try{value=await simulatePose3dCandidate(entry);}catch(e){error=e.stack;value={label:{status:'execution-error',reason:e.message,timeRegressionMask:false,successfulEffectiveMotionTime_s:null}};}
 writeFileSync(resolve(root,directory,entry.candidateId+'.json.gz'),gzipSync(JSON.stringify({...value,error})),{flag:'wx'});
 rows.push({candidateId:entry.candidateId,totalEntities:entry.prediction.totalEntities,functionalEntities:entry.prediction.functionalEntities,
  supportEntities:entry.prediction.supportEntities,layers:entry.prediction.actualLayers,label:value.label,quality:value.quality??null,productionParity:value.productionParity??null});
 if(value.label.status==='success')views.set(entry.candidateId,recordView(value.record,value.label));
 process.stderr.write(JSON.stringify({candidateId:entry.candidateId,status:value.label.status})+'\n');
}
const best=bestMeasuredCandidate(rows),result={searchId:round.searchId,comparisonId,modelId:round.modelId,environmentHash:round.environmentHash,
 completionVersion:round.completionVersion,rows,bestCandidateId:best?.candidateId??null,bestSuccessfulTime_s:best?.label.successfulEffectiveMotionTime_s??null,
 successfulCandidates:rows.filter(r=>r.label.status==='success').length,physicsRuns:rows.length,candidatePoolOnly:true,singleProfileOnly:true,trainingEligible:false};
writeFileSync(resolve(root,directory,'comparison.json'),JSON.stringify(result,null,2),{flag:'wx'});
process.stdout.write(JSON.stringify({...result,bestPhysical:best?views.get(best.candidateId):null}));
