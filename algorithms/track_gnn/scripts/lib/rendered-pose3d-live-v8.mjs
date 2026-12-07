import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,appendFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {pose3dModel,MODEL_ID} from './rendered-pose3d-model-v8.mjs';
import {boundaryScorer as pose3dScorer} from './rendered-pose3d-boundary-scorer-v1.mjs';
import {searchPose3dWeb,validatePose3dInput} from './rendered-pose3d-web-search-v8.mjs';
import {installExactQueryCache} from './rendered-exact-query-cache-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {PROJECT_ROOT as root} from './platform-simulation.mjs';
import {pose3dEnvironment,COMPLETION_VERSION} from './rendered-pose3d-live-v1.mjs';
export {pose3dEnvironment,COMPLETION_VERSION};

export async function designPose3dLive(input,{directory,progress=()=>{},search=searchPose3dWeb,modelProvider=pose3dModel}){
 const validated=validatePose3dInput(input),cache=installExactQueryCache(),model=modelProvider(),env=pose3dEnvironment(),started=performance.now();
 if(directory)mkdirSync(resolve(root,directory),{recursive:true});
 const scorer=await pose3dScorer({onFrame:frame=>{if(directory)appendFileSync(resolve(root,directory,'scoring.jsonl'),JSON.stringify(frame)+'\n');},
  onErrorText:t=>{if(directory)appendFileSync(resolve(root,directory,'scorer-stderr.log'),t);}});
 let result;try{result=await search(input,{score:scorer.score,progress});}finally{scorer.close();}
 const entries=result.entries.map(c=>{
  assert(c.candidate.plan.entities.length<=16);for(const[m,n]of Object.entries(c.used))assert(n<=validated.nativeInventory[m]);
  const candidateId='pose3d-prefix-'+c.key.slice(0,24),scheme={...c.candidate.scheme,scheme_id:candidateId,name:'继续搜索GNN候选 · '+c.actualLayers+'层 · '+c.totalEntities+'块',
   description:'从套装库存和原始通道逐步搜索，支撑计入16块。候选尚需当前平台物理仿真复核。'};
  const catalog=renderedCatalog();catalog.WTrack.validate(scheme);assert(catalog.WTrack.simulationReady(scheme).ready);
  return{candidateId,environmentHash:env.environmentHash,static:{geometryFamily:'rendered-pose3d',plan:c.candidate.plan,scheme},
   prediction:{kind:'prefix-search',modelId:model.modelId,fullPose3d:true,fromEmptyScene:true,notCalibratedProbability:true,
    valueProxy:c.prediction.score,predictedMovingTime_s:c.prediction.movingTime_s,captureScore:c.prediction.probability,
    totalEntities:c.totalEntities,functionalEntities:c.functionalEntities,supportEntities:c.supportEntities,routeVisits:c.routeVisits,
    actualLayers:c.actualLayers,routeLayers:c.routeLayers,unused:c.unused,used:c.used,
    remainingInventory:Object.fromEntries(Object.entries(validated.nativeInventory).map(([m,n])=>[m,n-(c.used[m]??0)])),unknownModelTypes:[],validatedLayerScope:false}};
 });
 const value={geometryFamily:'rendered',modelId:model.modelId,completionVersion:COMPLETION_VERSION,environmentHash:env.environmentHash,entries,
  diagnostics:{...result.diagnostics,modelDisplayName:model.modelDisplayName,environment:env.environment,elapsed_s:(performance.now()-started)/1000,
   layerCounts:Object.fromEntries([1,2,3,4].map(l=>[l,entries.filter(e=>e.prediction.actualLayers===l).length])),
   rootTrials:result.trials.map(t=>({layers:t.layers,availableRootModes:t.availableRootModes,attempted:t.attempts.length,roots:t.roots.length,
    starts:t.roots.map(r=>({modeId:r.modeId,models:r.models,bodies:r.bodies}))})),exactQueryCache:cache.stats(),
   note:model.note}};
 if(directory){writeFileSync(resolve(root,directory,'search-evidence.json.gz'),gzipSync(JSON.stringify(result)),{flag:'wx'});
  writeFileSync(resolve(root,directory,'design.json'),JSON.stringify({...value,input},null,2)+'\n',{flag:'wx'});}
 return value;
}
