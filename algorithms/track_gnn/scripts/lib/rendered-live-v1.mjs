// Online adapter for the audited v2-frontier/v3-retention combination.
// Frozen experiments, checkpoint pointers and the .75 legacy adapter stay intact.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {dataRuntime,BALL} from './rendered-v085-data-v1.mjs';
import {designRenderedCoverage} from './rendered-search-v3.mjs';
import {rerankRenderedSearch} from './rendered-hybrid-v1.mjs';
import {validateRenderedInput} from './rendered-search-v1.mjs';
import {offlineV085Scorer} from './rendered-v085-offline-scorer.mjs';
import {sha,stable,PROJECT_ROOT as root} from './platform-simulation.mjs';
export const LIVE_MODEL='rendered-kit16-hybrid-v2-search-v3-retention';
const read=f=>JSON.parse(readFileSync(resolve(root,f)));let checked,runtime,pair;
export function liveDeployment(){
 if(checked)return checked;
 const pointer=read('assets/data/rendered-kit16/v1/hybrid-v1.json'),b=readFileSync(resolve(root,pointer.directory,'summary.json')),a=readFileSync(resolve(root,pointer.directory,'audit.json')),p=read(pointer.directory+'/protocol.json');
 assert.equal(sha(b),pointer.summarySHA256);assert.equal(sha(a),pointer.auditSHA256);assert(JSON.parse(a).passed);assert.equal(p.version,'rendered-hybrid-four-seed-v1');
 for(const[f,h]of Object.entries({...p.sourcePins,...p.modelPins}))assert.equal(sha(readFileSync(resolve(root,f))),h,'Frozen hybrid dependency changed '+f);
 checked={modelId:LIVE_MODEL,modelDisplayName:'最新：第二轮逐步搜索＋第三轮候选评分',searchModelId:p.models.v2.version,retentionModelId:p.models.v3.version,
  models:p.models,evidence:pointer,weightsRetrained:true,transferOnly:false,unknownModelTypes:[],stockTotal:16,supportStock:1,flightEnabled:false,
  profile:{ball:BALL},validatedLayers:[1],developmentOnly:true,note:'12号已独立编码；单层96项开发验证，混合平均时长提高4.65%。多层尚未经本轮验证；候选仍需仿真，不能保证全局最长。'};return checked;
}
export function liveRuntime(){return runtime??=(async()=>{
 const data=await dataRuntime(),base=data.rt,rt={...base,environmentHash:data.environmentHash,environment:data.environment,profile:{...base.profile,ball:BALL}};
 rt.contextForCandidate=s=>{assert.equal(s.physics.initialSpeedCells,BALL.initial_speed_mps/.048);assert.equal(s.physics.friction,BALL.friction);const context=base.contextForCandidate(s),scheme={...context.scheme,ball:{...BALL}};base.WTrack.validate(scheme);return{...context,scheme,schemeHash:base.WCode.sha256(base.WCode.canonical(scheme)),environmentHash:data.environmentHash};};
 rt.simulateCandidate=async(s,{candidateId}={})=>{rt.contextForCandidate(s);const result=await data.simulate(s,candidateId);assert.deepEqual(result.static,s);return result.record;};return rt;
})();}
// Keep loaded checkpoints between serial requests. Cancellation drops the pair;
// the frozen scorer drains its current batch then exits, never reused after abort.
export async function closeLiveScorers(){const old=pair;pair=null;if(old){try{const xs=await old;await Promise.allSettled(Object.values(xs).map(x=>x.close()));}catch{}}}
async function useScorers(signal,run){
 const spec=liveDeployment();if(signal?.aborted)throw Error('搜索已取消');
 if(!pair)pair=(async()=>{const search=await offlineV085Scorer(spec.models.v2.directory,spec.models.v2);try{return{search,retention:await offlineV085Scorer(spec.models.v3.directory,spec.models.v3)};}catch(e){await search.close();throw e;}})();
 let abort;const cancelled=new Promise((_,reject)=>{abort=()=>{void closeLiveScorers();reject(Error('搜索已取消'));};signal?.addEventListener('abort',abort,{once:true});});
 try{return await Promise.race([(async()=>{const scorers=await pair;if(signal?.aborted)throw Error('搜索已取消');return run(scorers);})(),cancelled]);}
 catch(e){await closeLiveScorers();throw e;}finally{signal?.removeEventListener('abort',abort);}
}
export async function designLiveRendered(raw,rt,{signal}={}){
 const input=validateRenderedInput(raw);assert.equal(Object.values(input.inventory).reduce((n,x)=>n+x,0),16,'新版模型使用16块套装库存');assert.equal(input.inventory['1.glb'],1,'新版模型要求支撑库存为1块');
 const model=liveDeployment(),started=performance.now();return useScorers(signal,async scorers=>{
  const source=await designRenderedCoverage(raw,rt,{signal,modelId:model.searchModelId,actionPolicy:'all',retentionPolicy:'scored-length',scoreFactory:async()=>({score:q=>scorers.search.score(q),close:async()=>{}})}),searched=performance.now(),entries=[],trials=[],crossFrames=[];
  // Replay one layer's pool at a time: the frozen reconstruction requires one
  // trial, while the online caller can search several allowed layer counts.
  for(const trial of source.trials){if(signal?.aborted)throw Error('搜索已取消');const layerInput={...raw,minimumLayers:trial.layers,maxLayers:trial.layers},saved={task:{input:layerInput},trials:[trial],entries:source.entries.filter(e=>e.static.workspace.layers===trial.layers)};
   const ranked=await rerankRenderedSearch(saved,rt,{retentionModelId:model.retentionModelId,resolveScore:async(request,requestHash)=>{if(signal?.aborted)throw Error('搜索已取消');const f={id:crossFrames.length,requestHash,request,reply:await scorers.retention.score(request)};crossFrames.push(f);return f;}});
   for(const e of ranked.entries){const candidateId='rendered-web-'+sha(stable(e.static)).slice(0,24);entries.push({candidateId,environmentHash:rt.environmentHash,static:e.static,prediction:{kind:'prefix-search',modelId:LIVE_MODEL,searchModelId:model.searchModelId,retentionModelId:model.retentionModelId,valueProxy:e.score,valueProxyKind:'last-nonterminal-action-value-proxy',notCalibratedProbability:true,geometryFamily:'rendered',functionalEntities:e.static.entities.filter(e=>e.modelName!=='1.glb').length,actualLayers:new Set(e.static.entities.map(e=>e.layer)).size,unknownModelTypes:[],transferOnly:false,validatedLayerScope:trial.layers===1}});}
   trials.push({...trial,hybridRetention:ranked.retention});
  }
  return{entries,trials,modelId:LIVE_MODEL,environmentHash:rt.environmentHash,diagnostics:{...source.diagnostics,version:'rendered-live-hybrid-v1',geometryFamily:'rendered',searchModelId:model.searchModelId,retentionModelId:model.retentionModelId,auxiliaryExpansions:0,weightsRetrained:true,transferOnly:false,unknownModelTypes:[],validatedLayers:[1],outsideValidatedLayerScope:input.maxLayers>1,
   layerCounts:Object.fromEntries([1,2,3,4].map(n=>[n,entries.filter(e=>e.prediction.actualLayers===n).length])),extraScoredActions:crossFrames.reduce((n,f)=>n+f.reply.decisions,0),extraScoreRequests:crossFrames.length,
   timing:{searchAndLoadSeconds:(searched-started)/1000,retentionSeconds:(performance.now()-searched)/1000,totalSeconds:(performance.now()-started)/1000},note:model.note},crossFrames};
 });
}
