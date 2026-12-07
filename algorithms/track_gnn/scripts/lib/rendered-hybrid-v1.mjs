// Experimental .85 hybrid: v2 frontier, v3 value proxy for completion retention.
// It never reads measured labels, training rows or simulation records.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {rebuildSearchPool} from './rendered-planning-trace-v1.mjs';
import {selectScoredCompletions,designRenderedCoverage} from './rendered-search-v3.mjs';
import {materializeRendered} from './rendered-search-v1.mjs';
import {renderedRegistry} from './rendered-catalog-v1.mjs';
export async function rerankRenderedSearch(saved,rt,{resolveScore,retentionModelId}){
 const pool=rebuildSearchPool(saved,rt,renderedRegistry()),needed=new Set([...pool.complete.values()].map(c=>c.parentKey)),values=new Map(),requests=[];
 for(const frame of saved.trials[0].trace){if(!frame.request.parents.some(p=>p.actions.some(a=>needed.has(a.key))))continue;
  const requestHash=sha(stable(frame.request)),value=await resolveScore(frame.request,requestHash);assert.equal(value.reply.modelId,retentionModelId);assert.deepEqual(value.request,frame.request);assert.equal(value.reply.scores.length,frame.request.parents.length);requests.push({requestHash,frameId:value.id});
  for(const[i,p]of frame.request.parents.entries()){assert.equal(value.reply.scores[i].length,p.actions.length);for(const[j,a]of p.actions.entries())if(needed.has(a.key)){assert(Number.isFinite(value.reply.scores[i][j]));values.set(a.key,value.reply.scores[i][j]);}}
 }
 const complete=new Map([...pool.complete].map(([k,c])=>{if(c.score===null)return[k,c];assert(values.has(c.parentKey));return[k,{...c,score:values.get(c.parentKey)}];})),selected=selectScoredCompletions(complete,saved.task.input.seed),entries=selected.map(([key,c])=>({key,score:c.score,static:materializeRendered(c.state,pool.task,rt)}));
 return{entries,requests,completeCount:complete.size,retention:[...complete].map(([key,c])=>({key,score:c.score,parentKey:c.parentKey,entityCount:new Set(c.state.nodes.map(n=>n.entity.instanceId)).size,selected:selected.some(([k])=>k===key)}))};
}
export async function designHybridRendered(raw,rt,{searchFactory,retentionFactory,searchModelId,retentionModelId}){
 let search,retention;const started=performance.now();try{
  search=await searchFactory();retention=await retentionFactory();const loaded=performance.now(),design=await designRenderedCoverage(raw,rt,{modelId:searchModelId,actionPolicy:'all',retentionPolicy:'scored-length',scoreFactory:async()=>({score:r=>search.score(r),close:async()=>{}})}),searched=performance.now(),frames=[];
  const result=await rerankRenderedSearch({task:{input:raw},entries:design.entries,trials:design.trials},rt,{retentionModelId,resolveScore:async(request,requestHash)=>{const value={id:frames.length,requestHash,request,reply:await retention.score(request)};frames.push(value);return value;}});
  return{...result,sourceDesign:design,crossFrames:frames,searchModelId,retentionModelId,experimental:true,physicsRuns:0,allRoutesEnumerated:false,timing:{loadingSeconds:(loaded-started)/1000,searchSeconds:(searched-loaded)/1000,retentionSeconds:(performance.now()-searched)/1000,totalSeconds:(performance.now()-started)/1000}};
 }finally{if(search)await search.close();if(retention)await retention.close();}
}
