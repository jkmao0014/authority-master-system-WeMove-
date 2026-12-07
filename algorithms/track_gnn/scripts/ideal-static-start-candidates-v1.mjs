import {prefixModes,validateMultiPrefix,multiPrefixStateId} from '../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../assets/vendor/motion-design/IdealTrackPath.js';
import {createExpansionCache} from './lib/ideal-search-cache-v2.mjs';
import {performance} from 'node:perf_hooks';
const simple=nodes=>nodes.map(n=>({modelName:n.modelName,modeId:n.mode.id,col:n.col,row:n.row,layer:n.layer,rotation:n.rotation,inputDirection:n.mode.inputTravelDir,outputDirection:n.mode.outputDir,entryHeight:n.mode.geometryPorts.input.point.y,exitHeight:n.mode.geometryPorts.output?.point.y??null}));
const length=seq=>buildIdealTrackPath({functionalSequence:seq}).totalLengthCells;
export async function searchStaticStartCandidates(task,method,budget){
 if(!['geometry','rule3'].includes(method))throw Error('unsupported-rule-method');
 const cache=createExpansionCache(task,budget),complete=[];let featureMs=0,inferenceIpcMs=0,evaluated=0,fallbackCandidates=0;
 function live(seq,left){if(seq.at(-1).modelName==='MK.glb'||left===0)return true;const children=cache.expand(seq,'aux');if(children===null)return null;for(const c of children){const v=live(c,left-1);if(v===true)return true;if(v===null)return null;}return false;}
 const model=task.startModelName??'2.glb';
 if(model==='MK.glb'||!prefixModes[model])throw Error('unsupported-start-model');
 const mode=task.startModeId?prefixModes[model].find(m=>m.id===task.startModeId):prefixModes[model].find(m=>m.outputDir===(task.startOutputDirection??0));
 if(!mode)throw Error('unsupported-start-mode');
 const first=createFreeDurationPlacement(model,mode,task.startCell,0);validateMultiPrefix(task,[first]);
 let beam=[[first]];const begun=performance.now();
 for(let depth=1;depth<task.routeLength&&beam.length&&!cache.stats.mainBudgetHit;depth++){
  const candidates=[];for(const seq of beam){const children=cache.expand(seq);if(children===null)break;for(const c of children){if(c.at(-1).modelName==='MK.glb'){validateMultiPrefix(task,c);complete.push(c);}else candidates.push(c);}}
  if(cache.stats.mainBudgetHit||!candidates.length)break;
  const ranked=candidates.map(seq=>({seq,id:multiPrefixStateId(task,seq),geometry:length(seq),scored:false,score:null})).sort((a,b)=>b.geometry-a.geometry||a.id.localeCompare(b.id));
  if(method==='rule3')for(const r of ranked.slice(0,16)){const v=live(r.seq,3);if(v!==null){r.scored=true;r.score=v===false?-1e9:r.geometry;evaluated++;}}
  if(method!=='geometry')fallbackCandidates+=ranked.filter(r=>!r.scored).length;
  // Proven finite-horizon dead ends sort last, unknown/unscored remain available.
  ranked.sort((a,b)=>{const priority=r=>r.scored?(r.score===-1e9?-1:1):0;return priority(b)-priority(a)||(a.scored&&b.scored?b.score-a.score:0)||b.geometry-a.geometry||a.id.localeCompare(b.id);});beam=selectDiverse(ranked,8).map(r=>r.seq);
 }
 complete.sort((a,b)=>length(b)-length(a)||multiPrefixStateId(task,a).localeCompare(multiPrefixStateId(task,b)));
 return {routes:complete.map(seq=>({nodes:simple(seq),centerlineLength:length(seq)})),taskId:task.taskId,method,budget,...cache.stats,evaluated,fallbackCandidates,completeCount:complete.length,bestLength:complete.length?length(complete[0]):null,bestRoute:complete.length?simple(complete[0]):null,status:complete.length?'complete-found':cache.stats.mainBudgetHit?'budget-exceeded':'no-completion-found',totalMs:performance.now()-begun,featureMs,inferenceIpcMs,formalTrainingEligible:false};
}
export function selectDiverse(ranked,width=8){
 const chosen=ranked.slice(0,Math.min(4,width)),ids=new Set(chosen.map(r=>r.id));
 const key=r=>{const n=r.seq.at(-1);return [n.col,n.row,n.layer,n.mode.outputDir].join(':');};
 const groups=new Set(chosen.map(key));
 for(const r of ranked){if(chosen.length>=width)break;if(ids.has(r.id)||groups.has(key(r))||r.score===-1e9)continue;chosen.push(r);ids.add(r.id);groups.add(key(r));}
 for(const r of ranked){if(chosen.length>=width)break;if(!ids.has(r.id)){chosen.push(r);ids.add(r.id);}}
 return chosen;
}
