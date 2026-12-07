import {prefixHash as _originalPrefixHash,expandMultiPrefix,validateMultiPrefix} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';
import {rankIdealRoutes} from '../../assets/vendor/motion-design/IdealConstantSpeedObjective.js';
import {encodePrefix,inferGraph} from './p57-demo-inference.mjs';
// P66 mechanical derivative: immutable prefix objects, synchronous per-search cache.
let _fingerprints=new WeakMap(),_hits=0,_misses=0;
function prefixHash(value){
  if(value!==null&&typeof value==='object'){
    if(_fingerprints.has(value)){_hits++;return _fingerprints.get(value);}
    const result=_originalPrefixHash(value);_misses++;_fingerprints.set(value,result);return result;
  }
  _misses++;return _originalPrefixHash(value);
}
export function fingerprintCacheStats(){return {hits:_hits,misses:_misses};}
const shape=nodes=>JSON.stringify(nodes.map(n=>[n.col-nodes[0].col,n.row-nodes[0].row,n.layer-nodes[0].layer]));
export function selectHybridBeam(sorted){
  const selected=sorted.slice(0,12),chosen=new Set(selected.map(p=>prefixHash(p.nodes))),shapes=new Set(selected.map(p=>shape(p.nodes)));
  const remaining=sorted.filter(p=>!chosen.has(prefixHash(p.nodes))).sort((a,b)=>prefixHash(a.nodes).localeCompare(prefixHash(b.nodes)));
  const exploration=[];
  for(const p of remaining){if(exploration.length===4)break;const k=shape(p.nodes);if(!shapes.has(k)){exploration.push(p);shapes.add(k);chosen.add(prefixHash(p.nodes));}}
  for(const p of remaining){if(exploration.length===4)break;const k=prefixHash(p.nodes);if(!chosen.has(k)){exploration.push(p);chosen.add(k);}}
  return {selected:[...selected,...exploration],gnnKept:selected.length,explorationKept:exploration.length};
}
export function searchHybrid(config,bundle){
  _fingerprints=new WeakMap();_hits=0;_misses=0;
  if(config.beamWidth!==16)throw Error('P62 fixed beam width 16');
  const {task,startMode,budget}=config;let charged=0,inferenceCount=0,budgetHit=false;
  const score=nodes=>{inferenceCount++;return inferGraph(encodePrefix(task,nodes),bundle);};
  const root=[createFreeDurationPlacement(task.startModelName,startMode,task.startCell,0)];validateMultiPrefix(task,root);
  const initial=score(root);let frontier=[{nodes:root,score:initial,history:[{depth:1,...initial}]}];const routes=[],layers=[];
  for(let depth=2;depth<=task.routeLength&&frontier.length;depth++){
    const next=[];
    for(const parent of frontier){
      const children=expandMultiPrefix(task,parent.nodes,()=>{if(charged>=budget){budgetHit=true;return false;}charged++;return true;});
      for(const nodes of children){validateMultiPrefix(task,nodes);
        if(nodes.at(-1).modelName==='MK.glb'){
          const path=buildIdealTrackPath({functionalSequence:nodes});if(path.status!=='available'||path.failures.length)throw Error('invalid completed centerline');
          routes.push({candidateId:'p57-route-'+prefixHash(nodes.map(n=>[n.modelName,n.mode.id,n.col,n.row,n.layer])).slice(0,24),
            nodes:nodes.map(n=>({modelName:n.modelName,modeId:n.mode.id,col:n.col,row:n.row,layer:n.layer,rotation:n.rotation})),
            centerlineLength:path.totalLengthCells,prefixProbability:parent.score.probability,scoreHistory:parent.history,searchMethod:'hybrid12-4',
            geometryStatus:'geometry-verified',rapierStatus:'not-run',realityStatus:'not-tested',idealPathStatus:'not-run',formalTrainingEligible:false});
        }else{const prediction=score(nodes);next.push({nodes,score:prediction,history:[...parent.history,{depth,...prediction}]});}
      }
      if(budgetHit)break;
    }
    next.sort((a,b)=>b.score.logit-a.score.logit||prefixHash(a.nodes).localeCompare(prefixHash(b.nodes)));
    const selected=selectHybridBeam(next);frontier=selected.selected;
    layers.push({depth,generated:next.length,kept:frontier.length,gnnKept:selected.gnnKept,explorationKept:selected.explorationKept,
      keptFingerprints:frontier.map(p=>prefixHash(p.nodes))});if(budgetHit)break;
  }
  const unique=[...new Map(routes.map(r=>[r.candidateId,r])).values()],ranked=rankIdealRoutes(unique,config.idealSpeed,config.rankingMode);
  return {routes:ranked.slice(0,12),completeCount:unique.length,layers,inferenceCount,charged,budget,searchMethod:'hybrid12-4',
    budgetStatus:budgetHit?'search-budget-exceeded':unique.length?'complete-candidates-found':'beam-exhausted-no-route',
    durationSummary:ranked.length?{max:Math.max(...ranked.map(r=>r.idealDurationSeconds)),min:Math.min(...ranked.map(r=>r.idealDurationSeconds))}:null,
    formalTrainingEligible:false};
}
