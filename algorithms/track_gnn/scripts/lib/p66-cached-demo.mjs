import {readFile} from 'node:fs/promises';
import {createHash,randomUUID} from 'node:crypto';
import {prefixModes,PREFIX_MODELS,prefixHash as _originalPrefixHash,expandMultiPrefix,validateMultiPrefix} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';
import {encodePrefix,inferGraph} from './p57-demo-inference.mjs';
import {DEFAULT_IDEAL_SPEED,IDEAL_DURATION_VERSION,validateIdealSpeed,rankIdealRoutes} from '../../assets/vendor/motion-design/IdealConstantSpeedObjective.js';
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
const integer=(v,min,max,name)=>{if(!Number.isInteger(v)||v<min||v>max)throw Error(`${name}须为${min}～${max}整数`);return v;};
export function validateDemoInput(body){
  if(!body?.inventory||Object.keys(body.inventory).some(k=>!PREFIX_MODELS.includes(k)))throw Error('仅支持2～10和MK静态型号');
  const inventory=Object.fromEntries(PREFIX_MODELS.map(k=>[k,integer(body.inventory[k]??0,0,30,k)]));
  const startModelName=body.startModelName??'2.glb',modes=prefixModes[startModelName];
  if(startModelName==='MK.glb'||!modes||inventory[startModelName]<1||inventory['MK.glb']<1)throw Error('起点型号和MK库存至少1块');
  const startMode=modes.find(m=>m.id===body.startModeId)||(body.startModeId===undefined?modes.find(m=>m.outputDir===0):null);
  if(!startMode)throw Error('起点模式未验证');
  const workspace={gridCols:integer(body.cols,3,14,'列'),gridRows:integer(body.rows,3,14,'行'),minLayer:0,maxLayer:2};
  const routeLength=integer(body.target,3,12,'长度（包含MK）');
  if(PREFIX_MODELS.slice(0,-1).reduce((s,k)=>s+inventory[k],1)<routeLength)throw Error('库存不足目标长度');
  const task={inventory,workspace,routeLength,startModelName,startModeId:startMode.id,startCell:{col:1,row:1,layer:0}};
  task.taskId='p57-demo-'+prefixHash(task).slice(0,20);
  const rankingMode=body.rankingMode??'ideal-duration';
  if(!['ideal-duration','gnn-completion'].includes(rankingMode))throw Error('非法完整路线排序目标');
  return {task,startMode,idealSpeed:validateIdealSpeed(body.idealSpeed===undefined?DEFAULT_IDEAL_SPEED:body.idealSpeed),rankingMode,budget:integer(body.budget,40,10000,'预算'),beamWidth:integer(body.beamWidth,2,24,'束宽')};
}
export function searchDemo(config,bundle,signal){
  _fingerprints=new WeakMap();_hits=0;_misses=0;
  const {task,startMode,budget,beamWidth}=config;let charged=0,inferenceCount=0,budgetHit=false,mainExpansions=0,lookaheadExpansions=0;
  const method=config.comparisonMethod??'gnn';
  if(!['gnn','rule3','plain'].includes(method))throw Error('非法对照搜索方法');
  const charge=kind=>{if(charged>=budget){budgetHit=true;return false;}charged++;if(kind==='main')mainExpansions++;else lookaheadExpansions++;return true;};
  const viable=(nodes,depth)=>{
    if(nodes.at(-1).modelName==='MK.glb'||depth===0)return true;
    const children=expandMultiPrefix(task,nodes,()=>charge('lookahead'));
    if(budgetHit)return null;let unknown=false;
    for(const child of children){const v=viable(child,depth-1);if(v===true)return true;if(v===null)unknown=true;}
    return unknown?null:false;
  };
  const score=nodes=>{
    if(method==='gnn'){inferenceCount++;return inferGraph(encodePrefix(task,nodes),bundle);}
    if(method==='plain')return {logit:0,probability:null,ruleStatus:null};
    const v=viable(nodes,3);return {logit:v===null?.5:Number(v),probability:null,ruleStatus:v===null?'unknown-budget':v?'survives-three-steps':'three-step-dead-end'};
  };
  const root=[createFreeDurationPlacement(task.startModelName,startMode,task.startCell,0)];validateMultiPrefix(task,root);
  const first=score(root);let frontier=[{nodes:root,score:first,history:[{depth:1,...first}]}];const routes=[],layers=[];
  for(let depth=2;depth<=task.routeLength&&frontier.length;depth++){
    if(signal?.aborted)throw Error('已取消');const next=[];
    for(const parent of frontier){
      const children=expandMultiPrefix(task,parent.nodes,()=>charge('main'));
      for(const nodes of children){
        validateMultiPrefix(task,nodes);
        if(nodes.at(-1).modelName==='MK.glb'){
          const path=buildIdealTrackPath({functionalSequence:nodes});if(path.status!=='available'||path.failures.length)throw Error('完成路线中心线非法');
          routes.push({candidateId:'p57-route-'+prefixHash(nodes.map(n=>[n.modelName,n.mode.id,n.col,n.row,n.layer])).slice(0,24),
            nodes:nodes.map(n=>({modelName:n.modelName,modeId:n.mode.id,col:n.col,row:n.row,layer:n.layer,rotation:n.rotation})),
            centerlineLength:path.totalLengthCells,prefixProbability:parent.score.probability,scoreHistory:parent.history,searchMethod:method,
            geometryStatus:'geometry-verified',idealPathStatus:'not-run',rapierStatus:'not-run',realityStatus:'not-tested',formalTrainingEligible:false});
        }else{const prediction=score(nodes);next.push({nodes,score:prediction,history:[...parent.history,{depth,...prediction}]});}
      }
      if(budgetHit)break;
    }
    // Same beam/expander/tie break for all methods. Baselines never call the GNN.
    next.sort((a,b)=>b.score.logit-a.score.logit||prefixHash(a.nodes).localeCompare(prefixHash(b.nodes)));
    layers.push({depth,generated:next.length,kept:Math.min(next.length,beamWidth),completed:routes.length,
      decisions:next.slice(0,5).map((p,i)=>({rank:i+1,kept:i<beamWidth,sequence:p.nodes.map(n=>n.modelName).join('→'),...p.score}))});
    frontier=next.slice(0,beamWidth);if(budgetHit)break;
  }
  const unique=[...new Map(routes.map(r=>[r.candidateId,r])).values()];
  const ranked=rankIdealRoutes(unique,config.idealSpeed??DEFAULT_IDEAL_SPEED,config.rankingMode??'ideal-duration');
  return {routes:ranked.slice(0,12),completeCount:unique.length,layers,inferenceCount,charged,budget,searchMethod:method,mainExpansions,lookaheadExpansions,
    objective:{version:IDEAL_DURATION_VERSION,speedCellsPerSecond:config.idealSpeed??DEFAULT_IDEAL_SPEED,rankingMode:config.rankingMode??'ideal-duration',formula:'centerlineLengthCells / speedCellsPerSecond',scope:'best-found-within-GNN-beam-budget'},
    durationSummary:ranked.length?{min:Math.min(...ranked.map(r=>r.idealDurationSeconds)),max:Math.max(...ranked.map(r=>r.idealDurationSeconds)),allEqual:ranked.every(r=>Math.abs(r.idealDurationSeconds-ranked[0].idealDurationSeconds)<1e-9)}:null,
    budgetStatus:budgetHit?'search-budget-exceeded':unique.length?'complete-candidates-found':'beam-exhausted-no-route',
    formalTrainingEligible:false,rankingMeaning:(config.rankingMode??'ideal-duration')==='ideal-duration'?'完整路线按理想恒速时长降序；并列按GNN分数；仅当前搜索预算内最佳已发现候选':'原GNN可完成性排序（对照），不是时长优化'};
}
export async function searchDemoWeb(root,body,signal){
  const config=validateDemoInput(body),bytes=await readFile(`${root}/assets/data/motion-design/p57_gnn_demo_v1.json`),bundle=JSON.parse(bytes);
  const manifest=JSON.parse(await readFile(`${root}/assets/data/motion-design/p57_gnn_demo_manifest_v1.json`));
  if(createHash('sha256').update(bytes).digest('hex')!==manifest.bundleSHA256)throw Error('演示模型哈希不匹配');
  return {searchId:'p57-'+randomUUID(),input:body,task:config.task,result:searchDemo(config,bundle,signal),
    model:{variant:bundle.variant,bestEpoch:bundle.bestEpoch,checkpointSHA256:bundle.checkpointSHA256,bundleSHA256:manifest.bundleSHA256},
    warning:'开发模型，分数不是物理捕获概率。新输入可能偏离紧库存小空间训练分布，部分前缀长度未在训练中覆盖。理想导向不是Rapier或现实成功。',formalTrainingEligible:false};
}
