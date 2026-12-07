import {randomUUID} from 'node:crypto';
import {prefixModes,PREFIX_MODELS,prefixHash,expandMultiPrefix,validateMultiPrefix} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {createFreeDurationPlacement} from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import {buildIdealTrackPath} from '../../assets/vendor/motion-design/IdealTrackPath.js';
import {validateIdealSpeed,IDEAL_DURATION_VERSION} from '../../assets/vendor/motion-design/IdealConstantSpeedObjective.js';
const integer=(v,min,max,name)=>{if(!Number.isInteger(v)||v<min||v>max)throw Error(`${name}须为${min}～${max}整数`);return v;};
const modeLength=new Map();
for(const model of PREFIX_MODELS)for(const mode of prefixModes[model]){
 const p=buildIdealTrackPath({functionalSequence:[createFreeDurationPlacement(model,mode,{col:0,row:0,layer:0},0)]});
 if(p.segments.length!==1||p.failures.some(f=>f.reason!=='unique-terminal-mk-required'))throw Error('static-centerline-unavailable');modeLength.set(mode.id,p.segments[0].lengthCells);
}
const maxParentCost=Math.max(...[0,1,2,3].map(dir=>PREFIX_MODELS.reduce((s,m)=>s+prefixModes[m].filter(mode=>mode.inputTravelDir===dir).length,0)));
export function validateInventoryAuto(body){
 if(body?.searchMethod!=='plain')throw Error('库存自动长度第一版仅支持普通搜索；GNN未验证超过12块，不能自动替换模型或方法');
 if(body.rankingMode!==undefined&&body.rankingMode!=='ideal-duration')throw Error('库存自动长度仅按理想时长排序，不支持GNN排序');
 if(!body.inventory||Object.keys(body.inventory).some(k=>!PREFIX_MODELS.includes(k)))throw Error('仅支持2～10.glb和MK已验证静态能力');
 const inventory=Object.fromEntries(PREFIX_MODELS.map(m=>[m,integer(body.inventory[m]??0,0,100,m+'库存')]));
 const startModelName=body.startModelName??'2.glb',modes=prefixModes[startModelName];
 if(!modes||startModelName==='MK.glb'||inventory[startModelName]<1||inventory['MK.glb']<1)throw Error('起始型号和MK库存至少1块');
 const startMode=body.startModeId===undefined?modes.find(m=>m.outputDir===0):modes.find(m=>m.id===body.startModeId);if(!startMode)throw Error('起始模式未验证');
 const workspace={gridCols:integer(body.cols,3,14,'列'),gridRows:integer(body.rows,3,14,'行'),minLayer:0,maxLayer:2};
 const minLength=integer(body.minLength??2,2,50,'最少功能块数（含MK）'),requestedMax=integer(body.maxLength??50,2,50,'搜索最大块数（含MK）');
 if(minLength>requestedMax)throw Error('最少块数不得超过搜索最大块数');
 const usableStock=PREFIX_MODELS.slice(0,-1).reduce((s,m)=>s+inventory[m],1),maxLength=Math.min(requestedMax,usableStock,workspace.gridCols*workspace.gridRows);
 if(maxLength<minLength)throw Error('库存或单层空间容量不足最少块数要求');
 const task={inventory,workspace,routeLength:maxLength,startModelName,startModeId:startMode.id,startCell:{col:1,row:1,layer:0},lengthMode:'inventory-auto'};
 task.taskId='p88-auto-'+prefixHash({task,minLength,requestedMax}).slice(0,20);
 return {task,startMode,minLength,maxLength,requestedMax,usableStock,budget:integer(body.budget,40,100000,'总扩展预算'),beamWidth:integer(body.beamWidth,1,24,'最大束宽'),idealSpeed:validateIdealSpeed(body.idealSpeed??1)};
}
export function searchInventoryAuto(config,signal){
 const {task,startMode,minLength,maxLength,budget,beamWidth,idealSpeed}=config;let charged=0,budgetHit=false,completeCount=0;
 const charge=()=>{if(signal?.aborted)throw Error('已取消');if(charged>=budget){budgetHit=true;return false;}charged++;return true;};
 const root=[createFreeDurationPlacement(task.startModelName,startMode,task.startCell,0)];validateMultiPrefix(task,root);
 let frontier=[{nodes:root,length:modeLength.get(startMode.id)}];const routes=new Map(),layers=[];
 for(let depth=1;depth<maxLength&&frontier.length;depth++){
  const next=[];let completed=0;
  for(const parent of frontier){
   if(signal?.aborted)throw Error('已取消');
   if(depth+1>=minLength){
    const routeTask={...task,routeLength:depth+1,taskId:task.taskId+'-n'+(depth+1)};
    for(const nodes of expandMultiPrefix(routeTask,parent.nodes,charge)){
     validateMultiPrefix(routeTask,nodes);const path=buildIdealTrackPath({functionalSequence:nodes});if(path.status!=='available')throw Error('完整路线中心线非法');
     const plain=nodes.map(n=>({modelName:n.modelName,modeId:n.mode.id,col:n.col,row:n.row,layer:n.layer,rotation:n.rotation})),candidateId='p88-route-'+prefixHash({taskId:task.taskId,nodes:plain}).slice(0,24);
     const usedInventory=Object.fromEntries(PREFIX_MODELS.map(m=>[m,nodes.filter(n=>n.modelName===m).length]));
     if(!routes.has(candidateId)){
      completeCount++;completed++;
      routes.set(candidateId,{candidateId,routeTask,nodes:plain,centerlineLength:path.totalLengthCells,idealDurationSeconds:path.totalLengthCells/idealSpeed,idealSpeedCellsPerSecond:idealSpeed,objectiveVersion:IDEAL_DURATION_VERSION,prefixProbability:null,scoreHistory:[],usedInventory,remainingInventory:Object.fromEntries(PREFIX_MODELS.map(m=>[m,task.inventory[m]-usedInventory[m]])),geometryStatus:'geometry-verified',idealPathStatus:'not-run',rapierStatus:'not-run',realityStatus:'not-tested',formalTrainingEligible:false});
     }
    }
   }
   if(budgetHit)break;
   if(depth+1<maxLength)for(const nodes of expandMultiPrefix(task,parent.nodes,charge))next.push({nodes,length:parent.length+modeLength.get(nodes.at(-1).mode.id)});
   if(budgetHit)break;
  }
  // Known prefix length is a transparent greedy proxy, not a GNN prediction or upper bound.
  for(const n of next)n.key=prefixHash(n.nodes);
  next.sort((a,b)=>b.length-a.length||a.key.localeCompare(b.key));
  const remainingLayers=maxLength-depth-1,widthCap=remainingLayers?Math.max(1,Math.min(beamWidth,Math.floor((budget-charged)/(remainingLayers*maxParentCost)))):beamWidth;
  layers.push({depth:depth+1,generated:next.length,kept:Math.min(widthCap,next.length),completed,charged,widthCap});
  frontier=next.slice(0,widthCap);if(budgetHit)break;
 }
 const ranked=[...routes.values()].sort((a,b)=>b.idealDurationSeconds-a.idealDurationSeconds||a.candidateId.localeCompare(b.candidateId)),visible=ranked.slice(0,12);
 return {routes:visible,completeCount,inferenceCount:0,charged,budget,budgetStatus:budgetHit?'search-budget-exceeded':ranked.length?'complete-candidates-found':'beam-exhausted-no-route',layers,
  testedLengths:[...new Set(ranked.map(r=>r.nodes.length))].sort((a,b)=>a-b),bestUsedBlocks:ranked[0]?.nodes.length??null,
  objective:{version:IDEAL_DURATION_VERSION,speedCellsPerSecond:idealSpeed,rankingMode:'ideal-duration',scope:'best-found-within-inventory-auto-budget'},
  durationSummary:ranked.length?{min:ranked.at(-1).idealDurationSeconds,max:ranked[0].idealDurationSeconds,allEqual:Math.abs(ranked[0].idealDurationSeconds-ranked.at(-1).idealDurationSeconds)<1e-9}:null,
  rankingMeaning:'自动尝试不同块数，按已找到完整路线的理想时长排序；库存不要求用完，不保证全局最优。',formalTrainingEligible:false};
}
export async function inventoryAutoWeb(body,signal){
 const config=validateInventoryAuto(body);if(signal?.aborted)throw Error('已取消');
 const start=performance.now(),result=searchInventoryAuto(config,signal),searchId='p88-'+randomUUID();for(const r of result.routes)r.searchId=searchId;
 return {version:'p88-inventory-auto-v1',searchId,searchMethod:'plain',methodName:'库存自动长度／普通搜索',input:body,task:config.task,result,model:null,gnnUsed:false,milliseconds:performance.now()-start,formalTrainingEligible:false,
  capacity:{requestedMax:config.requestedMax,effectiveMax:config.maxLength,usableStock:config.usableStock,inventoryTotal:Object.values(config.task.inventory).reduce((s,n)=>s+n,0)},
  warning:'单层静态开发版：每型号最多100块、本轮最多50块；GNN不参与自动长度模式。起点固定，终点自动选择。理想时长不是物理时间，尚不支持跨层或全部库存必用。'};
}
