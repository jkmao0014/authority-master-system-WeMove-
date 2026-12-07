import {randomUUID} from 'node:crypto';
import {protectedSearch,VERSION,RULE} from './p92-protected-diversity.mjs';
import {validateInventoryAuto} from './p88-inventory-auto.mjs';
import {PREFIX_MODELS} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {IDEAL_DURATION_VERSION} from '../../assets/vendor/motion-design/IdealConstantSpeedObjective.js';

export async function protectedAutoWeb(body,signal){
 if(body?.lengthMode!=='inventory-auto'||body.autoPolicy!=='protected-diversity')throw Error('保护式普通搜索仅用于库存自动长度，必须明确选择protected-diversity');
 const config=validateInventoryAuto(body);if(signal?.aborted)throw Error('已取消');
 const start=performance.now(),run=protectedSearch(body,'protected-diversity',signal),searchId='p93-'+randomUUID();
 const routes=run.result.routes.map(route=>{
  const usedInventory=Object.fromEntries(PREFIX_MODELS.map(model=>[model,route.nodes.filter(n=>n.modelName===model).length]));
  return {...route,searchId,searchPolicy:'protected-diversity',searchVersion:VERSION,objectiveVersion:IDEAL_DURATION_VERSION,idealSpeedCellsPerSecond:config.idealSpeed,
   usedInventory,remainingInventory:Object.fromEntries(PREFIX_MODELS.map(model=>[model,config.task.inventory[model]-usedInventory[model]])),
   scoreHistory:[],prefixProbability:null,geometryStatus:'geometry-verified',idealPathStatus:'not-run',rapierStatus:'not-run',realityStatus:'not-tested',formalTrainingEligible:false};
 });
 const durations=routes.map(r=>r.idealDurationSeconds),result={...run.result,routes,inferenceCount:0,budget:config.budget,bestUsedBlocks:routes[0]?.nodes.length??null,
  layers:run.result.layers.map((layer,i)=>({...layer,branchPolicy:'protected-diversity',ordinarySlots:Math.min(layer.kept,layer.widthCap<=RULE.smallWidthMax?layer.widthCap:Math.ceil(layer.widthCap*RULE.protectedFraction)),keptSpatialShapes:run.trace[i].keptShapes})),
  objective:{version:IDEAL_DURATION_VERSION,speedCellsPerSecond:config.idealSpeed,rankingMode:'ideal-duration',scope:'best-found-within-protected-auto-budget'},
  durationSummary:routes.length?{min:Math.min(...durations),max:Math.max(...durations),allEqual:Math.max(...durations)-Math.min(...durations)<1e-9,scope:'returned-top-k'}:null,
  rankingMeaning:'当前共享预算内最佳已发现候选；小束宽保留普通顺序，大束宽保护一半普通方案后探索不同空间路径。不保证全局最优或任意库存不退步。',formalTrainingEligible:false};
 return {version:'p93-protected-auto-web-v1',searchId,searchMethod:'plain',methodName:'库存自动长度／保护式普通搜索',searchPolicy:{id:'protected-diversity',version:VERSION,rule:RULE},
  input:body,task:config.task,result,model:null,gnnUsed:false,milliseconds:performance.now()-start,formalTrainingEligible:false,
  capacity:{requestedMax:config.requestedMax,effectiveMax:config.maxLength,usableStock:config.usableStock,inventoryTotal:Object.values(config.task.inventory).reduce((a,b)=>a+b,0)},
  warning:'保护式普通搜索开发版：单层静态、每型号最多100块、本轮最多50块。GNN未调用；理想恒速动画不代表Rapier或现实成功。低预算可能仅找到短路线；新策略不保证比所有其他策略更好。'};
}
