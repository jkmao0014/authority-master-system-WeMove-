import {pose3dModel as checkpointModel} from './rendered-pose3d-model-v1.mjs';
import {POLICY_VERSION} from './rendered-gravity-channel-policy-v1.mjs';

export {pose3dScorer,MODEL_DIRECTORY} from './rendered-pose3d-model-v1.mjs';
export const MODEL_ID='rendered-kit16-fullpose-v1-placed-receiver-search-v5';

export function pose3dModel(){
 const checkpoint=checkpointModel();
 return {...checkpoint,modelId:MODEL_ID,checkpointModelId:checkpoint.modelId,
  modelDisplayName:'三维逐步GNN · 显式下层通道',generatorPolicy:POLICY_VERSION,
  weightsRetrainedThisRevision:false,
  note:'逐步GNN使用原三模型权重和原动作搜索。闭合路线时核对末块出口，并显式记录已经放置的下层接收积木通道。原有直槽中部入口接法已补充，实体按套装库存计数；候选需要物理仿真确认。'};
}
