import {pose3dModel as checkpointModel} from './rendered-pose3d-model-v1.mjs';
import {POLICY_VERSION} from './rendered-gravity-channel-policy-v1.mjs';

export {pose3dScorer,MODEL_DIRECTORY} from './rendered-pose3d-model-v1.mjs';
export const MODEL_ID='rendered-kit16-fullpose-v1-gravity-search-v2';

export function pose3dModel(){
 const checkpoint=checkpointModel();
 return {...checkpoint,modelId:MODEL_ID,checkpointModelId:checkpoint.modelId,
  modelDisplayName:'三维逐步GNN · 重力与接缝筛选',generatorPolicy:POLICY_VERSION,
  weightsRetrainedThisRevision:false,
  note:'逐步GNN搜索使用原三模型权重。水平开放槽按朝上承球筛选，接缝增加0.25毫米球心偏移窗口检查。静态筛选较保守，仍需物理仿真确认；候选覆盖有限，尚无全局最长保证。'};
}
