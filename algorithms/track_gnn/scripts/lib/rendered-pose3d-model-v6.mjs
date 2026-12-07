import {pose3dModel as checkpointModel} from './rendered-pose3d-model-v1.mjs';
import {POLICY_VERSION} from './rendered-gravity-channel-policy-v1.mjs';

export {pose3dScorer,MODEL_DIRECTORY} from './rendered-pose3d-model-v1.mjs';
export const MODEL_ID='rendered-kit16-fullpose-v1-continuation-search-v6';

export function pose3dModel(){
 const checkpoint=checkpointModel();
 return {...checkpoint,modelId:MODEL_ID,checkpointModelId:checkpoint.modelId,
  modelDisplayName:'三维逐步GNN · 长轨道继续搜索',generatorPolicy:POLICY_VERSION,
  weightsRetrainedThisRevision:false,maximumCandidatesPerLayer:6,continuationThreshold:64,
  note:'逐步GNN沿用当前权重。预算超过64时，在原搜索结果上继续展开存活分支，并额外保留长路线候选，每层最多6条。实体与支撑按16块库存计数。候选需要仿真比较，实际完成运动时间决定本轮最长方案。'};
}
