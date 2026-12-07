import {pose3dModel as previousModel} from './rendered-pose3d-model-v8.mjs';
export {MODEL_DIRECTORY} from './rendered-pose3d-model-v8.mjs';
export const MODEL_ID = 'rendered-kit16-fullpose-v1-all-actions-search-v12';

export function pose3dModel() {
    return {...previousModel(), modelId: MODEL_ID,
        modelDisplayName: '三维逐步GNN · 全量对齐动作评分',
        searchVersion: 'all-aligned-actions-pose3d-search-v12',
        preScoreModeTruncation: false, modesPerExpansion: null,
        weightsRetrainedThisRevision: false,
        note: '每步对全部端口对齐放法进行库存、净空、支撑和接缝检查，合法动作批量交给当前GNN评分。总展开预算、束宽、起点组合和支撑姿态仍有限制。自然下落接收动作尚待扩展，候选需物理仿真确认。'};
}
