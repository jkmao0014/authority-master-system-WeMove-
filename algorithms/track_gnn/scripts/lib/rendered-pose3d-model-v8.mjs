import {pose3dModel as previousModel} from './rendered-pose3d-model-v7.mjs';

export {MODEL_DIRECTORY} from './rendered-pose3d-model-v7.mjs';
export const MODEL_ID = 'rendered-kit16-fullpose-v1-port-roundoff-search-v8';

export function pose3dModel() {
    const previous = previousModel();
    return {
        ...previous,
        modelId: MODEL_ID,
        modelDisplayName: '三维逐步GNN · 通行块数分组搜索',
        searchVersion: 'functional-count-diverse-pose3d-search-v8',
        beamMeaning: 'per distinct visited physical body count',
        continuationThreshold: 0,
        featurePortTolerance_mm: 0.00002,
        featurePortRoundoffAllowance_mm: 1e-12,
        weightsRetrainedThisRevision: false,
        note: '保留原搜索在64次预算内找到的候选，再将剩余展开预算用于按实际通行块数分组延长，每组使用所设束宽；同一实体重复通行只计一块。总展开次数受所设预算约束，各层共享延长机会，每层最多6条候选。支撑计入16块库存，最终按完整通过后的实测运动时间选轨。端口距离校验包含1e-12毫米的浮点舍入余量。'
    };
}
