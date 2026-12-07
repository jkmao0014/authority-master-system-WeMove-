import {pose3dModel as previousModel} from './rendered-pose3d-model-v8.mjs';
import {VERSION, POLICY} from './rendered-coverage-search-policy-v1.mjs';

export {MODEL_DIRECTORY} from './rendered-pose3d-model-v8.mjs';
export const MODEL_ID = 'rendered-kit16-fullpose-v1-coverage-search-v9';

export function pose3dModel() {
    return {...previousModel(), modelId: MODEL_ID,
        modelDisplayName: '三维逐步GNN · 朝向覆盖与分层深入搜索',
        searchVersion: 'all-aligned-modes-pose3d-search-v9', allocationVersion: VERSION, searchPolicy: POLICY,
        weightsRetrainedThisRevision: false,
        note: '对齐的积木朝向全部进入原几何检查。每个起点先展开一次，再按层轮流集中深入4次；从开始就按通行块数分组保留，每4次展开中有1次按GNN分数跨组探索。根布局、支撑组合和总展开预算仍有限，每层最多6条候选。支撑计入16块库存，最终按完整通过后的实测运动时间选轨。'};
}
