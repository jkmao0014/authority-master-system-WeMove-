import {pose3dModel as previousModel} from './rendered-pose3d-model-v9.mjs';
export {MODEL_DIRECTORY} from './rendered-pose3d-model-v9.mjs';
export const MODEL_ID = 'rendered-kit16-fullpose-v1-score-core-search-v10';

export function pose3dModel() {
    const previous = previousModel();
    return {...previous, modelId: MODEL_ID, modelDisplayName: '三维逐步GNN · 朝向覆盖与评分候选保留',
        searchVersion: 'all-aligned-modes-score-core-search-v10',
        retentionVersion: 'four-score-size-core-plus-two-long-counts-v1',
        note: previous.note + '最终先保留4条按评分与块数选出的核心候选，再补充2种较长通行块数，兼顾中等长度方案。'};
}
