import {pose3dModel as previousModel} from './rendered-pose3d-model-v10.mjs';
import {VERSION as GENERATOR_POLICY} from './rendered-supported-groove-policy-v1.mjs';
export {MODEL_DIRECTORY} from './rendered-pose3d-model-v10.mjs';
export const MODEL_ID = 'rendered-kit16-fullpose-v1-multilevel-reuse-search-v11';

export function pose3dModel() {
    return {...previousModel(), modelId: MODEL_ID,
        modelDisplayName: '三维逐步GNN · 多层承重与上下通道复用',
        searchVersion: 'multilevel-bearing-reuse-pose3d-search-v11', generatorPolicy: GENERATOR_POLICY,
        beamMeaning: 'per visited-body count, route layers and channel-reuse phase',
        functionalBodiesMayBear: true, reusedEntitiesConsumeStockOnce: true,
        weightsRetrainedThisRevision: false,
        note: '按原始网格和库存选择功能积木承重，为复用已放实体和上下通道保留搜索分支。实体重复通行只扣一次库存。下方积木为向下开口槽提供连续通道时，额外检查组合网格净空和原网格底面接触范围。此轮重点验证二、三层；完整候选仍需物理仿真。'};
}
