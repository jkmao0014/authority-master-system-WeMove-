import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {validatePose3dInput, candidateStock} from './rendered-pose3d-web-search-v7.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {HANDOFF_SCREEN_VERSION} from './platform-two-layer-handoff-v1.mjs';
import {pose3dEnvironment} from './rendered-pose3d-live-v1.mjs';
import {PROJECT_ROOT as root, sha, stable} from './platform-simulation.mjs';

export const ARM = 'stepwise-two-drop';
export const MODEL_ID = 'rendered-kit16-two-layer-20261121-natural-drop-v2';
export const COMPLETION_VERSION = 'native-natural-drop-default-v1';
export const MODEL_DIRECTORY = resolve(root, 'ml/experiments/platform-two-layer/v2');
export const CHECKPOINT_SHA256 = '1babfe21871c181b9ffc4769bfda77bc5f4b08054d3acdc41e9ceae2b31b85d3';
export const CANDIDATE_LIMIT = 8;
export const NAME = '二层自然落差 · GNN v2（接缝筛选）';

export function twoLayerInput(input) {
    const checked = validatePose3dInput(input);
    assert(checked.minimumLayers === 2 && checked.maxLayers === 2, '二层 v2 需要选择 2 层');
    assert(Object.values(checked.nativeInventory).every(quantity => quantity >= 1),
        '二层 v2 需要 1–12 和 MK 各至少 1 块的 16 块渲染版套装');
    return checked;
}

export function twoLayerEnvironment() {
    const base = pose3dEnvironment().environment;
    const environment = {...base, version: COMPLETION_VERSION, observerVersion: COMPLETION_VERSION};
    return {environment, environmentHash: sha(stable(environment))};
}

export function twoLayerModel() {
    return {
        online: true, modelId: MODEL_ID, modelDisplayName: NAME, checkpointSHA256: CHECKPOINT_SHA256,
        fullPose3d: true, availableLayerSearch: [2], maximumCandidatesPerLayer: CANDIDATE_LIMIT,
        defaultMaxLayers: 2, defaultBudget: 128, defaultStartModel: 'auto', defaultSeed: 20261121,
        profile: {ball: twoLayerEnvironment().environment.ball}, searchVersion: HANDOFF_SCREEN_VERSION,
        note: '滚珠接球并进入下一块后才继续延伸二层路线。候选用平台默认步长完整复核；新配置的首次搜索需要短仿真。',
    };
}

export function searchKit(inventory) {
    const {WTrack, modelMap} = renderedCatalog();
    const items = Object.entries(inventory).map(([model, quantity]) => {
        const modelId = 'rendered/' + model;
        return {name: model, quantity, definition: {
            kind: 'catalog', model_id: modelId, model_sha256: modelMap.get(modelId).sha256,
        }};
    });
    return WTrack.freezeKit({id: 'stock-' + sha(stable(inventory)).slice(0, 20), name: '当前16块库存',
        version: 1, status: 'active', data: {schema_version: 'block-kit@1', capacity: 16, description: '二层自然落差搜索库存', items}});
}

export function twoLayerDesignView(input, rows, diagnostics) {
    const {environment, environmentHash} = twoLayerEnvironment();
    const entries = rows.map(({key, candidate, prediction}) => {
        const {plan, scheme, flight, order} = candidate;
        const stock = candidateStock({plan});
        assert.equal(stock.actualLayers, 2);
        assert(stock.totalEntities <= 16);
        for (const [model, count] of Object.entries(stock.used)) {
            assert(count <= input.nativeInventory[model], '候选超出套装库存');
        }
        return {
            candidateId: 'two-layer-' + key.slice(0, 24), environmentHash,
            static: {geometryFamily: 'rendered-pose3d', plan, scheme, flight, order},
            prediction: {
                kind: 'prefix-search', modelId: MODEL_ID, fullPose3d: true, fromEmptyScene: true,
                notCalibratedProbability: true, valueProxy: prediction.score,
                predictedMovingTime_s: prediction.movingTime_s, captureScore: prediction.probability,
                ...stock, remainingInventory: Object.fromEntries(Object.entries(input.nativeInventory)
                    .map(([model, count]) => [model, count - (stock.used[model] ?? 0)])),
                unknownModelTypes: [], validatedLayerScope: false,
            },
        };
    });
    return {
        geometryFamily: 'rendered', modelId: MODEL_ID, completionVersion: COMPLETION_VERSION,
        environmentHash, entries, diagnostics: {...diagnostics, modelDisplayName: NAME, environment,
            layerCounts: {1: 0, 2: entries.length, 3: 0, 4: 0}},
    };
}
