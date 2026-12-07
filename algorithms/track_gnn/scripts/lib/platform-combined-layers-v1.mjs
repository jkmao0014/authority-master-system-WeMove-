import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {mkdirSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {ARM as SINGLE_ARM, MODEL_ID as SINGLE_MODEL, DEFAULTS as SINGLE_DEFAULTS} from './platform-single-layer-v1.mjs';
import {ARM as TWO_ARM, MODEL_ID as TWO_MODEL, twoLayerInput, twoLayerModel, twoLayerEnvironment}
    from './platform-two-layer-v2.mjs';
import {supplementThreeLayers} from './platform-three-layer-supplement-v1.mjs';
import {supplementThreeLayerReuse, REUSE_SEARCH_VERSION} from './platform-three-layer-reuse-v1.mjs';
import {SEPARATED_DROP_METHOD, SEPARATED_DROP_VERSION} from './rendered-separated-natural-drops-v1.mjs';
import {MODEL_ID as THREE_LAYER_MODEL} from './rendered-pose3d-model-v8.mjs';
import {PROJECT_ROOT as root, sha, stable} from './platform-simulation.mjs';

export const ARM = 'stepwise-one-two';
export const MODEL_ID = 'rendered-kit16-one-two-layer-comparison-v1';
export const COMPLETION_VERSION = 'native-ordered-one-two-default-v1';
export const THREE_ARM = 'stepwise-one-three';
export const THREE_MODEL_ID = 'rendered-kit16-one-two-three-layer-comparison-v1';
export const LEGACY_THREE_COMPLETION_VERSION = 'native-ordered-one-two-three-default-v1';
export const THREE_COMPLETION_VERSION = 'native-ordered-one-two-three-default-v2';
const ORDINARY_THREE_CANDIDATE_LIMIT = 6;
export const THREE_CANDIDATE_LIMIT = ORDINARY_THREE_CANDIDATE_LIMIT + 1;
const names = {
    [ARM]: '1～2层综合 · 新版GNN',
    [THREE_ARM]: '1～3层综合',
};
export function isCombinedModel(modelId) {
    return modelId === MODEL_ID || modelId === THREE_MODEL_ID;
}
const MIN_BUDGET_PER_LAYER = 32;

export function combinedEnvironment(arm = ARM, {legacyThree = false} = {}) {
    const version = arm === THREE_ARM
        ? (legacyThree ? LEGACY_THREE_COMPLETION_VERSION : THREE_COMPLETION_VERSION) : COMPLETION_VERSION;
    const environment = {...twoLayerEnvironment().environment, version, observerVersion: version};
    return {environment, environmentHash: sha(stable(environment))};
}

export function combinedModel(single, arm = ARM) {
    const three = arm === THREE_ARM;
    const two = twoLayerModel();
    const defaultBudget = SINGLE_DEFAULTS.defaultBudget + two.defaultBudget;
    const modelIdsByLayer = {1: SINGLE_MODEL, 2: TWO_MODEL};
    const candidateLimits = {1: single.maximumCandidatesPerLayer, 2: two.maximumCandidatesPerLayer};
    if (three) {
        modelIdsByLayer[3] = THREE_LAYER_MODEL;
        candidateLimits[3] = THREE_CANDIDATE_LIMIT;
    }
    return {
        online: true, modelId: three ? THREE_MODEL_ID : MODEL_ID, modelDisplayName: names[arm],
        modelIdsByLayer, availableLayerSearch: three ? [1, 2, 3] : [1, 2], fullPose3d: true,
        defaultMaxLayers: three ? 3 : 2, defaultBudget: defaultBudget + (three ? 128 : 0),
        defaultStartModel: 'auto', defaultSeed: two.defaultSeed,
        minimumBudget: (three ? 3 : 2) * MIN_BUDGET_PER_LAYER, candidateLimits,
        profile: two.profile, twoLayerSearchVersion: two.searchVersion,
        ...(three ? {threeLayerReuseSearchVersion: REUSE_SEARCH_VERSION,threeLayerDropSearchVersion: SEPARATED_DROP_VERSION} : {}),
        note: three
            ? '分别搜索一、二、三层。三层比较不同起点及下降走法，两次下降方案通过仿真后列入候选。每块积木只扣一次库存。'
            : '同一套库存分别搜索单层与二层。二层延伸前验证接球与下一块的接缝。所有候选用平台默认步长完整仿真。',
    };
}

export function combinedInputs(raw, single) {
    const {arm, ...input} = raw;
    assert(arm === ARM || arm === THREE_ARM);
    const three = arm === THREE_ARM;
    const layers = three ? 3 : 2;
    assert(input.minimumLayers === 1 && input.maxLayers === layers, '综合设计的层数与所选模式不符');
    const checked = twoLayerInput({...input, maxLayers: 2, minimumLayers: 2});
    const minimum = layers * MIN_BUDGET_PER_LAYER;
    assert(checked.budget >= minimum, '综合设计至少需要 ' + minimum + ' 次总主展开');
    const threeBudget = three ? Math.max(MIN_BUDGET_PER_LAYER, Math.round(checked.budget / 4)) : 0;
    const remaining = checked.budget - threeBudget;
    const twoBudget = Math.max(MIN_BUDGET_PER_LAYER, Math.round(remaining / 3));
    const stockKey = Object.keys(checked.nativeInventory).map(name => name + '.glb').sort()
        .map(name => name + ':' + checked.nativeInventory[name.slice(0, -4)]).join(',');
    // The default reproduces the independently verified settings for each model.
    const defaultSeed = twoLayerModel().defaultSeed;
    const singleSeed = checked.seed === defaultSeed
        ? single.defaultSeedsByStock?.[stockKey] ?? SINGLE_DEFAULTS.defaultSeed : checked.seed;
    const inputs = [
        {...input, arm: SINGLE_ARM, minimumLayers: 1, maxLayers: 1, budget: remaining - twoBudget, seed: singleSeed},
        {...input, arm: TWO_ARM, minimumLayers: 2, maxLayers: 2, budget: twoBudget},
    ];
    if (three) inputs.push({...input, arm: 'stepwise-paired', minimumLayers: 3, maxLayers: 3, budget: threeBudget});
    return inputs;
}

export async function designCombinedLayers(body, singleMetadata, designLayer, signal) {
    const inputs = combinedInputs(body, singleMetadata);
    const three = body.arm === THREE_ARM;
    const {environment, environmentHash} = combinedEnvironment(body.arm);
    const expectedModels = {1: SINGLE_MODEL, 2: TWO_MODEL, 3: THREE_LAYER_MODEL};
    const started = performance.now();
    const results = [];
    for (const input of inputs) {
        signal.throwIfAborted();
        results.push(await designLayer(input));
    }
    signal.throwIfAborted();

    let supplemental;
    if (three) {
        const probeBudget = Math.min(36, Math.max(8, Math.floor(inputs[2].budget / 3)));
        const reuseLimit = Math.min(16, Math.floor(probeBudget / 2));
        const tailBudget = Math.max(0, Math.min(12, probeBudget - reuseLimit - 8));
        const openingBudget = Math.max(0, Math.min(4, probeBudget - reuseLimit - tailBudget - 4));
        const reuse = await supplementThreeLayerReuse(inputs[2], environmentHash, signal,
            {limit: reuseLimit, tailBudget, openingBudget});
        const falls = await supplementThreeLayers(inputs[2], results[1], environmentHash, signal,
            {limit: probeBudget - reuse.diagnostics.probed,includeSeparatedDrops:true});
        supplemental = {entries: [...reuse.entries, ...falls.entries], reuse: reuse.diagnostics,
            naturalDrop: falls.diagnostics, probeBudget};
    }
    signal.throwIfAborted();
    const searchId = randomUUID();
    const entries = [];
    const layers = results.map((result, index) => {
        const {maxLayers: layer, budget, seed} = inputs[index];
        assert.equal(result.modelId, expectedModels[layer]);
        assert(result.entries.every(entry => entry.prediction.actualLayers === layer));
        const eligible = layer === 3 ? [
            ...result.entries.filter(entry => entry.prediction.routeLayers === 3)
                .slice(0, ORDINARY_THREE_CANDIDATE_LIMIT - supplemental.entries.filter(entry=>
                    entry.prediction.searchMethod!==SEPARATED_DROP_METHOD).length),
            ...supplemental.entries,
        ] : result.entries;
        entries.push(...eligible.map(entry => ({...entry, environmentHash})));
        return {layer, modelId: result.modelId, searchId: result.searchId, budget, seed,
            candidateCount: eligible.length, cacheHit: result.cache?.hit === true,
            diagnostics: layer === 3 ? {...result.diagnostics, naturalDrop: supplemental.naturalDrop,
                reuseAndCatch: supplemental.reuse, supplementalProbeBudget: supplemental.probeBudget} : result.diagnostics};
    });
    assert.equal(new Set(entries.map(entry => entry.candidateId)).size, entries.length);
    const diagnostics = {
        modelDisplayName: names[body.arm], environment, layers, elapsed_s: (performance.now() - started) / 1000,
        layerCounts: {1: layers[0].candidateCount, 2: layers[1].candidateCount, 3: layers[2]?.candidateCount ?? 0, 4: 0},
    };
    // Use the same JSON representation for in-process poses and persisted rounds.
    const result = JSON.parse(JSON.stringify({searchId, arm: body.arm, geometryFamily: 'rendered', modelId: three ? THREE_MODEL_ID : MODEL_ID,
        completionVersion: environment.version, environmentHash, entries, diagnostics}));
    const {arm, ...input} = body;
    const evidenceDirectory = 'output/platform-web/' + (three ? 'v20' : 'v18') + '/designs/' + searchId;
    const evidence = gzipSync(JSON.stringify({input, layers}));
    const roundsDirectory = resolve(root, 'output/platform-web/v1/designs');
    mkdirSync(resolve(root, evidenceDirectory), {recursive: true});
    mkdirSync(roundsDirectory, {recursive: true});
    writeFileSync(resolve(root, evidenceDirectory, 'search-evidence.json.gz'), evidence, {flag: 'wx'});
    writeFileSync(resolve(roundsDirectory, searchId + '.json'),
        JSON.stringify({...result, input, evidenceDirectory, traceSHA256: sha(evidence)}), {flag: 'wx'});
    return result;
}
