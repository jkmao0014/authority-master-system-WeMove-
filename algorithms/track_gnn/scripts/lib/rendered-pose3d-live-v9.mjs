import assert from 'node:assert/strict';
import {writeFileSync, appendFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {pose3dModel} from './rendered-pose3d-model-v9.mjs';
import {boundaryScorer} from './rendered-pose3d-boundary-scorer-v1.mjs';
import {searchPose3dWeb, validatePose3dInput} from './rendered-pose3d-web-search-v9.mjs';
import {installExactQueryCache} from './rendered-exact-query-cache-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {PROJECT_ROOT as root} from './platform-simulation.mjs';
import {pose3dEnvironment, COMPLETION_VERSION} from './rendered-pose3d-live-v1.mjs';
export {pose3dEnvironment, COMPLETION_VERSION};

export async function designPose3dLive(input, {directory, progress = () => {},
    search = searchPose3dWeb, metadata = pose3dModel}) {
    const validated = validatePose3dInput(input), cache = installExactQueryCache(), model = metadata();
    const environment = pose3dEnvironment(), started = performance.now();
    if (directory) mkdirSync(resolve(root, directory), {recursive: true});
    const scorer = await boundaryScorer({onFrame: frame => {
        if (directory) appendFileSync(resolve(root, directory, 'scoring.jsonl'), JSON.stringify(frame) + '\n');
    }});
    let result;
    try {result = await search(input, {score: scorer.score, progress});}
    finally {scorer.close();}
    const catalog = renderedCatalog();
    const entries = result.entries.map(candidate => {
        assert(candidate.candidate.plan.entities.length <= 16);
        for (const [name, count] of Object.entries(candidate.used)) assert(count <= validated.nativeInventory[name]);
        const candidateId = 'pose3d-prefix-' + candidate.key.slice(0, 24);
        const scheme = {...candidate.candidate.scheme, scheme_id: candidateId,
            name: '继续搜索GNN候选 · ' + candidate.actualLayers + '层 · ' + candidate.totalEntities + '块',
            description: '从套装库存和原始通道逐步搜索，支撑计入16块。候选尚需当前平台物理仿真复核。'};
        catalog.WTrack.validate(scheme);
        assert(catalog.WTrack.simulationReady(scheme).ready);
        return {candidateId, environmentHash: environment.environmentHash,
            static: {geometryFamily: 'rendered-pose3d', plan: candidate.candidate.plan, scheme},
            prediction: {kind: 'prefix-search', modelId: model.modelId, fullPose3d: true,
                fromEmptyScene: true, notCalibratedProbability: true,
                valueProxy: candidate.prediction.score, predictedMovingTime_s: candidate.prediction.movingTime_s,
                captureScore: candidate.prediction.probability,
                ...Object.fromEntries(['totalEntities', 'functionalEntities', 'supportEntities', 'routeVisits',
                    'actualLayers', 'routeLayers', 'unused', 'used'].map(name => [name, candidate[name]])),
                remainingInventory: Object.fromEntries(Object.entries(validated.nativeInventory)
                    .map(([name, count]) => [name, count - (candidate.used[name] ?? 0)])),
                unknownModelTypes: [], validatedLayerScope: false}};
    });
    const value = {geometryFamily: 'rendered', modelId: model.modelId, completionVersion: COMPLETION_VERSION,
        environmentHash: environment.environmentHash, entries, diagnostics: {...result.diagnostics,
            modelDisplayName: model.modelDisplayName, environment: environment.environment,
            elapsed_s: (performance.now() - started) / 1000,
            layerCounts: Object.fromEntries([1, 2, 3, 4].map(layer =>
                [layer, entries.filter(entry => entry.prediction.actualLayers === layer).length])),
            rootTrials: result.trials.map(trial => ({layers: trial.layers, availableRootModes: trial.availableRootModes,
                attempted: trial.attempts.length, roots: trial.roots.length,
                starts: trial.roots.map(row => ({modeId: row.modeId, models: row.models, bodies: row.bodies}))})),
            exactQueryCache: cache.stats(), note: model.note}};
    if (directory) {
        writeFileSync(resolve(root, directory, 'search-evidence.json.gz'), gzipSync(JSON.stringify(result)), {flag: 'wx'});
        writeFileSync(resolve(root, directory, 'design.json'), JSON.stringify({...value, input}, null, 2) + '\n', {flag: 'wx'});
    }
    return value;
}
