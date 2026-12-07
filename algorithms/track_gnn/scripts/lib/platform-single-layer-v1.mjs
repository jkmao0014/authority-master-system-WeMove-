import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { candidateStock, validatePose3dInput } from './rendered-pose3d-web-search-v5.mjs';
import { renderedCatalog } from './rendered-catalog-v1.mjs';
import { pose3dEnvironment, COMPLETION_VERSION } from './rendered-pose3d-live-v1.mjs';
import { bestMeasuredCandidate } from './physical-candidate-choice-v1.mjs';
import { recordView } from './platform-web-v3.mjs';
import { PROJECT_ROOT as root, sha } from './platform-simulation.mjs';

export const ARM = 'stepwise-single-long';
export const MODEL_ID = 'rendered-kit16-single-layer-20261119-opening-v2';
export const MODEL_DIRECTORY = resolve(root, 'ml/experiments/platform-single-layer/v1');
export const DEFAULTS = { defaultMaxLayers: 1, defaultBudget: 256, defaultStartModel: 'auto', defaultSeed: 2026112001 };
export const LEGACY_CACHE_REVISION = '677c46c9e781bf53eed0ceabab020840ea80d1948a275e874e90d5c87fdb76bf';

export function singleLayerModel() {
    const { environment } = pose3dEnvironment();
    return {
        ...DEFAULTS, online: true, modelId: MODEL_ID,
        modelDisplayName: '单层长轨 · 新版逐步GNN',
        checkpointModelId: 'single-layer-retrain-ensemble-20261119',
        modelManifestSHA256: sha(readFileSync(resolve(MODEL_DIRECTORY, 'review-manifest.json'))),
        members: 3, availableLayerSearch: [1], maximumCandidatesPerLayer: 6,
        fullPose3d: true, fromEmptyScene: true, profile: { ball: environment.ball },
        searchVersion: 'single-layer-native-channel-openings-v2',
        note: '单层长轨专用。对照使用256次展开，候选在三种仿真步长下复核。缓存命中可直接查看结果，新配置需要等待搜索。',
    };
}

export function singleLayerDesignView(input, rows, diagnostics) {
    const checked = validatePose3dInput(input);
    assert(checked.minimumLayers === 1 && checked.maxLayers === 1, '单层长轨模型仅支持1层');
    const { environment, environmentHash } = pose3dEnvironment();
    const { WTrack } = renderedCatalog();
    const entries = rows.map(row => {
        const { plan, scheme } = row.static;
        assert(plan.entities.every(entity => entity.center_mm[2] === 24));
        const stock = candidateStock({ plan });
        assert.equal(stock.actualLayers, 1);
        assert(stock.totalEntities <= 16);
        for (const [model, count] of Object.entries(stock.used)) {
            assert(count <= checked.nativeInventory[model], '候选超出套装库存');
        }
        WTrack.validate(scheme);
        assert(WTrack.simulationReady(scheme).ready);
        return {
            candidateId: 'single-layer-' + row.key.slice(0, 24), environmentHash, static: row.static,
            prediction: {
                kind: 'prefix-search', modelId: MODEL_ID, fullPose3d: true,
                fromEmptyScene: true, notCalibratedProbability: true,
                valueProxy: row.prediction.score, predictedMovingTime_s: row.prediction.movingTime_s,
                captureScore: row.prediction.probability,
                totalEntities: stock.totalEntities, functionalEntities: stock.functionalEntities,
                supportEntities: stock.supportEntities, routeVisits: stock.routeVisits,
                actualLayers: stock.actualLayers, routeLayers: stock.routeLayers,
                unused: stock.unused, used: stock.used,
                remainingInventory: Object.fromEntries(Object.entries(checked.nativeInventory)
                    .map(([model, count]) => [model, count - (stock.used[model] ?? 0)])),
                unknownModelTypes: [], validatedLayerScope: false,
            },
        };
    });
    return {
        geometryFamily: 'rendered', modelId: MODEL_ID, completionVersion: COMPLETION_VERSION,
        environmentHash, entries,
        diagnostics: { ...diagnostics, modelDisplayName: '单层长轨 · 新版逐步GNN',
            environment, layerCounts: { 1: entries.length, 2: 0, 3: 0, 4: 0 } },
    };
}

export function singleLayerPhysicalRow(entry, value) {
    const { totalEntities, functionalEntities, supportEntities, actualLayers: layers } = entry.prediction;
    const initialLabel = value.label;
    const label = initialLabel.status === 'success' && !value.qualification?.passed
        ? { ...initialLabel, status: 'numerically-uncertain', reason: 'three-step-stability-check',
            captureLabel: null, classificationMask: false, timeRegressionMask: false,
            successfulEffectiveMotionTime_s: null, captureTime_s: null }
        : initialLabel;
    return { candidateId: entry.candidateId, totalEntities, functionalEntities, supportEntities, layers,
        label, qualification: value.qualification ?? null, quality: value.quality ?? null,
        productionParity: value.productionParity ?? null };
}

export function singleLayerComparison(round, comparisonId, rows, records) {
    const best = bestMeasuredCandidate(rows);
    return {
        searchId: round.searchId, comparisonId, modelId: round.modelId,
        environmentHash: round.environmentHash, completionVersion: round.completionVersion,
        rows, bestCandidateId: best?.candidateId ?? null,
        bestSuccessfulTime_s: best?.label.successfulEffectiveMotionTime_s ?? null,
        successfulCandidates: rows.filter(row => row.label.status === 'success').length,
        physicsRuns: rows.length, candidatePoolOnly: true, singleProfileOnly: true,
        threeStepStabilityChecked: true, trainingEligible: false,
        bestPhysical: best ? recordView(records.get(best.candidateId), best.label) : null,
    };
}
