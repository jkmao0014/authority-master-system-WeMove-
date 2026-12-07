import { platformWebApi as previousApi } from './platform-web-v15.mjs';
import { platformWebApi as pose3dApi } from './platform-web-v14.mjs';
import { loadWebRound } from './platform-web-v3.mjs';
import { ARM, MODEL_ID, singleLayerModel } from './platform-single-layer-v1.mjs';

const options = {
    arm: ARM, modelId: MODEL_ID, modelProvider: singleLayerModel, version: 'v16', fallback: previousApi,
    designScript: 'scripts/run-platform-single-layer-design-v1.mjs',
    compareScript: 'scripts/run-platform-single-layer-compare-v1.mjs',
    designTimeout: input => (120 + 6 * input.budget) * 1000,
};

export async function platformWebApi(request, response, url, helpers) {
    if (request.method !== 'POST' || !['design', 'scheme', 'compare'].includes(url.pathname.split('/').at(-1))) {
        return previousApi(request, response, url, helpers);
    }
    const body = await helpers.readJsonBody(request, 16384);
    const design = url.pathname.endsWith('/design');
    const prepared = { ...helpers, readJsonBody: async () => body };
    const current = design ? body.arm === ARM : loadWebRound(body.searchId).modelId === MODEL_ID;
    if (!current) return previousApi(request, response, url, prepared);
    if (design && (body.geometryFamily !== 'rendered' || (body.minimumLayers ?? 1) !== 1 || body.maxLayers !== 1)) {
        helpers.jsonResponse(response, 400, { error: '单层长轨模型需要渲染版套装，并选择1层' });
        return true;
    }
    return pose3dApi(request, response, url, prepared, options);
}
