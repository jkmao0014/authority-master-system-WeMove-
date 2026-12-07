import {platformWebApi as previousApi} from './platform-web-v16.mjs';
import {platformWebApi as pose3dApi} from './platform-web-v14.mjs';
import {loadWebRound} from './platform-web-v3.mjs';
import {ARM, MODEL_ID, twoLayerInput, twoLayerModel} from './platform-two-layer-v2.mjs';

const options = {
    arm: ARM, modelId: MODEL_ID, modelProvider: twoLayerModel, version: 'v17', fallback: previousApi,
    designScript: 'scripts/run-platform-two-layer-design-v2.mjs',
    compareScript: 'scripts/run-platform-two-layer-compare-v2.mjs',
    designTimeout: input => (120 + 6 * input.budget) * 1000,
};

export async function platformWebApi(request, response, url, helpers) {
    const action = url.pathname.split('/').at(-1);
    if (request.method !== 'POST' || !['design', 'scheme', 'compare'].includes(action)) {
        return previousApi(request, response, url, helpers);
    }
    const body = await helpers.readJsonBody(request, 16384);
    const prepared = {...helpers, readJsonBody: async () => body};
    if (action !== 'design') {
        const dispatch = loadWebRound(body.searchId).modelId === MODEL_ID ? pose3dApi : previousApi;
        return dispatch(request, response, url, prepared, options);
    }
    const {arm, ...input} = body;
    if (arm !== ARM) return previousApi(request, response, url, prepared);
    try {
        twoLayerInput(input);
    } catch (error) {
        helpers.jsonResponse(response, 400, {error: error.message});
        return true;
    }
    return pose3dApi(request, response, url, prepared, options);
}
