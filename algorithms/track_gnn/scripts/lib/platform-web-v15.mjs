import {platformWebApi as previousApi} from './platform-web-v14.mjs';
import {pose3dModel, MODEL_ID} from './rendered-pose3d-model-v12.mjs';
import {loadWebRound} from './platform-web-v3.mjs';

export async function platformWebApi(request, response, url, helpers) {
    if (!url.pathname.startsWith('/api/platform-gnn/')) return false;
    if (request.method === 'GET' && url.pathname === '/api/platform-gnn/model') {
        return previousApi(request, response, url, {...helpers, jsonResponse: (target, status, value) => {
            if (status === 200) value = {...value, arms: [...new Set([...value.arms, 'stepwise-all-actions'])], renderedAllActions: pose3dModel()};
            helpers.jsonResponse(target, status, value);
        }});
    }
    if (request.method !== 'POST' || !['/design', '/scheme', '/compare'].some(action => url.pathname.endsWith(action)))
        return previousApi(request, response, url, helpers);
    try {
    const body = await helpers.readJsonBody(request, 16384);
    const current = url.pathname.endsWith('/design') ? body.arm === 'stepwise-all-actions'
        : loadWebRound(body.searchId).modelId === MODEL_ID;
    const prepared = {...helpers, readJsonBody: async () => body};
    if (!current) return previousApi(request, response, url, prepared);
    return previousApi(request, response, url, prepared, {
        modelProvider: pose3dModel, modelId: MODEL_ID, fallback: previousApi,
        designScript: 'scripts/run-rendered-pose3d-design-v12.mjs', version: 'v15', arm: 'stepwise-all-actions'
    });
    } catch (error) {
        if (!response.destroyed) helpers.jsonResponse(response, 400, {error: error.message});
        return true;
    }
}
