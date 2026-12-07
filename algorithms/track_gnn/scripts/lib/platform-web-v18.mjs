import {platformWebApi as previousApi} from './platform-web-v17.mjs';
import {platformWebApi as pose3dApi} from './platform-web-v14.mjs';
import {loadWebRound} from './platform-web-v3.mjs';
import {isCombinedModel} from './platform-combined-layers-v1.mjs';
import {JOINT_MODEL} from './platform-joint-four-v1.mjs';

const comparisonOptions = {
    fallback: previousApi,
    compareScript: 'scripts/run-platform-two-layer-compare-v2.mjs',
};

export async function platformWebApi(request, response, url, helpers) {
    const action = url.pathname.split('/').at(-1);
    if (request.method !== 'POST' || !['scheme', 'compare'].includes(action)) {
        return previousApi(request, response, url, helpers);
    }
    const body = await helpers.readJsonBody(request, 16384);
    const prepared = {...helpers, readJsonBody: async () => body};
    const {modelId} = loadWebRound(body.searchId);
    if (isCombinedModel(modelId) || modelId === JOINT_MODEL) {
        return pose3dApi(request, response, url, prepared, {...comparisonOptions, modelId});
    }
    return previousApi(request, response, url, prepared);
}
