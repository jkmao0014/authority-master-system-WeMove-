import assert from 'node:assert/strict';
import http from 'node:http';
import {readFileSync} from 'node:fs';
import {dirname, resolve, relative, isAbsolute} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import './python-runtime.mjs';
import {revision as bulletRevision} from '../../packages/marble-physics/bullet.mjs';
process.env.WEMOVE_LIVE_BULLET='1';
process.env.WEMOVE_CANDIDATE_GRAPH='1';
const candidateGraphVersion = 'sibling-pose-channel-v1';
import {createResultCache, DEFAULT_CACHE_SECONDS} from './result-cache.mjs';

const root = dirname(fileURLToPath(import.meta.url));
const pythonPreload = '--import ' + JSON.stringify(pathToFileURL(resolve(root, 'python-runtime.mjs')).href);
process.env.NODE_OPTIONS = [process.env.NODE_OPTIONS, pythonPreload].filter(Boolean).join(' ');
const manifestBytes = readFileSync(resolve(root, 'runtime-manifest.json'));
const manifest = JSON.parse(manifestBytes);
for (const [name, pin] of Object.entries(manifest.entries)) {
    const file = resolve(root, name), local = relative(root, file);
    assert(!local.startsWith('..') && !isAbsolute(local), 'Invalid runtime manifest path');
    const bytes = readFileSync(file);
    assert.equal(createHash('sha256').update(bytes).digest('hex'), pin.sha256, 'GNN file changed ' + name);
}
const {platformWebApi} = await import('./scripts/lib/platform-web-v18.mjs');
const {compareBullet} = await import('./scripts/lib/bullet-comparison.mjs');
const {ARM:gravityArm,GRAVITY_MODEL,isGravityModel,gravityGcnModel,createGravityGcnSearch} =
    await import('./scripts/lib/gravity-gcn-platform-v1.mjs');
const gravityModel={...GRAVITY_MODEL,checkpointSha256:manifest.entries[GRAVITY_MODEL.checkpoint].sha256,
    checkpoint:resolve(root,GRAVITY_MODEL.checkpoint)};
const searchGravity=createGravityGcnSearch(gravityModel);
let gravityBusy = false;
const {loadWebRound} = await import('./scripts/lib/platform-web-v3.mjs');
const {ARM: singleLayerArm, MODEL_ID: singleLayerModelId, LEGACY_CACHE_REVISION} =
    await import('./scripts/lib/platform-single-layer-v1.mjs');
const {ARM: twoLayerArm, MODEL_ID: twoLayerModelId, twoLayerModel} = await import('./scripts/lib/platform-two-layer-v2.mjs');
const {ARM: combinedArm, MODEL_ID: combinedModelId, THREE_ARM: combinedThreeArm, THREE_MODEL_ID: combinedThreeModelId,
    combinedModel, designCombinedLayers} =
    await import('./scripts/lib/platform-combined-layers-v1.mjs');
const {JOINT_ARM,JOINT_MODEL,jointFourModel,designJointFour} = await import('./scripts/lib/platform-joint-four-v1.mjs');
const metadata = JSON.parse(readFileSync(resolve(root, 'metadata.json')));
metadata.arms.push(twoLayerArm,gravityArm);
metadata.renderedGravityStart = gravityGcnModel(gravityModel);
metadata.renderedTwoLayer = twoLayerModel();
metadata.arms.push(combinedArm, combinedThreeArm, JOINT_ARM);
metadata.renderedJointFourLayers = jointFourModel();
metadata.renderedCombinedLayers = combinedModel(metadata.renderedSingleLayer);
metadata.renderedCombinedThreeLayers = combinedModel(metadata.renderedSingleLayer, combinedThreeArm);
const cacheOptions = {root, directory: resolve(root, '../../.local-data/gnn-cache'),
    ttlSeconds: Number(process.env.GNN_CACHE_TTL_SECONDS || DEFAULT_CACHE_SECONDS)};
function bulletCache(options) {
    return createResultCache({...options,revision:options.revision+":"+bulletRevision+":"+candidateGraphVersion});
}
const cache = bulletCache({...cacheOptions, revision: LEGACY_CACHE_REVISION, modelId: manifest.modelId});
const {MODEL_ID: allActionsModelId} = await import('./scripts/lib/rendered-pose3d-model-v12.mjs');
const allActionsCache = bulletCache({...cacheOptions, revision: LEGACY_CACHE_REVISION, modelId: allActionsModelId});
const singleLayerCache = bulletCache({...cacheOptions,
    revision: manifest.singleLayerCacheRevision ?? createHash('sha256').update(manifestBytes).digest('hex'), modelId: singleLayerModelId});
const twoLayerCache = bulletCache({...cacheOptions,
    revision: manifest.twoLayerCacheRevision ?? createHash('sha256').update(manifestBytes).digest('hex'), modelId: twoLayerModelId});
const combinedCache = bulletCache({...cacheOptions,
    revision: manifest.combinedCacheRevision ?? createHash('sha256').update(manifestBytes).digest('hex'), modelId: combinedModelId});
const combinedThreeCache = bulletCache({...cacheOptions,
    revision: manifest.combinedThreeCacheRevision ?? createHash('sha256').update(manifestBytes).digest('hex'), modelId: combinedThreeModelId});
const jointFourCache = bulletCache({...cacheOptions,
    revision: manifest.jointFourCacheRevision ?? createHash('sha256').update(manifestBytes).digest('hex'), modelId: JOINT_MODEL});
function designCache(arm) {
    if (arm === JOINT_ARM) return jointFourCache;
    if (arm === combinedThreeArm) return combinedThreeCache;
    if (arm === combinedArm) return combinedCache;
    if (arm === twoLayerArm) return twoLayerCache;
    if (arm === singleLayerArm) return singleLayerCache;
    return arm === 'stepwise-all-actions' ? allActionsCache : cache;
}
function comparisonCache(modelId) {
    if (modelId === JOINT_MODEL) return jointFourCache;
    if (modelId === combinedThreeModelId) return combinedThreeCache;
    if (modelId === combinedModelId) return combinedCache;
    if (modelId === twoLayerModelId) return twoLayerCache;
    if (modelId === singleLayerModelId) return singleLayerCache;
    return modelId === allActionsModelId ? allActionsCache : cache;
}
const runtime = {owner: 'platform', module: 'algorithms/track_gnn', physicsEngine:'Bullet', physicsRevision:bulletRevision, candidateGraphVersion,
    manifestVersion: manifest.schema_version, filesVerified: Object.keys(manifest.entries).length};
const port = Number(process.env.GNN_PORT || 8091);
assert(Number.isInteger(port) && port >= 1024 && port <= 65535);
const allowed = new Set(['model', 'design', 'scheme', 'compare'].map(action => '/api/platform-gnn/' + action));
function jsonResponse(response, status, value) {
    response.writeHead(status, {'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store'});
    response.end(JSON.stringify(value));
}
async function readJsonBody(request, limit) {
    let length = 0;
    const chunks = [];
    for await (const chunk of request) {
        length += chunk.length;
        if (length > limit) throw Error('请求体过大');
        chunks.push(chunk);
    }
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}
async function invoke(request, response, url, body) {
    let captured;
    await platformWebApi(request, response, url, {
        readJsonBody: async () => body,
        jsonResponse: (target, status, value) => {captured = {status, value};}
    });
    assert(captured, 'GNN操作已取消');
    if (captured.status !== 200) throw Error(captured.value.error || 'GNN计算失败');
    return captured.value;
}
const server = http.createServer(async (request, response) => {
    try {
        const url = new URL(request.url, 'http://127.0.0.1');
        if (request.method === 'GET' && url.pathname === '/health') {
            return jsonResponse(response, 200, {service: 'platform-gnn-v1', ...runtime, modelId: manifest.modelId});
        }
        if (!allowed.has(url.pathname)) return jsonResponse(response, 404, {error: '未知GNN入口'});
        if (request.method === 'GET' && url.pathname === '/api/platform-gnn/model') {
            return jsonResponse(response, 200, {...metadata, runtime, cachePolicy: {ttlSeconds: cache.ttlSeconds}});
        }
        if (request.method === 'POST' && ['/api/platform-gnn/design', '/api/platform-gnn/compare'].includes(url.pathname)) {
            assert(String(request.headers['content-type'] || '').startsWith('application/json'), '仅接受JSON请求');
            assert(!request.headers.origin || request.headers.origin === 'http://' + request.headers.host, '仅接受同源请求');
            const body = await readJsonBody(request, 16384);
            const generate = () => invoke(request, response, url, body);
            let value;
            if (url.pathname.endsWith('/design')) {
                if (body.arm === gravityArm) {
                    if (gravityBusy) throw Error('已有零初速搜索正在运行');
                    const controller = new AbortController();
                    const abort = () => controller.abort(Error('零初速搜索已取消'));
                    response.once('close',abort);
                    gravityBusy = true;
                    try { value = await searchGravity(body,controller.signal); }
                    finally { gravityBusy = false; response.removeListener('close',abort); }
                } else if ([combinedArm,combinedThreeArm,JOINT_ARM].includes(body.arm)) {
                    assert.equal(body.geometryFamily, 'rendered', '综合新版 GNN 需要渲染版套装');
                    const controller = new AbortController();
                    const abort = () => controller.abort(Error('综合设计已取消'));
                    response.once('close', abort);
                    try {
                        const searchLayer = input => designCache(input.arm).design(input, () => invoke(request, response, url, input));
                        const searchCombined = input => designCache(input.arm).design(input, () =>
                            designCombinedLayers(input, metadata.renderedSingleLayer, searchLayer, controller.signal));
                        value = body.arm === JOINT_ARM
                            ? await jointFourCache.design(body, () => designJointFour(body, searchCombined, controller.signal))
                            : await searchCombined(body);
                    } finally { response.removeListener('close', abort); }
                } else {
                    const selectedCache = designCache(body.arm);
                    value = body.geometryFamily === 'rendered' ? await selectedCache.design(body, generate) : await generate();
                }
            } else {
                assert.deepEqual(Object.keys(body), ['searchId']);
                const round = loadWebRound(body.searchId);
                const selectedCache = comparisonCache(round.modelId);
                const controller = new AbortController();
                const abort = () => controller.abort(Error("候选仿真已取消"));
                response.once('close',abort);
                try {
                    value = await selectedCache.compare(round, () => compareBullet(round,
                        entry => invoke(request,response,new URL("/api/platform-gnn/scheme",url),
                            {searchId:round.searchId,candidateId:entry.candidateId}),controller.signal));
                } finally { response.removeListener('close',abort); }
            }
            if (!response.destroyed) jsonResponse(response, 200, value);
            return;
        }
        if (request.method === 'POST' && url.pathname === '/api/platform-gnn/scheme') {
            const body = await readJsonBody(request, 16384);
            const round = loadWebRound(body.searchId);
            if (isGravityModel(round.modelId)) {
                assert.deepEqual(Object.keys(body).sort(), ['candidateId','searchId']);
                const entry = round.entries.find(e => e.candidateId===body.candidateId);
                assert(entry,'候选不存在');
                return jsonResponse(response,200,entry.static.scheme);
            }
            return platformWebApi(request,response,url,{jsonResponse,readJsonBody:async()=>body});
        }
        await platformWebApi(request, response, url, {jsonResponse, readJsonBody});
    } catch (error) {
        if (!response.destroyed) jsonResponse(response, 400, {error: error.message});
    }
});
server.requestTimeout = 750000;
server.listen(port, '127.0.0.1', () => console.log('Platform-owned GNN http://127.0.0.1:' + port));
