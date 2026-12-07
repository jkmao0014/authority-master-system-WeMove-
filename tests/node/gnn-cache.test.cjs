const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {randomUUID} = require('node:crypto');
const {pathToFileURL} = require('node:url');

const moduleFile = path.resolve(__dirname, '../../algorithms/track_gnn/result-cache.mjs');
const input = () => ({arm: 'stepwise-paired', geometryFamily: 'rendered',
    inventory: {...Object.fromEntries(Array.from({length: 12}, (_, i) => [(i + 1) + '.glb', 1])), '2.glb': 4, 'MK.glb': 1},
    startModel: 'auto', minimumLayers: 1, maxLayers: 4, budget: 64, beamWidth: 4,
    seed: 20261110, cols: 12, rows: 12, lengthMode: 'auto', structureMode: 'auto', allowReuse: true, experimentalConsent: true});

test('all-actions and original searches have separate prediction cache keys', async t => {
    const f = await fixture(t);
    const previous = input(), current = {...previous, arm: 'stepwise-all-actions'};
    assert.notEqual(f.cache.keyFor(previous), f.cache.keyFor(current));
    assert.throws(() => f.cache.keyFor({...previous, arm: 'unsupported'}));
});

async function fixture(t, options = {}) {
    const {createResultCache} = await import(pathToFileURL(moduleFile));
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'wemove-cache-'));
    const directory = path.join(root, 'cache');
    t.after(() => fs.rmSync(root, {recursive: true, force: true}));
    const settings = {root, directory, revision: 'revision-1', modelId: 'model-1', ...options};
    const cache = createResultCache(settings);
    function source() {
        const searchId = randomUUID(), body = input(), {arm, ...raw} = body;
        const result = {searchId, arm, modelId: 'model-1', environmentHash: 'environment-1', entries: [{candidateId: 'candidate-a'}]};
        const round = {...result, input: raw};
        fs.writeFileSync(path.join(root, 'output/platform-web/v1/designs', searchId + '.json'), JSON.stringify(round));
        return {body, result, round};
    }
    const roundFor = result => JSON.parse(fs.readFileSync(path.join(root, 'output/platform-web/v1/designs', result.searchId + '.json')));
    return {root, directory, cache, source, roundFor, restart: () => createResultCache(settings)};
}

function physical(searchId) {
    return {searchId, comparisonId: randomUUID(), modelId: 'model-1', environmentHash: 'environment-1',
        rows: [{candidateId: 'candidate-a', label: {status: 'success', successfulEffectiveMotionTime_s: 0.6}}],
        bestCandidateId: 'candidate-a', bestSuccessfulTime_s: 0.6};
}

test('warm results survive restart and each request gets a distinct persistent round', async t => {
    const f = await fixture(t), s = f.source();
    const comparison = physical(s.result.searchId);
    f.cache.seed(s.body, s.result, s.round, comparison);
    const generate = () => {throw Error('cache should prevent generation');};
    const first = await f.cache.design(s.body, generate);
    const second = await f.restart().design(s.body, generate);
    assert(first.cache.hit && second.cache.hit);
    assert.notEqual(first.searchId, second.searchId);
    assert.notEqual(first.searchId, s.result.searchId);
    assert.deepEqual(f.roundFor(first).entries, s.round.entries);
    assert.equal(first.cachedComparison.searchId, first.searchId);
    assert.equal(first.cachedComparison.cache.sourceSearchId, comparison.searchId);
    assert.equal(first.cachedComparison.cache.sourceComparisonId, comparison.comparisonId);
});

test('concurrent equivalent requests compute once and receive separate round identities', async t => {
    const f = await fixture(t), s = f.source();
    let calls = 0;
    const generate = async () => {calls++; await new Promise(resolve => setTimeout(resolve, 10)); return s.result;};
    const reverse = Object.fromEntries(Object.entries(s.body).reverse());
    reverse.inventory = Object.fromEntries(Object.entries(reverse.inventory).reverse());
    const [first, second] = await Promise.all([f.cache.design(s.body, generate), f.cache.design(reverse, generate)]);
    assert.equal(calls, 1);
    assert.equal(first.cache.hit, false);
    assert.equal(second.cache.hit, true);
    assert.notEqual(first.searchId, second.searchId);
    assert.deepEqual(f.roundFor(first).entries, f.roundFor(second).entries);
});

test('stock, parameters and deployed revision select different cache entries', async t => {
    const f = await fixture(t), body = input(), key = f.cache.keyFor(body);
    for (const change of [{seed: 2}, {budget: 128}, {maxLayers: 3}, {beamWidth: 2}, {startModel: '2.glb'}]) {
        assert.notEqual(f.cache.keyFor({...body, ...change}), key);
    }
    assert.notEqual(f.cache.keyFor({...body, inventory: {...body.inventory, '2.glb': 1, '3.glb': 4}}), key);
    const {createResultCache} = await import(pathToFileURL(moduleFile));
    const next = createResultCache({root: f.root, directory: f.directory, revision: 'revision-2', modelId: 'model-1'});
    assert.notEqual(next.keyFor(body), key);
    assert.throws(() => f.cache.keyFor({...body, budget: 0}));
});

test('expiry and damaged cache files fall back to computation', async t => {
    let time = 1000;
    const f = await fixture(t, {now: () => time, ttlSeconds: 1}), s = f.source();
    f.cache.seed(s.body, s.result, s.round);
    time = 2000;
    let calls = 0;
    const generate = async () => {calls++; return s.result;};
    assert.equal((await f.cache.design(s.body, generate)).cache.hit, false);
    fs.writeFileSync(path.join(f.directory, f.cache.keyFor(s.body) + '.json'), '{invalid');
    assert.equal((await f.cache.design(s.body, generate)).cache.hit, false);
    assert.equal(calls, 2);
});

test('generation errors remain retryable and are excluded from cache', async t => {
    const f = await fixture(t), s = f.source();
    await assert.rejects(f.cache.design(s.body, async () => {throw Error('unavailable');}), /unavailable/);
    assert.equal((await f.cache.design(s.body, async () => s.result)).cache.hit, false);
});

test('a shorter configured lifetime also expires existing entries', async t => {
    let time = 1000;
    const f = await fixture(t, {now: () => time, ttlSeconds: 10}), s = f.source();
    f.cache.seed(s.body, s.result, s.round);
    const {createResultCache} = await import(pathToFileURL(moduleFile));
    const shorter = createResultCache({root: f.root, directory: f.directory, revision: 'revision-1',
        modelId: 'model-1', ttlSeconds: 1, now: () => time});
    time = 2000;
    assert.equal((await shorter.design(s.body, async () => s.result)).cache.hit, false);
});

test('comparison reuse and concurrent comparison preserve physical provenance', async t => {
    const f = await fixture(t), s = f.source();
    f.cache.seed(s.body, s.result, s.round);
    const first = await f.cache.design(s.body, () => {}), second = await f.cache.design(s.body, () => {});
    const a = f.roundFor(first), b = f.roundFor(second);
    let calls = 0;
    const generate = async () => {calls++; await new Promise(resolve => setTimeout(resolve, 10)); return physical(a.searchId);};
    const [one, two] = await Promise.all([f.cache.compare(a, generate), f.cache.compare(b, generate)]);
    assert.equal(calls, 1);
    assert.equal(one.searchId, a.searchId);
    assert.equal(two.searchId, b.searchId);
    assert.equal(two.cache.sourceSearchId, a.searchId);
    assert.equal(one.cache.hit, false);
    assert.equal(two.cache.hit, true);
    assert.equal((await f.restart().compare(b, () => {throw Error('should reuse');})).cache.hit, true);
});

test('execution errors and mismatched comparison candidates are excluded from reuse', async t => {
    const f = await fixture(t), s = f.source(), wrong = physical(s.result.searchId);
    wrong.rows[0].candidateId = 'other';
    f.cache.seed(s.body, s.result, s.round, wrong);
    const value = await f.cache.design(s.body, () => {});
    assert.equal(value.cachedComparison, undefined);
    let calls = 0;
    const generate = async () => {calls++; const comparison = physical(value.searchId); comparison.rows[0].label.status = 'execution-error'; return comparison;};
    await f.cache.compare(f.roundFor(value), generate);
    await f.cache.compare(f.roundFor(value), generate);
    assert.equal(calls, 2);
});
