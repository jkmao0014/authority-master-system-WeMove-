import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const root = resolve('.'), directory = resolve(root, 'output/gnn-cache/v1');
const evidence = resolve(process.argv[2]);
const cases = JSON.parse(readFileSync(resolve(directory, 'api-cases.json')));
const base = process.env.GNN_CACHE_API_URL || 'http://127.0.0.1:8100';
async function api(action, body) {
    const response = await fetch(base + '/api/v1/gnn/' + action, {
        method: body ? 'POST' : 'GET', headers: {'content-type': 'application/json'},
        body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(10000)
    });
    const value = await response.json();
    assert(response.ok && !value.error, JSON.stringify({action, status: response.status, value}));
    return value.data;
}
const model = await api('model');
assert.equal(model.cachePolicy.ttlSeconds, 604800);
const rows = [];
for (const selected of cases) {
    const {inventory, geometryFamily, ...input} = selected.input;
    const body = {...input, kit: {id: selected.kitId, version: selected.kitVersion, project_id: selected.projectId}};
    const start = performance.now(), first = await api('design', body), firstMs = performance.now() - start;
    const repeat = performance.now(), second = await api('design', body), repeatMs = performance.now() - repeat;
    assert(first.cache.hit && second.cache.hit);
    assert.notEqual(first.searchId, second.searchId);
    assert.deepEqual(first.entries, second.entries);
    assert.equal(second.kit.id, selected.kitId);
    assert.equal(second.cachedComparison.searchId, second.searchId);
    assert(new Date(second.cache.expiresAt).getTime() > Date.now());
    const prefix = 'kit-' + String(selected.number).padStart(2, '0');
    const original = JSON.parse(readFileSync(resolve(evidence, prefix + '-platform-design.json')));
    const expected = JSON.parse(readFileSync(resolve(evidence, prefix + '-platform-comparison.json')));
    assert.deepEqual(second.entries, original.entries);
    const comparison = await api('compare', {searchId: second.searchId});
    assert(comparison.cache.hit);
    assert.deepEqual(comparison.rows, expected.rows);
    assert.equal(comparison.bestCandidateId, expected.bestCandidateId);
    assert.equal(comparison.cache.sourceSearchId, expected.searchId);
    const scheme = await api('scheme', {searchId: second.searchId, candidateId: comparison.bestCandidateId});
    assert.equal(scheme.kit.id, selected.kitId);
    assert(scheme.instances.length <= 16);
    rows.push({number: selected.number, candidates: second.entries.length, firstMs, repeatMs,
        firstSearchId: first.searchId, secondSearchId: second.searchId, distinctRoundIds: true,
        comparisonHit: true, schemeKitMatched: true, expiresAt: second.cache.expiresAt});
}
const result = {passed: true, base, cases: rows.length, ttlSeconds: model.cachePolicy.ttlSeconds,
    maximumMs: Math.max(...rows.flatMap(row => [row.firstMs, row.repeatMs])), rows};
writeFileSync(resolve(directory, 'api-result.json'), JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify({passed: true, cases: rows.length, maximumMs: result.maximumMs}));
