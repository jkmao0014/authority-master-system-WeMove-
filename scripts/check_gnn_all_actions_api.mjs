import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
const cases = JSON.parse(readFileSync('output/gnn-cache/v1/api-cases.json'));
const rows = [];
async function api(action, body) {
    const response = await fetch('http://127.0.0.1:8000/api/v1/gnn/' + action, {
        method: body ? 'POST' : 'GET', headers: {'content-type': 'application/json'},
        body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(20000)});
    const result = await response.json();
    assert(response.ok && !result.error, JSON.stringify(result));
    return result.data;
}
const model = await api('model');
assert(model.arms.includes('stepwise-all-actions'));
assert.equal(model.renderedAllActions.preScoreModeTruncation, false);
for (const kit of cases) for (const arm of ['stepwise-paired', 'stepwise-all-actions']) {
    const {inventory, geometryFamily, ...input} = kit.input;
    const body = {...input, arm, kit: {id: kit.kitId, version: kit.kitVersion, project_id: kit.projectId}};
    const started = performance.now(), result = await api('design', body);
    const elapsed_ms = performance.now() - started;
    assert(result.cache.hit && result.cachedComparison);
    assert.equal(result.modelId, arm === 'stepwise-all-actions' ? model.renderedAllActions.modelId : model.rendered.modelId);
    assert.equal(result.kit.id, kit.kitId);
    const comparison = await api('compare', {searchId: result.searchId});
    assert(comparison.cache.hit);
    assert.equal(comparison.bestSuccessfulTime_s, result.cachedComparison.bestSuccessfulTime_s);
    assert.equal(comparison.modelId, result.modelId);
    const best = result.entries.find(entry => entry.candidateId === comparison.bestCandidateId);
    assert(best);
    const scheme = await api('scheme', {searchId: result.searchId, candidateId: best.candidateId});
    assert.equal(scheme.kit.id, kit.kitId);
    assert(scheme.instances.length <= 16);
    rows.push({kit: kit.number, arm, elapsed_ms, candidates: result.entries.length,
        bestTime_s: comparison.bestSuccessfulTime_s, searchId: result.searchId});
}
writeFileSync('output/gnn-all-actions/v1/api-verification.json', JSON.stringify({passed: true, cases: rows.length, rows}, null, 2));
console.log(JSON.stringify({passed: true, cases: rows.length,
    maximumCachedRequest_ms: Math.max(...rows.map(row => row.elapsed_ms))}));
