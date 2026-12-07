import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';

const directory = resolve(process.argv[2]);
const cases = JSON.parse(readFileSync(resolve(directory, 'cases.json')));
const original = process.env.GNN_ORIGINAL_URL || 'http://127.0.0.1:8091';
const migrated = process.env.GNN_MIGRATED_URL || 'http://127.0.0.1:8092';
const save = (name, value) => writeFileSync(resolve(directory, name), JSON.stringify(value, null, 2) + '\n');
async function request(base, action, body) {
    const response = await fetch(base + '/api/platform-gnn/' + action, {
        method: body ? 'POST' : 'GET', headers: {'content-type': 'application/json'},
        body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(740000)
    });
    const value = await response.json();
    assert(response.ok && !value.error, JSON.stringify({base, action, status: response.status, error: value.error}));
    return value;
}
async function cached(name, base, action, body) {
    const file = resolve(directory, name);
    if (existsSync(file)) return JSON.parse(readFileSync(file));
    const value = await request(base, action, body);
    save(name, value);
    return value;
}
const [oldModel, newModel] = await Promise.all([request(original, 'model'), request(migrated, 'model')]);
assert.notEqual(oldModel.runtime?.owner, 'platform', '对照端口需要连接迁移前的原项目服务');
const {runtime, ...model} = newModel;
assert.notEqual(oldModel.runtime?.owner, 'platform', 'The reference endpoint must run the original project service');
assert.equal(runtime.owner, 'platform');
assert.deepEqual(model, oldModel);
save('metadata-check.json', {passed: true, runtime, modelId: model.rendered.modelId});
const results = [];
for (const selected of cases) {
    const begin = performance.now(), prefix = 'kit-' + String(selected.number).padStart(2, '0');
    const [before, after] = await Promise.all([
        cached(prefix + '-original-design.json', original, 'design', selected.input),
        cached(prefix + '-platform-design.json', migrated, 'design', selected.input)
    ]);
    assert.deepEqual(after.entries, before.entries, prefix + ' generated candidates or scores changed');
    assert.equal(after.environmentHash, before.environmentHash);
    assert.deepEqual(after.diagnostics.layerCounts, before.diagnostics.layerCounts);
    console.log(JSON.stringify({phase: 'design-matched', kit: selected.number, candidates: after.entries.length}));
    const [oldComparison, newComparison] = await Promise.all([
        cached(prefix + '-original-comparison.json', original, 'compare', {searchId: before.searchId}),
        cached(prefix + '-platform-comparison.json', migrated, 'compare', {searchId: after.searchId})
    ]);
    const rows = comparison => comparison.rows.map(({productionParity, ...row}) => {
        assert(productionParity?.passed || row.label.status === 'execution-error');
        assert.notEqual(row.label.status, 'execution-error', prefix + ' simulation failed to execute');
        return row;
    });
    assert.deepEqual(rows(newComparison), rows(oldComparison), prefix + ' physical comparison changed');
    assert.equal(newComparison.bestCandidateId, oldComparison.bestCandidateId);
    assert.deepEqual(newComparison.bestPhysical, oldComparison.bestPhysical);
    if (newComparison.bestCandidateId) {
        const [beforeScheme, afterScheme] = await Promise.all([
            request(original, 'scheme', {searchId: before.searchId, candidateId: oldComparison.bestCandidateId}),
            request(migrated, 'scheme', {searchId: after.searchId, candidateId: newComparison.bestCandidateId})
        ]);
        assert.deepEqual(afterScheme, beforeScheme);
        save(prefix + '-best-scheme.json', afterScheme);
    }
    const row = {number: selected.number, candidates: after.entries.length,
        layerCounts: after.diagnostics.layerCounts, physicalRuns: newComparison.physicsRuns,
        successfulCandidates: newComparison.successfulCandidates, bestTime_s: newComparison.bestSuccessfulTime_s,
        beforeSearchId: before.searchId, afterSearchId: after.searchId,
        candidatesAndScoresMatched: true, physicalResultsAndReplayMatched: true,
        exportedSchemeMatched: Boolean(newComparison.bestCandidateId), wall_s: (performance.now() - begin) / 1000};
    results.push(row);
    save('parity-progress.json', results);
    console.log(JSON.stringify({phase: 'kit-matched', ...row}));
}
save('parity-result.json', {passed: true, modelId: model.rendered.modelId, runtime, cases: results.length,
    budget: 64, layers: [1, 2, 3, 4], seed: 20261110, rows: results});
console.log(JSON.stringify({finished: true, kits: results.length, directory}));
