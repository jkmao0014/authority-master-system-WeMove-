const test = require('node:test');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const load = () => import(pathToFileURL(path.resolve(__dirname, '../../scripts/lib/gnn-reference-trace.mjs')));

test('reference trace distinguishes immediate beam rejection from unspent frontier', async () => {
    const {traceReferenceBranch} = await load();
    const row = {rootIndex: 0, layers: 1, candidates: [], events: [{expansion: 1, stateKey: 'a', visits: 1,
        children: [{key: 'b'}], keptKeys: ['b']}]};
    assert.equal(traceReferenceBranch([row], ['a', 'b'], 'route', []).firstDivergence.stage, 'not-expanded-within-budget');
    row.events[0].keptKeys = [];
    assert.equal(traceReferenceBranch([row], ['a', 'b'], 'route', []).firstDivergence.stage, 'beam-pruned');
});

test('later beam eviction is traced to its first removal', async () => {
    const {traceReferenceBranch} = await load();
    const row = {candidates: [], events: [
        {expansion: 1, stateKey: 'a', children: [{key: 'b'}], keptKeys: ['b']},
        {expansion: 2, stateKey: 'other', children: [], keptKeys: []}]};
    const result = traceReferenceBranch([row], ['a', 'b'], 'route', []);
    assert.equal(result.firstDivergence.stage, 'beam-pruned');
    assert.equal(result.firstDivergence.expansion, 2);
});

test('terminal archive takes precedence over beam pruning of its final partial child', async () => {
    const {traceReferenceBranch} = await load();
    const row = {candidates: [{key: 'route'}], events: [
        {expansion: 1, stateKey: 'a', children: [{key: 'b'}], keptKeys: []}]};
    assert.equal(traceReferenceBranch([row], ['a', 'b'], 'route', ['route']).firstDivergence.stage, 'reference-retained');
    assert.equal(traceReferenceBranch([row], ['a', 'b'], 'route', []).firstDivergence.stage, 'complete-but-not-retained');
});
