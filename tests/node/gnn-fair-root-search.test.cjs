const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../..');
const load = file => import(pathToFileURL(path.join(root, file)));

test('root allocation reaches every live root without exceeding a partial-round budget', async () => {
    const {advanceFairRoots} = await load('scripts/lib/gnn-fair-root-search.mjs');
    const rows = [1, 2, 3, 4].flatMap(layer => [0, 1].map(index => {
        let count = 0;
        return {seed: {layers: layer, index}, session: {
            hasFrontier: () => true, expanded: () => count,
            advance: async n => {assert.equal(n, 1); count++;}
        }};
    }));
    const first = await advanceFairRoots(rows, 9);
    assert.equal(first.expanded, 9);
    assert.deepEqual(rows.map(row => row.session.expanded()), [2, 1, 1, 1, 1, 1, 1, 1]);
    const next = await advanceFairRoots(rows, 119);
    assert.equal(next.expanded, 119);
    assert(rows.every(row => row.session.expanded() === 16));
});

test('exhausted roots release their quota and zero budget does no work', async () => {
    const {advanceFairRoots} = await load('scripts/lib/gnn-fair-root-search.mjs');
    const rows = [1, 4, 100].map(limit => {
        let count = 0;
        return {seed: {layers: 1}, session: {hasFrontier: () => count < limit,
            expanded: () => count, advance: async () => count++}};
    });
    assert.equal((await advanceFairRoots(rows, 0)).expanded, 0);
    const result = await advanceFairRoots(rows, 12);
    assert.equal(result.expanded, 12);
    assert.deepEqual(rows.map(row => row.session.expanded()), [1, 4, 7]);
});

test('a pending second-choice short prefix is tried before a deeper high-score branch can erase it', async () => {
    const {createSearchSession} = await load('algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs');
    const {createFunctionalFrontier} = await load('algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs');
    const state = (key, count, score) => ({key, score,
        entities: Array.from({length: count}, (_, i) => ({id: 'e' + i})),
        visits: Array.from({length: count}, (_, i) => ({id: 'e' + i}))});
    const graph = {root: state('root', 1, 0), fast2: state('fast2', 2, .9), target2: state('target2', 2, .8),
        fast3: state('fast3', 3, .95), fast4a: state('fast4a', 4, .99), fast4b: state('fast4b', 4, .98),
        goal: state('goal', 3, .1)};
    const edges = {root: ['fast2', 'target2'], fast2: ['fast3'], fast3: ['fast4a', 'fast4b'], target2: ['goal']};
    async function run(early) {
        const session = createSearchSession(graph.root, {}, [], {arm: 'gnn',
            score: async items => items.map(item => ({score: item.input.score})),
            budget: {beam: 2, modesPerExpansion: 12, maximumVisits: 64},
            dependencies: {frontierPolicy: early ? createFunctionalFrontier(2) : undefined,
                align: s => (edges[s.key] ?? []).map(key => ({modeId: key, entity: {center_mm: [24, -24, 24]}, key})),
                append: (s, p) => [{state: graph[p.key], action: {score: graph[p.key].score}}],
                finish: s => s.key === 'goal' ? {plan: s} : null,
                key: s => s.key, decision: (s, action) => action,
                route: candidate => candidate.plan, candidateKey: candidate => candidate.plan.key,
                physicalKey: candidate => candidate.plan.key, length: s => s.visits.length}});
        await session.advance(4);
        return session.result();
    }
    const previous = await run(false), current = await run(true);
    assert(!previous.events.some(event => event.stateKey === 'target2'));
    assert(current.events.some(event => event.stateKey === 'target2'));
    assert.deepEqual(current.candidates.map(candidate => candidate.key), ['goal']);
});
