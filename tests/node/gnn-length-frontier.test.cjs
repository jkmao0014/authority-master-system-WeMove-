const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const library = path.resolve(__dirname, '../../algorithms/track_gnn/scripts/lib');
const frontierModule = import(pathToFileURL(path.join(library, 'rendered-functional-count-frontier-v1.mjs')));
const searchModule = import(pathToFileURL(path.join(library, 'rendered-resumable-pose3d-search-v1.mjs')));
function node(key, count, priority) {
    const entities = Array.from({length: count}, (_, index) => ({id: 'body-' + index}));
    return {key, priority, state: {entities, visits: entities.map(entity => ({id: entity.id}))}};
}

test('progress counts each visited physical body once and excludes unused supports', async () => {
    const {functionalCount} = await frontierModule;
    assert.equal(functionalCount({entities: [{id: 'support'}, {id: 'track'}],
        visits: [{id: 'track', input: 'upper'}, {id: 'track', input: 'lower'}]}), 1);
});

test('each functional count retains its own bounded, deterministically scored beam', async () => {
    const {createFunctionalFrontier} = await frontierModule;
    const policy = createFunctionalFrontier(2);
    const nodes = [node('short-c', 2, .8), node('short-b', 2, .9), node('short-a', 2, .9),
        node('long-a', 8, .1), node('long-b', 8, .05), node('long-c', 8, .01)];
    const kept = policy.retain(nodes);
    assert.deepEqual(kept.map(item => item.key), ['long-a', 'long-b', 'short-a', 'short-b']);
    assert.deepEqual(policy.summary(kept).retainedByCount, {2: 2, 8: 2});
    assert.deepEqual(policy.retain([...nodes].reverse()).map(item => item.key), kept.map(item => item.key));
});

test('expansion cycles across retained lengths even with high scoring short states', async () => {
    const {createFunctionalFrontier} = await frontierModule;
    const policy = createFunctionalFrontier(2);
    const kept = policy.retain([node('short-a', 2, .99), node('short-b', 2, .98),
        node('medium-a', 4, .5), node('medium-b', 4, .4), node('long-a', 8, .1), node('long-b', 8, .05)]);
    assert.deepEqual(Array.from({length: 6}, () => policy.take(kept).state.visits.length), [8, 4, 2, 8, 4, 2]);
});

test('low scored longer branch survives and produces a complete longer candidate', async () => {
    const {createFunctionalFrontier} = await frontierModule;
    const {createSearchSession} = await searchModule;
    const graph = {
        root: {...node('root', 2, 0).state, key: 'root'},
        repeatA: {...node('repeatA', 2, .9).state, key: 'repeatA'},
        repeatB: {...node('repeatB', 2, .8).state, key: 'repeatB'},
        longer: {...node('longer', 3, .1).state, key: 'longer'},
        complete: {...node('complete', 4, .05).state, key: 'complete'}
    };
    const edges = {root: [['repeatA', .9], ['repeatB', .8], ['longer', .1]], longer: [['complete', .05]]};
    const dependencies = {
        align: state => (edges[state.key] ?? []).map(([key, score]) => ({modeId: key,
            entity: {model: key, center_mm: [24, -24, 24]}, target: key, score})),
        append: (state, proposal) => [{state: graph[proposal.target], action: {score: proposal.score}}],
        finish: state => state.key === 'complete' ? {plan: state} : null,
        key: state => state.key,
        decision: (state, action) => action,
        route: candidate => candidate.plan,
        candidateKey: candidate => candidate.plan.key,
        physicalKey: candidate => candidate.plan.key,
        length: state => state.visits.length
    };
    const settings = {arm: 'gnn', score: async items => items.map(item => ({score: item.input.score ?? .2})),
        budget: {beam: 2, maximumVisits: 64, modesPerExpansion: 12}, dependencies};
    const previous = createSearchSession(graph.root, {}, [], settings);
    await previous.advance(4);
    assert.equal((await previous.result()).candidates.length, 0);
    const current = createSearchSession(graph.root, {}, [], {...settings,
        dependencies: {...dependencies, frontierPolicy: createFunctionalFrontier(2)}});
    await current.advance(4);
    const result = await current.result();
    assert.deepEqual(result.candidates.map(candidate => candidate.key), ['complete']);
    assert.equal(result.counts.expanded, 4);
    assert(result.events.some(event => event.stateKey === 'longer'));
    current.setFrontierPolicy(createFunctionalFrontier(1));
    assert.equal(current.expanded(), 4);
    assert.deepEqual(current.candidateKeys(), ['complete']);
});

test('complete candidate slots cover active lengths while preserving the GNN score best', async () => {
    const {selectFunctionalCandidates} = await frontierModule;
    const candidate = (key, active, support, score) => ({key, functionalEntities: active,
        totalEntities: active + support, supportEntities: support, staticLength_mm: active * 48, prediction: {score}});
    const rows = [candidate('score-best', 3, 0, .99), candidate('support-heavy', 4, 10, .9),
        candidate('long', 12, 0, .1), candidate('medium', 8, 2, .5), candidate('same-length', 8, 0, .4)];
    assert.deepEqual(selectFunctionalCandidates(rows, 3).map(item => item.key), ['score-best', 'long', 'medium']);
    assert.equal(new Set(selectFunctionalCandidates(rows, 6).map(item => item.key)).size, 5);
    assert.deepEqual(selectFunctionalCandidates(rows, 0), []);
});

test('continuation balances layers and respects the total node budget', async () => {
    const {continueLayerFrontiers} = await frontierModule;
    const sessions = [1, 2, 3, 4].flatMap(layer => [0, 1].map(index => {
        let count = 0;
        return {seed: {layers: layer, index}, session: {
            hasFrontier: () => true, expanded: () => count,
            frontierSummary: () => ({maximumRetainedFunctionalCount: index === 1 ? 8 : 2}),
            advance: async budget => {assert.equal(budget, 1); count++;}
        }};
    }));
    const result = await continueLayerFrontiers(sessions, 9);
    assert.equal(result.expanded, 9);
    assert.equal(result.remaining, 0);
    assert.deepEqual(result.expandedByLayer, {1: 3, 2: 2, 3: 2, 4: 2});
    assert(sessions.filter(row => row.seed.index === 0).every(row => row.session.expanded() === 0));
});

test('a larger search preserves its initial candidate portfolio while adding long routes', async () => {
    const {selectFunctionalCandidates} = await frontierModule;
    const candidate = count => ({key: String(count), functionalEntities: count,
        staticLength_mm: count * 48, prediction: {score: count / 16}});
    const baseline = [candidate(7), candidate(8), candidate(6), candidate(5)];
    const rows = [...baseline, candidate(10), candidate(12), candidate(14), candidate(15)];
    const retained = selectFunctionalCandidates(rows, 6, baseline);
    assert.deepEqual(retained.slice(0, 4), baseline);
    assert.deepEqual(retained.slice(4).map(item => item.functionalEntities), [15, 14]);
});
