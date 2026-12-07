const test = require('node:test');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const library = path.resolve(__dirname, '../../algorithms/track_gnn/scripts/lib');
const load = name => import(pathToFileURL(path.join(library, name)));
const state = count => ({visits: Array.from({length: count}, (_, index) => ({id: String(index)}))});

test('candidate retention preserves medium-length score leaders before adding long counts', async () => {
    const {retainCoverageResult} = await load('rendered-pose3d-web-search-v10.mjs');
    const inventory = Object.fromEntries([...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'].map(name => [name + '.glb', 1]));
    inventory['9.glb'] = 4;
    const input = {geometryFamily: 'rendered', inventory, startModel: 'auto', minimumLayers: 1, maxLayers: 1,
        budget: 64, beamWidth: 4, seed: 20261110, cols: 12, rows: 12,
        lengthMode: 'auto', structureMode: 'auto', allowReuse: true, experimentalConsent: true};
    const candidate = (count, score) => ({key: String(count), prediction: {score}, staticLength_mm: count * 48,
        candidate: {plan: {entities: Array.from({length: count}, (_, index) => ({id: String(index), model: '9', center_mm: [24, -24, 24]})),
            visits: Array.from({length: count}, (_, index) => ({id: String(index)}))}}});
    const result = {searches: [{layers: 1, candidates: [candidate(8, .9), candidate(7, .8), candidate(6, .7),
        candidate(14, .01), candidate(13, .02), candidate(12, .03), candidate(11, .04)]}], diagnostics: {expanded: 64}};
    const snapshot = structuredClone(result), selected = retainCoverageResult(result, input);
    assert.deepEqual(selected.entries.map(row => row.functionalEntities), [8, 14, 7, 6, 13, 12]);
    assert.deepEqual(result, snapshot);
    assert.equal(selected.diagnostics.expanded, 64);
});

test('depth frontier preserves score-best members at each physical count and explores score periodically', async () => {
    const {createDepthFrontier} = await load('rendered-coverage-search-policy-v1.mjs');
    const frontier = createDepthFrontier(1);
    const nodes = [{key: 'short', state: state(2), priority: 9}, {key: 'long', state: state(5), priority: 1},
        {key: 'inferior-long', state: state(5), priority: 0}];
    assert.deepEqual(frontier.retain(nodes).map(node => node.key), ['long', 'short']);
    for (let index = 0; index < 3; index++) assert.equal(frontier.take([...nodes]).key, 'long');
    assert.equal(frontier.take([...nodes]).key, 'short');
});

test('coverage scheduler warms every root and concentrates remaining work in layer bursts within total budget', async () => {
    const {advanceCoverageFrontiers} = await load('rendered-coverage-search-policy-v1.mjs');
    const sessions = [];
    for (const layer of [1, 2]) for (const index of [0, 1]) {
        let expanded = 0;
        sessions.push({seed: {layers: layer, index}, session: {
            expanded: () => expanded, hasFrontier: () => true,
            advance: async count => {expanded += count;},
            frontierSummary: () => ({maximumRetainedFunctionalCount: expanded + 1, deepestPriority: index ? 0 : 1})}});
    }
    const result = await advanceCoverageFrontiers(sessions, 20);
    assert.equal(result.expanded, 20);
    assert.equal(result.warmupExpanded, 4);
    assert.deepEqual(sessions.map(row => row.session.expanded()), [9, 1, 9, 1]);
    assert.deepEqual(result.expandedByLayer, {1: 10, 2: 10});
});

test('unused work from exhausted frontiers is available to remaining layers', async () => {
    const {advanceCoverageFrontiers} = await load('rendered-coverage-search-policy-v1.mjs');
    const sessions = [1, 2].map(layer => {
        let expanded = 0;
        return {seed: {layers: layer, index: 0}, session: {
            expanded: () => expanded, hasFrontier: () => layer === 2 || expanded < 1,
            advance: async count => {expanded += layer === 1 ? Math.min(count, 1 - expanded) : count;},
            frontierSummary: () => ({maximumRetainedFunctionalCount: expanded + 1, deepestPriority: 0})}};
    });
    const result = await advanceCoverageFrontiers(sessions, 9);
    assert.equal(result.expanded, 9);
    assert.deepEqual(result.expandedByLayer, {1: 1, 2: 8});
});

test('all aligned mode search includes the legal number12 orientation beyond the old twelve-mode cutoff', async () => {
    const {webForwardModes} = await load('rendered-pose3d-web-search-v5.mjs');
    const {alignedModes, appendForwardVariants} = await load('rendered-forward-pose3d-v3.mjs');
    const {createSearchSession} = await load('rendered-resumable-pose3d-search-v1.mjs');
    const {modePortfolio, stateKey} = await load('rendered-pose3d-search-v2.mjs');
    const {installExactQueryCache} = await load('rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const modes = webForwardModes(), rotation = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
    const inventory = Object.fromEntries([...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'].map(name => [name, 1]));
    inventory['4'] = 2; inventory['9'] = 3;
    const first = modes.find(mode => mode.model === '10' && JSON.stringify(mode.r) === JSON.stringify(rotation)
        && mode.input === 'y-:2' && mode.output === 'y+:1');
    let current = {inventory, entities: [{id: 'start', model: '10', center_mm: [312, -312, 24],
        r: first.r, quaternion_xyzw: first.quaternion_xyzw}],
        visits: [{id: 'start', input: first.input, output: first.output, kind: first.kind, witness: first.localPoints}]};
    for (let index = 0; index < 2; index++) {
        const proposal = alignedModes(current, modes).find(row => row.entity.model === '9'
            && JSON.stringify(row.entity.r) === JSON.stringify(rotation)
            && row.visit.input === 'y-:2' && row.visit.output === 'y+:1');
        current = appendForwardVariants(current, proposal, modes, {maximumVariants: 3, maximumSupportPops: 48})[0].state;
    }
    const all = alignedModes(current, modes);
    const reference = all.find(row => row.entity.model === '12' && row.visit.input === 'x-:1'
        && row.visit.output === 'x+:2' && JSON.stringify(row.entity.r) === '[[0,1,0],[-1,0,0],[0,0,1]]');
    assert(reference);
    assert(!modePortfolio(all, 12).includes(reference));
    const session = createSearchSession(current, {}, modes, {arm: 'gnn',
        score: async items => items.map(() => ({score: 0})),
        budget: {modesPerExpansion: modes.length, maximumVisits: 64, beam: 4, bearingVariants: 3, supportPops: 48},
        dependencies: {finish: () => null, decision: () => ({}), key: stateKey}});
    await session.advance(1);
    const result = await session.result();
    assert.equal(result.counts.modePruned, 0);
    assert(result.events[0].children.some(row => row.modeId === reference.modeId));
});
