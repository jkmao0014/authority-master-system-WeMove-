const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../..');
const extension = import(pathToFileURL(path.join(root, 'scripts/lib/gnn-local-extension.mjs')));
const library = name => import(pathToFileURL(path.join(root, 'algorithms/track_gnn/scripts/lib', name)));
const entity = (id, x, y, z) => ({id, center_mm: [x, y, z]});

test('insertion partitions retain each side and its actual bearing prerequisites', async () => {
    const {partitionAtCut} = await extension;
    const a = entity('a', 24, -24, 72), b = entity('b', 72, -24, 24), end = entity('finish', 120, -24, 24);
    const support = entity('support', 24, -24, 24);
    const split = partitionAtCut({entities: [a, support, b, end], visits: [{id: 'a'}, {id: 'b'}, {id: 'finish'}]}, 1);
    assert.deepEqual(split.prefix, [a, support]);
    assert.deepEqual(split.suffix, [b, end]);
});

test('a reused physical body spanning a cut is preserved by excluding that cut', async () => {
    const {partitionAtCut} = await extension;
    const plan = {entities: [entity('a', 24, -24, 24), entity('b', 72, -24, 24), entity('finish', 120, -24, 24)],
        visits: [{id: 'a'}, {id: 'b'}, {id: 'a'}, {id: 'finish'}]};
    assert.equal(partitionAtCut(plan, 1), null);
    assert.equal(partitionAtCut(plan, 2), null);
    assert(partitionAtCut(plan, 3));
});

test('shared load bearing bodies cannot move with only the suffix', async () => {
    const {partitionAtCut} = await extension;
    const plan = {entities: [entity('a', 24, -24, 72), entity('b', 24, -24, 120), entity('support', 24, -24, 24)],
        visits: [{id: 'a'}, {id: 'b'}]};
    assert.equal(partitionAtCut(plan, 1), null);
});

test('real catalog insertions preserve the parent, stock, endpoints and unique body identities', async () => {
    const {extendValidatedRoute} = await extension;
    const {webForwardModes, nativeKit, finishWebCandidate} = await library('rendered-pose3d-web-search-v5.mjs');
    const {worldPort} = await library('rendered-two-layer-plans-v1.mjs');
    const {installExactQueryCache} = await library('rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const input = {geometryFamily: 'rendered', inventory: {'1.glb': 1, '2.glb': 14, 'MK.glb': 1},
        startModel: 'auto', minimumLayers: 1, maxLayers: 1, budget: 64, beamWidth: 4,
        seed: 20261110, cols: 12, rows: 12, lengthMode: 'auto', structureMode: 'auto', allowReuse: true, experimentalConsent: true};
    const mode = webForwardModes().find(mode => mode.model === '2' && mode.kind === 'straight'
        && mode.ip[2] === 24 && mode.op[2] === 24 && mode.inormal[2] === 0 && mode.onormal[2] === 0);
    assert(mode);
    const start = {id: 'start', model: mode.model, center_mm: [264, -264, 24], r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
    const candidate = finishWebCandidate({inventory: {'1': 1, '2': 14, MK: 1}, entities: [start],
        visits: [{id: start.id, input: mode.input, output: mode.output, witness: mode.localPoints, kind: mode.kind}]},
    nativeKit(input), {cols: 12, rows: 12, maxLayers: 1});
    assert(candidate);
    const parent = {candidateId: 'test-parent', environmentHash: 'test-environment',
        static: {plan: candidate.plan, scheme: candidate.scheme}};
    const snapshot = structuredClone(parent);
    const children = extendValidatedRoute(parent, input).candidates;
    assert(children.length);
    assert.deepEqual(parent, snapshot);
    for (const child of children) {
        assert.equal(child.prediction.functionalEntities, 3);
        assert.equal(child.prediction.totalEntities, 3);
        assert.equal(child.prediction.used['2'], 2);
        assert.equal(child.static.scheme.ball.initial_speed_mps, .85);
        assert.deepEqual(child.static.plan.entities.find(body => body.id === 'start').center_mm, start.center_mm);
        const plan = child.static.plan;
        for (let index = 1; index < plan.visits.length; index++) {
            const previous = plan.visits[index - 1], current = plan.visits[index];
            const from = worldPort(plan.entities.find(body => body.id === previous.id), previous.output);
            const to = worldPort(plan.entities.find(body => body.id === current.id), current.input);
            assert(Math.hypot(...from.position_mm.map((value, axis) => value - to.position_mm[axis])) < .00002);
            assert.deepEqual(from.normal.map(value => value === 0 ? 0 : -value), to.normal.map(value => value === 0 ? 0 : value));
        }
    }
    const grandchildren = extendValidatedRoute(children[0], input).candidates;
    assert(grandchildren.length);
    for (const child of grandchildren) {
        assert.equal(child.prediction.functionalEntities, 4);
        assert.equal(new Set(child.static.plan.entities.map(body => body.id)).size, 4);
    }
});
