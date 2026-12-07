const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../..');
const load = name => import(pathToFileURL(path.join(root, name)));

test('training structure groups ignore names, translation and yaw while retaining channel order and models', async () => {
    const {trainingStructureKey} = await load('scripts/lib/gnn-training-structure.mjs');
    const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const yaw = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
    const plan = {entities: [{id: 'a', model: '2', center_mm: [24, -24, 24], r: identity},
        {id: 'b', model: 'MK', center_mm: [72, -24, 24], r: identity}],
        visits: [{id: 'a', input: 'x-:1', output: 'x+:1'}, {id: 'b', input: 'x-:1', output: null}]};
    const moved = {entities: plan.entities.map(body => ({...body, id: body.id + '-renamed',
        center_mm: [-body.center_mm[1] + 144, body.center_mm[0] - 288, body.center_mm[2]], r: yaw})),
        visits: plan.visits.map(visit => ({...visit, id: visit.id + '-renamed'}))};
    assert.equal(trainingStructureKey(plan), trainingStructureKey(moved));
    const changed = structuredClone(plan);
    changed.entities[0].model = '3';
    assert.notEqual(trainingStructureKey(plan), trainingStructureKey(changed));
    const ordered = structuredClone(plan);
    ordered.visits.reverse();
    assert.notEqual(trainingStructureKey(plan), trainingStructureKey(ordered));
});

test('bend insertion rotates the actual suffix and preserves every port join and stock count', async () => {
    const {extendValidatedRoute} = await load('scripts/lib/gnn-local-extension.mjs');
    const library = 'algorithms/track_gnn/scripts/lib/';
    const {webForwardModes, nativeKit, finishWebCandidate} = await load(library + 'rendered-pose3d-web-search-v5.mjs');
    const {worldPort} = await load(library + 'rendered-two-layer-plans-v1.mjs');
    const {installExactQueryCache} = await load(library + 'rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const inventory = Object.fromEntries([...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'].map(model => [model + '.glb', 1]));
    inventory['5.glb'] = 4;
    const input = {geometryFamily: 'rendered', inventory,
        startModel: 'auto', minimumLayers: 1, maxLayers: 1, budget: 64, beamWidth: 4,
        seed: 20261118, cols: 12, rows: 12, lengthMode: 'auto', structureMode: 'auto', allowReuse: true, experimentalConsent: true};
    const mode = webForwardModes().find(value => value.model === '2' && value.kind === 'straight'
        && value.ip[2] === 24 && value.op[2] === 24 && value.inormal[2] === 0 && value.onormal[2] === 0);
    const body = {id: 'start', model: '2', center_mm: [264, -264, 24], r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
    const nativeInventory = Object.fromEntries(Object.entries(inventory).map(([model, count]) => [model.replace('.glb', ''), count]));
    const initial = finishWebCandidate({inventory: nativeInventory, entities: [body],
        visits: [{id: body.id, input: mode.input, output: mode.output, witness: mode.localPoints, kind: mode.kind}]},
    nativeKit(input), {cols: 12, rows: 12, maxLayers: 1});
    const parent = {candidateId: 'parent', environmentHash: 'test', static: {plan: initial.plan, scheme: initial.scheme}};
    const snapshot = structuredClone(parent);
    const children = extendValidatedRoute(parent, input, {allowTurns: true}).candidates
        .filter(child => child.localExtension.suffixYaw_quarterTurns % 2 === 1);
    assert(children.length > 0);
    assert.deepEqual(parent, snapshot);
    for (const child of children) {
        assert.equal(child.prediction.used['2'], 1);
        assert.equal(child.prediction.used[child.localExtension.insertedModel], 1);
        assert.equal(child.prediction.totalEntities, 3);
        const plan = child.static.plan;
        for (let index = 1; index < plan.visits.length; index++) {
            const previous = plan.visits[index - 1], current = plan.visits[index];
            const a = worldPort(plan.entities.find(body => body.id === previous.id), previous.output);
            const b = worldPort(plan.entities.find(body => body.id === current.id), current.input);
            assert(Math.hypot(...a.position_mm.map((value, axis) => value - b.position_mm[axis])) < .00002);
            assert(Math.hypot(...a.normal.map((value, axis) => value + b.normal[axis])) < .00002);
        }
    }
});
