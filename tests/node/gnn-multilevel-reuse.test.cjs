const test = require('node:test');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const fs = require('node:fs');
const library = path.resolve(__dirname, '../../algorithms/track_gnn/scripts/lib');
const load = name => import(pathToFileURL(path.join(library, name)));
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const body = (id, model, center_mm) => ({id, model, center_mm, r: identity, quaternion_xyzw: [0, 0, 0, 1]});

test('a shared physical body has two ordered height passages and consumes one inventory item', async () => {
    const {passageUsage} = await load('rendered-multilevel-reuse-v1.mjs');
    const plan = {entities: [body('carrier', '3', [24, -24, 24]), body('shared', '2', [24, -24, 72]),
        body('other', '4', [72, -24, 72])], visits: [
        {id: 'shared', input: 'x-:2', output: 'x+:2'}, {id: 'other', input: 'x-:2', output: 'x+:2'},
        {id: 'shared', input: 'x+:1', output: 'x-:1'}]};
    const usage = passageUsage(plan);
    assert.equal(usage.physicalBodies, 3);
    assert.equal(usage.visitedBodies, 2);
    assert.equal(usage.passageVisits, 3);
    assert.equal(usage.reusedBodies, 1);
    assert.equal(usage.upperThenLowerBodies, 1);
    assert.equal(usage.functionalBearingBodies, 1);
    assert.equal(usage.routeLayers, 1);
});

test('different ports at the same height do not count as upper-to-lower reuse', async () => {
    const {passageUsage} = await load('rendered-multilevel-reuse-v1.mjs');
    const plan = {entities: [body('shared', '4', [24, -24, 24])], visits: [
        {id: 'shared', input: 'x-:2', output: 'x+:2'}, {id: 'shared', input: 'y-:1', output: 'y+:1'}]};
    assert.equal(passageUsage(plan).reusedBodies, 1);
    assert.equal(passageUsage(plan).upperThenLowerBodies, 0);
});

test('a real functional bearing groove can close the bottom channel of the upper block', async () => {
    const {inspectAssembledChannel} = await load('rendered-supported-groove-policy-v1.mjs');
    const {inspectGravityChannel} = await load('rendered-gravity-channel-policy-v1.mjs');
    const upper = body('upper', '3', [120, -120, 72]), lower = body('lower', '2', [120, -120, 24]);
    const visit = {input: 'x-:1', output: 'x+:1', witness: [[-24, 0, -24], [24, 0, -24]]};
    assert.equal(inspectGravityChannel(upper, visit).allowed, false);
    const covered = inspectAssembledChannel([upper, lower], upper, visit);
    assert.equal(covered.allowed, true);
    assert(covered.floors.every(floor => floor.provider === lower.id));
    assert.equal(inspectAssembledChannel([upper], upper, visit).allowed, false);
    assert.equal(inspectAssembledChannel([upper, {...lower, model: '1'}], upper, visit).allowed, false);
    const interiorSwitch = {input: 'x-:1', output: 'z-:1', witness: [[-24, 0, -24], [0, 0, -24]]};
    assert.equal(inspectAssembledChannel([upper, lower], upper, interiorSwitch).allowed, false);
});

test('normal forward expansion has access to original certified split channels', async () => {
    const {multiLevelModes} = await load('rendered-multilevel-reuse-v1.mjs');
    const {webForwardModes} = await load('rendered-pose3d-web-search-v5.mjs');
    const all = multiLevelModes(), original = webForwardModes();
    assert(all.length > original.length);
    assert(original.every(mode => all.some(candidate => candidate.id === mode.id)));
    assert(all.some(mode => mode.provenance === 'original-straight-channel-interior-port-splits-v1'));
});

test('reuse frontier preserves lower-channel revisits against high scoring new placements', async () => {
    const {createReuseFrontier} = await load('rendered-multilevel-reuse-v1.mjs');
    const entities = [body('shared', '2', [24, -24, 72]), body('other', '4', [72, -24, 72])];
    const start = [{id: 'shared', input: 'x-:2', output: 'x+:2'}, {id: 'other', input: 'x-:2', output: 'x+:2'}];
    const reuse = {key: 'reuse', priority: .01, action: {kind: 'reuse-visited-entity'},
        state: {entities, visits: [...start, {id: 'shared', input: 'x+:1', output: 'x-:1'}]}};
    const newPlacement = {key: 'new', priority: 10, action: {kind: 'place-with-bearing-prerequisites'},
        state: {entities, visits: start}};
    const policy = createReuseFrontier(1), kept = policy.retain([newPlacement, reuse]);
    assert.equal(kept.length, 2);
    assert.equal(policy.take(kept).key, 'reuse');
});

test('multi-layer roots include functional bearing blocks with legal finite stock', async () => {
    const {multiLevelRoots} = await load('rendered-multilevel-reuse-v1.mjs');
    const {installExactQueryCache} = await load('rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const inventory = Object.fromEntries([...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'].map(name => [name + '.glb', 1]));
    inventory['4.glb'] = 2; inventory['9.glb'] = 3;
    const input = {geometryFamily: 'rendered', inventory, startModel: 'auto', minimumLayers: 2, maxLayers: 3,
        budget: 128, beamWidth: 4, seed: 20261110, cols: 12, rows: 12,
        lengthMode: 'auto', structureMode: 'auto', allowReuse: true, experimentalConsent: true};
    const roots = multiLevelRoots(input, 2).roots;
    assert(roots.length > 0 && roots.length <= 4);
    assert(roots.some(root => root.evidence.family === 'upper-with-lower-channel'));
    assert(roots.some(root => root.evidence.functionalBearingBodies > 0));
    for (const root of roots) {
        assert.deepEqual(root.state.inventory, Object.fromEntries(Object.entries(inventory)
            .map(([name, quantity]) => [name.replace('.glb', ''), quantity])));
        const used = {};
        for (const entity of root.state.entities) used[entity.model] = (used[entity.model] ?? 0) + 1;
        assert(root.state.entities.length <= 16);
        for (const [model, count] of Object.entries(used)) assert(count <= inventory[model + '.glb']);
    }
});

test('a real partial scene closes through a full lower side-to-side passage of the same block', async () => {
    const {finishWithReuse, passageUsage} = await load('rendered-multilevel-reuse-v1.mjs');
    const {createSupportedGroovePolicy} = await load('rendered-supported-groove-policy-v1.mjs');
    const {nativeKit} = await load('rendered-pose3d-web-search-v5.mjs');
    const fixture = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../fixtures/gnn-upper-lower-prefix.json')));
    const snapshot = structuredClone(fixture.state);
    const result = finishWithReuse(fixture.state, nativeKit(fixture.input),
        {cols: 12, rows: 12, maxLayers: 2}, createSupportedGroovePolicy());
    assert(result.candidate);
    const usage = passageUsage(result.candidate.plan);
    assert.equal(usage.physicalBodies, 5);
    assert.equal(usage.passageVisits, 5);
    assert.equal(usage.reusedBodies, 1);
    assert.equal(usage.upperThenLowerBodies, 1);
    assert.equal(result.candidate.plan.entities.filter(entity => entity.model === '3').length, 1);
    assert.deepEqual(fixture.state, snapshot);
});
