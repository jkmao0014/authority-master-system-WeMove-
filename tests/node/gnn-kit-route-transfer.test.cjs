const test = require('node:test');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const load = file => import(pathToFileURL(path.join(root, file)));

test('cross-kit replacements preserve actual ports and enforce the complete stock', async () => {
    const {adaptRouteToKit, fitsInventory} = await load('scripts/lib/gnn-kit-route-transfer.mjs');
    const {extendValidatedRoute} = await load('scripts/lib/gnn-local-extension.mjs');
    const {webForwardModes, nativeKit, finishWebCandidate} = await load('algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs');
    const {worldPort} = await load('algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs');
    const {installExactQueryCache} = await load('algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const sourceInput = {geometryFamily: 'rendered', inventory: {'1.glb': 1, '2.glb': 14, 'MK.glb': 1},
        startModel: 'auto', minimumLayers: 1, maxLayers: 1, budget: 64, beamWidth: 4,
        seed: 20261110, cols: 12, rows: 12, lengthMode: 'auto', structureMode: 'auto', allowReuse: true, experimentalConsent: true};
    const mode = webForwardModes().find(value => value.model === '2' && value.kind === 'straight'
        && value.ip[2] === 24 && value.op[2] === 24 && value.inormal[2] === 0 && value.onormal[2] === 0);
    const body = {id: 'start', model: mode.model, center_mm: [264, -264, 24], r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
    const initial = finishWebCandidate({inventory: {'1': 1, '2': 14, MK: 1}, entities: [body],
        visits: [{id: body.id, input: mode.input, output: mode.output, witness: mode.localPoints, kind: mode.kind}]},
    nativeKit(sourceInput), {cols: 12, rows: 12, maxLayers: 1});
    const parent = extendValidatedRoute({candidateId: 'parent', environmentHash: 'test',
        static: {plan: initial.plan, scheme: initial.scheme}}, sourceInput).candidates[0];
    const snapshot = structuredClone(parent);
    const input = {...sourceInput, inventory: {'1.glb': 1, '2.glb': 1, '4.glb': 13, 'MK.glb': 1}};
    assert.equal(fitsInventory(parent, input), false);
    const children = adaptRouteToKit(parent, input);
    assert(children.length > 0);
    assert.deepEqual(parent, snapshot);
    for (const child of children) {
        assert.equal(fitsInventory(child, input), true);
        assert.equal(child.prediction.fromEmptyScene, false);
        assert.equal(child.prediction.functionalEntities, 3);
        const changedId = child.localAdaptation.replacedEntityId;
        const before = parent.static.plan.entities.find(body => body.id === changedId);
        const after = child.static.plan.entities.find(body => body.id === changedId);
        const oldVisit = parent.static.plan.visits.find(visit => visit.id === changedId);
        const newVisit = child.static.plan.visits.find(visit => visit.id === changedId);
        for (const direction of ['input', 'output']) {
            const a = worldPort(before, oldVisit[direction]), b = worldPort(after, newVisit[direction]);
            assert(Math.hypot(...a.position_mm.map((value, axis) => value - b.position_mm[axis])) < .00002);
            assert(Math.hypot(...a.normal.map((value, axis) => value - b.normal[axis])) < .00002);
        }
    }
});
