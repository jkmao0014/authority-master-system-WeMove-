const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../..');
const load = file => import(pathToFileURL(path.join(root, file)));
let fixture;
async function reference() {
    if (fixture) return fixture;
    const {installExactQueryCache} = await load('algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const raw = JSON.parse(fs.readFileSync(path.join(root, 'tests/fixtures/gnn-upper-lower-prefix.json')));
    const {finishWithReuse} = await load('algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs');
    const {createSupportedGroovePolicy} = await load('algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs');
    const {nativeKit} = await load('algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs');
    const value = finishWithReuse(raw.state, nativeKit(raw.input), {cols: 12, rows: 12, maxLayers: 2}, createSupportedGroovePolicy());
    assert(value.candidate);
    value.candidate.scheme.ball.friction = 1;
    fixture = {input: {...raw.input, maxLayers: 2}, parent: {candidateId: 'fixture-reference',
        static: {geometryFamily: 'rendered-pose3d', plan: value.candidate.plan, scheme: value.candidate.scheme}}};
    return fixture;
}

test('front and tail extensions preserve reused bodies, material parameters and finite stock', async () => {
    const {extendReuseReference} = await load('scripts/lib/gnn-reuse-extension.mjs');
    const {parent, input} = await reference(), snapshot = structuredClone(parent);
    const result = extendReuseReference(parent, input);
    assert(result.candidates.length > 0);
    assert(result.candidates.some(entry => entry.localExtension.kind === 'append-after-reuse'));
    assert.deepEqual(parent, snapshot);
    const oldVisits = parent.static.plan.visits.slice(0, -1);
    const oldIds = new Set(oldVisits.map(visit => visit.id));
    for (const entry of result.candidates) {
        assert.deepEqual(entry.static.scheme.ball, parent.static.scheme.ball);
        assert.deepEqual(entry.static.plan.visits.filter(visit => oldIds.has(visit.id)), oldVisits);
        assert.equal(entry.reuse.upperThenLowerBodies, 1);
        assert(entry.localExtension.addedBodies >= 1 && entry.localExtension.addedBodies <= 2);
        assert.equal(new Set(entry.static.plan.entities.map(body => body.id)).size, entry.prediction.totalEntities);
        assert(entry.prediction.totalEntities <= 16);
        for (const [model, count] of Object.entries(entry.prediction.used)) assert(count <= input.inventory[model + '.glb']);
    }
});

test('third-layer caps use original channels and complete actual support columns', async () => {
    const {thirdLayerCaps} = await load('scripts/lib/gnn-reuse-extension.mjs');
    const {parent, input} = await reference();
    const candidates = thirdLayerCaps(parent, input);
    assert(candidates.length > 0);
    for (const entry of candidates) {
        assert(entry.static.plan.entities.some(body => body.center_mm[2] === 120));
        assert.deepEqual(entry.static.scheme.ball, parent.static.scheme.ball);
        for (const body of entry.static.plan.entities.filter(body => body.center_mm[2] > 24)) {
            assert(entry.static.plan.entities.some(lower => lower.center_mm[0] === body.center_mm[0]
                && lower.center_mm[1] === body.center_mm[1] && lower.center_mm[2] === body.center_mm[2] - 48));
        }
        for (const [model, count] of Object.entries(entry.prediction.used)) assert(count <= input.inventory[model + '.glb']);
    }
});
