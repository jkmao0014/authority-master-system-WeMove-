const test = require('node:test');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const load = file => import(pathToFileURL(path.join(root, file)));

test('the rule scores accumulated channel length in millimetres for both decisions and routes', async () => {
    const {ruleScores} = await load('scripts/lib/gnn-rule-ranking.mjs');
    const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const entities = ['a', 'b'].map(id => ({id, model: '2', rotation: identity}));
    const visits = entities.map(entity => ({entityId: entity.id, input: {portId: 'x-:2'}, output: {portId: 'x+:2'}}));
    const result = await ruleScores([
        {kind: 'route', input: {entities: [entities[0]], visits: [visits[0]]}},
        {kind: 'action', input: {state: {entities: [entities[0]], visits: [visits[0]]},
            action: {newEntities: [entities[1]], visit: visits[1]}}},
        {kind: 'route', input: {entities, visits}}
    ]);
    assert.deepEqual(result.map(row => row.score), [48, 96, 96]);
    assert(result.every(row => row.probability === null && row.movingTime_s === null));
});

test('rule lengths include existing-body completion channels and count repeated visits', async () => {
    const {registeredRouteLength} = await load('scripts/lib/gnn-rule-ranking.mjs');
    const {completionModes, webForwardModes} = await load('algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs');
    const ordinary = new Set(webForwardModes().map(mode => mode.id));
    const mode = completionModes().find(mode => !ordinary.has(mode.id));
    assert(mode, 'fixture must exercise a completion-only registered channel');
    const route = {entities: [{id: 'a', model: mode.model, rotation: mode.r}],
        visits: [{entityId: 'a', input: {portId: mode.input}, output: {portId: mode.output}}]};
    const expected = mode.localPoints.slice(1).reduce((n, point, i) => n
        + Math.hypot(...point.map((x, axis) => x - mode.localPoints[i][axis])), 0);
    assert(Math.abs(registeredRouteLength(route) - expected) < 1e-8);
    assert(Math.abs(registeredRouteLength({...route, visits: [...route.visits, ...route.visits]}) - 2 * expected) < 1e-8);
});
