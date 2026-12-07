import assert from 'node:assert/strict';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {gunzipSync, gzipSync} from 'node:zlib';
import {curriculum, MODELS, staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {cubeRotations, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const version = process.argv[2] ?? 'v1';
assert(['v1', 'v2'].includes(version));
const base = 'output/two-layer-gnn-training/';
const dir = resolve(root, base, version);
const load = file => JSON.parse(readFileSync(resolve(root, file), 'utf8'));
const plan = load('output/two-layer-formal-stock/batch-2026112101/plan.json');
const stockKey = inventory => sha(stable(inventory));
const newPlan = version === 'v2' ? load('output/two-layer-formal-stock/batch-2026112102/plan.json') : null;
const protectedStocks = new Set([...plan.holdout, ...(newPlan?.holdout ?? [])].map(row => stockKey(row.counts)));
const devStocks = new Set([1, 2, 3].map(distinct => plan.forSupplement
    .filter(row => row.distinctExtraModels === distinct)
    .map(row => ({key: stockKey(row.counts), rank: sha('two-layer-dev-v1:' + stockKey(row.counts))}))
    .sort((a, b) => a.rank.localeCompare(b.rank))[0].key));
const novelStocks = new Set(newPlan ? [1, 2, 3].map(distinct => newPlan.forSupplement
    .filter(row => row.distinctExtraModels === distinct)
    .map(row => ({key: stockKey(row.counts), rank: sha('two-layer-novel-validation-v2:' + stockKey(row.counts))}))
    .sort((a, b) => a.rank.localeCompare(b.rank))[0].key) : []);
assert([...novelStocks].every(stock => !devStocks.has(stock) && !protectedStocks.has(stock)));
const archives = [
    'two-layer-natural-drop-long/v1', 'two-layer-natural-drop-coverage/v1',
    'two-layer-natural-drop-kits/v1', 'two-layer-natural-drop-kits/v2-supplement',
    'two-layer-custom-stock/v1-6c7fdb4c7777', 'two-layer-custom-stock/v1-f4d2ace10d6f',
];
const recordings = new Map(), sources = {}, exclusions = {};
const trajectoryEnds = new Set(['grounded', 'rested', 'left_workspace', 'goal_passed']);
const rotations = cubeRotations().map(r => ({r, q: quaternion(r)}));
const engineHash = sha(readFileSync(resolve(root, 'apps/web/public/vendor/marble-sim.mjs')));
const {WTrack} = renderedCatalog();

function inventoryOf(scheme) {
    return Object.fromEntries(MODELS.map(model => [model, scheme.kit.data.items.find(item =>
        item.definition.model_id === 'rendered/' + model)?.quantity ?? 0]));
}
const official = inventory => inventory['1'] === 1 && inventory.MK === 1
    && MODELS.every(model => inventory[model] >= 1) && Object.values(inventory).reduce((a, b) => a + b) === 16;
function toInput(row, inventory) {
    const entities = row.scheme.instances.map(i => {
        const pose = rotations.find(({q}) => Math.abs(q.reduce((sum, x, k) => sum + x * i.quaternion_xyzw[k], 0)) >= 1 - 1e-10);
        assert(pose);
        return {id: i.id, model: row.scheme.definitions[i.definition_ref].model_id.slice(9),
            center_mm: i.position_m.map(x => Math.round(x * 1000)), r: pose.r, quaternion_xyzw: i.quaternion_xyzw};
    });
    assert.deepEqual(new Set(entities.map(x => x.center_mm[2])), new Set([24, 72]));
    assert.deepEqual(row.visits.map(x => x.id), row.order);
    const takeoff = row.order.indexOf(row.flight.from);
    assert(takeoff >= 0 && row.order[takeoff + 1] === row.flight.to);
    return staticRoute({plan: {entities, visits: row.visits}}, inventory);
}

function familyOf(input) {
    const entities = new Map(input.entities.map(row => [row.id, row.center_mm]));
    const origin = entities.get(input.visits[0].entityId);
    const [nx, ny] = input.task.releaseNormal;
    assert.equal(Math.abs(nx) + Math.abs(ny), 1);
    const prefix = input.visits.slice(0, -2).map(v => {
        const [x, y, z] = entities.get(v.entityId).map((value, i) => value - origin[i]);
        return [nx*x + ny*y, -ny*x + nx*y, z];
    });
    const geometries = [prefix, prefix.map(([x, y, z]) => [x, -y, z])].map(stable);
    return sha(geometries.sort()[0]);
}

const files = archives.map(folder => 'output/' + folder + '/samples.jsonl.gz');
if (newPlan) {
    assert.equal(newPlan.result.frequency, 3840);
    files.push(newPlan.result.sampleFile);
}
for (const file of files) {
    assert(existsSync(resolve(root, file)), '缺少已恢复的样本摆法：' + file);
    const bytes = readFileSync(resolve(root, file)), rows = gunzipSync(bytes).toString('utf8').trim().split('\n').map(JSON.parse);
    sources[file] = {sha256: sha(bytes), rows: rows.length, inScope: 0};
    for (const row of rows) {
        const inventory = inventoryOf(row.scheme);
        if (row.phase === 'opening' || row.count < 12 || row.count > 16 || !official(inventory)) continue;
        const stock = stockKey(inventory);
        assert(!protectedStocks.has(stock));
        assert.equal(row.observation.frequency, 3840);
        assert.equal(row.engineHash, engineHash);
        assert.deepEqual(row.scheme.ball, {radius_m: .008, initial_speed_mps: .85, friction: .2, restitution: .05});
        const result = row.observation;
        if (!result.passed && !trajectoryEnds.has(result.termination)) {
            exclusions[result.termination] = (exclusions[result.termination] ?? 0) + 1;
            continue;
        }
        if (recordings.has(row.id)) {
            const prior = recordings.get(row.id);
            assert.equal(prior.completed, result.passed);
            if (result.passed) assert.equal(prior.time_s, result.time_s);
            continue;
        }
        if (result.passed) {
            assert(result.reached && !result.groundBeforeGoal && result.time_s > 0);
            assert.deepEqual(result.observedOrder, row.order);
        }
        assert(WTrack.simulationReady(row.scheme).ready);
        const input = toInput(row, inventory), family = familyOf(input);
        const path = curriculum(input);
        recordings.set(row.id, {id: row.id, stock, family, count: row.count,
            source: file, completed: result.passed, time_s: result.passed ? result.time_s : null,
            input, seed: path.seed, steps: path.steps.map(({action, inputKey, stateKey}) => ({action, inputKey, stateKey}))});
        sources[file].inScope++;
    }
}

const rows = [...recordings.values()];
const evalStocks = new Set([...devStocks, ...novelStocks]);
const evalFamilies = new Set(rows.filter(row => evalStocks.has(row.stock)).map(row => row.family));
const train = rows.filter(row => !evalStocks.has(row.stock) && !evalFamilies.has(row.family));
const dev = rows.filter(row => devStocks.has(row.stock));
const novel = rows.filter(row => novelStocks.has(row.stock));
assert(train.length && dev.length && train.some(r => r.completed) && dev.some(r => r.completed));
assert(train.every(r => !evalFamilies.has(r.family)));
const count = group => ({routes: group.length, positive: group.filter(row => row.completed).length,
    stocks: new Set(group.map(row => row.stock)).size, families: new Set(group.map(row => row.family)).size});
const filesToSave = new Map([['fit', train], ['validation', dev]]);
if (newPlan) {
    assert(novel.length && novel.some(r => r.completed));
    filesToSave.set('novel-validation', novel);
}
const encoded = new Map([...filesToSave].map(([name, group]) => [name, gzipSync(group.map(row => JSON.stringify(row)).join('\n') + '\n')]));
if (newPlan) {
    const previous = load(base + 'v1/report.json');
    const fixedValidation = readFileSync(resolve(root, base, 'v1/validation.jsonl.gz'));
    assert.equal(sha(fixedValidation), previous.dataPins['validation.jsonl.gz']);
    assert.deepEqual(gunzipSync(encoded.get('validation')), gunzipSync(fixedValidation), 'Original validation changed');
    encoded.set('validation', fixedValidation);
}
mkdirSync(dir, {recursive: true});
for (const [name, bytes] of encoded) writeFileSync(resolve(dir, name + '.jsonl.gz'), bytes);
const audit = {version, engineHash, frequency: 3840, sources, exclusions, eligible: count(rows), fit: count(train), validation: count(dev),
    ...(newPlan && {novelValidation: count(novel), novelValidationStocks: newPlan.forSupplement.filter(spec => novelStocks.has(stockKey(spec.counts)))}),
    prunedFamilyOverlap: count(rows.filter(row => !evalStocks.has(row.stock) && evalFamilies.has(row.family))),
    validationStocks: plan.forSupplement.filter(spec => devStocks.has(stockKey(spec.counts))),
    untouchedStocks: [...plan.holdout, ...(newPlan?.holdout ?? [])],
    grouping: 'Validation ratios drawn by fixed hash within each formal allocation class. Fit excludes all validation stocks and their relative route families, ignoring the final two visits and normalizing rotation and mirrors.'};
writeFileSync(resolve(dir, 'data-audit.json'), JSON.stringify(audit, null, 2) + '\n');
console.log(JSON.stringify({eligible:audit.eligible, fit:audit.fit, validation:audit.validation, novel:audit.novelValidation, pruned:audit.prunedFamilyOverlap}));
