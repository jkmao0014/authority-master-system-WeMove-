import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {extendValidatedRoute, TURN_VERSION} from './lib/gnn-local-extension.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const numberOption = (name, fallback) => Number(process.argv.find(value => value.startsWith(name + '='))?.split('=')[1] ?? fallback);
const kitNumber = numberOption('--kit', 1), perDepth = numberOption('--per-depth', 8);
assert(kitNumber >= 1 && kitNumber <= 12 && Number.isInteger(kitNumber));
assert(perDepth >= 4 && perDepth <= 32 && Number.isInteger(perDepth));
const root = resolve('output/gnn-long-training/v1');
const prefix = 'kit-' + String(kitNumber).padStart(2, '0');
const directory = resolve(root, prefix);
for (const folder of [directory, resolve(root, 'records')]) mkdirSync(folder, {recursive: true});
const test = read('output/gnn-cache/v1/api-cases.json')[kitNumber - 1];
const {arm, ...input} = test.input;
const previous = read(resolve('output/gnn-kit-refinement/v1/kits', prefix + '.json'));
const physicsSHA256 = sha(readFileSync('algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'));
const runtimeSHA256 = sha(readFileSync('algorithms/track_gnn/runtime-manifest.json'));
const geometryKey = entry => sha(stable({physicsSHA256, static: entry.static}));
installExactQueryCache();
const roots = [previous.selected];
const multilayer = previous.rows.filter(row => row.label.status === 'success' && row.entry.prediction.routeLayers >= 2)
    .sort((a, b) => b.entry.prediction.functionalEntities - a.entry.prediction.functionalEntities
        || b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s)[0];
if (multilayer) roots.push(multilayer);
const results = {version: TURN_VERSION, kitNumber, input, runtimeSHA256, physicsSHA256,
    stockLimit: 16, targetFunctional: 15, perDepth, beam: 2, rows: [], generations: []};
function save() {writeFileSync(resolve(directory, 'results.json'), JSON.stringify(results, null, 2) + '\n');}
async function evaluate(entry, sourceFile) {
    const key = geometryKey(entry), file = resolve(root, 'records', key + '.json.gz');
    let value;
    if (existsSync(file)) value = packed(file);
    else {
        value = sourceFile ? packed(sourceFile) : {entry, physicsSHA256, runtimeSHA256, ...await simulatePose3dCandidate(entry)};
        assert.equal(value.physicsSHA256, physicsSHA256);
        const temporary = file + '.' + process.pid + '.tmp';
        writeFileSync(temporary, gzipSync(JSON.stringify(value)));
        renameSync(temporary, file);
    }
    assert.equal(stable(value.entry.static), stable(entry.static));
    const row = {candidateId: entry.candidateId, recordKey: key, functionalEntities: entry.prediction.functionalEntities,
        supportEntities: entry.prediction.supportEntities, totalEntities: entry.prediction.totalEntities,
        routeLayers: entry.prediction.routeLayers, label: value.label, quality: value.quality,
        observation: value.record.observation, localExtension: entry.localExtension ?? null};
    results.rows.push(row); save();
    console.log(JSON.stringify({kit: kitNumber, id: entry.candidateId, total: row.totalEntities,
        routeLayers: row.routeLayers, status: row.label.status, time_s: row.label.successfulEffectiveMotionTime_s}));
    return {entry, row};
}
function portfolio(candidates) {
    const groups = new Map();
    for (const entry of candidates) {
        const key = entry.localExtension.insertedModel + ':' + entry.localExtension.suffixYaw_quarterTurns;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(entry);
    }
    const sorted = [...groups.values()].sort((a, b) => a[0].localExtension.insertedModel.localeCompare(b[0].localExtension.insertedModel, 'en', {numeric: true}));
    for (const group of sorted) group.sort((a, b) => b.localExtension.cut - a.localExtension.cut || a.candidateId.localeCompare(b.candidateId));
    const selected = [];
    for (let rank = 0; selected.length < perDepth && sorted.some(group => group[rank]); rank++)
        for (const group of sorted) if (group[rank] && selected.length < perDepth) selected.push(group[rank]);
    return selected;
}
for (const source of roots) {
    const sourceFile = resolve('output/gnn-kit-refinement/v1/physical-cache', source.physicalKey + '.json.gz');
    await evaluate(source.entry, sourceFile);
    let parents = [source.entry];
    for (let count = source.entry.prediction.functionalEntities + 1; count <= 15 && parents.length; count++) {
        const generated = new Map();
        for (const parent of parents) for (const entry of extendValidatedRoute(parent, input, {allowTurns: true}).candidates) generated.set(geometryKey(entry), entry);
        const generation = {root: source.entry.candidateId, count, generated: generated.size, evaluated: 0, passed: 0};
        results.generations.push(generation); save();
        const measured = [];
        for (const entry of portfolio([...generated.values()])) {
            const value = await evaluate(entry);
            measured.push(value); generation.evaluated++;
            if (value.row.label.status === 'success') generation.passed++;
        }
        const passed = measured.filter(value => value.row.label.status === 'success').sort((a, b) =>
            b.row.label.successfulEffectiveMotionTime_s - a.row.label.successfulEffectiveMotionTime_s);
        // A failed full route may recover when an earlier segment is changed.
        const alternatives = measured.filter(value => value.row.label.status !== 'success')
            .sort((a, b) => {
                const progress = value => value.row.observation.visits.filter(visit => visit.passed).length / value.row.observation.visits.length;
                return progress(b) - progress(a) || a.entry.candidateId.localeCompare(b.entry.candidateId);
            });
        parents = [...passed, ...alternatives].slice(0, 2).map(value => value.entry);
        save();
    }
}
results.completed = true; save();
