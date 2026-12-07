import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {extendValidatedRoute, VERSION} from './lib/gnn-local-extension.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const numberOption = (name, fallback) => Number(process.argv.find(value => value.startsWith(name + '='))?.split('=')[1] ?? fallback);
const target = numberOption('--target', 10), perDepthBudget = numberOption('--per-depth', 24), beam = numberOption('--beam', 3);
const kitNumber = numberOption('--kit', 1);
assert(Number.isInteger(kitNumber) && kitNumber >= 1 && kitNumber <= 12);
assert(Number.isInteger(target) && target >= 8 && target <= 15);
assert(Number.isInteger(perDepthBudget) && perDepthBudget > 0 && perDepthBudget <= 160);
assert(Number.isInteger(beam) && beam > 0 && beam <= 8);
const outputOption = process.argv.find(value => value.startsWith('--output='))?.slice(9);
const kitPrefix = 'kit-' + String(kitNumber).padStart(2, '0');
const defaultDirectory = kitNumber === 1
    ? 'output/gnn-local-extension/v1'
    : 'output/gnn-kit-refinement/v1/' + kitPrefix + '-local';
const directory = resolve(outputOption ?? defaultDirectory);
mkdirSync(resolve(directory, 'records'), {recursive: true});
const sourceDirectory = resolve('output/gnn-length-search/v1');
const round = read(resolve(sourceDirectory, kitPrefix + '-platform-design.json'));
const comparison = read(resolve(sourceDirectory, kitPrefix + '-platform-comparison.json'));
assert.equal(round.searchId, comparison.searchId);
const source = round.entries.find(entry => entry.candidateId === comparison.bestCandidateId);
assert(source);
const sourceLabel = comparison.rows.find(row => row.candidateId === source.candidateId).label;
assert.equal(sourceLabel.status, 'success');
const {arm, ...input} = read('output/gnn-cache/v1/api-cases.json')[kitNumber - 1].input;
const physicsSHA256 = sha(readFileSync('algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'));
installExactQueryCache();
const rows = [], generations = [];
function saveResults() {
    writeFileSync(resolve(directory, 'results.json'), JSON.stringify({version: VERSION, kitNumber, sourceCandidateId: source.candidateId,
        sourceSearchId: round.searchId, sourceTime_s: sourceLabel.successfulEffectiveMotionTime_s,
        target, perDepthBudget, beam, input, physicsSHA256, generations, rows}, null, 2) + '\n');
}
async function evaluate(entry) {
    const file = resolve(directory, 'records', entry.candidateId + '.json.gz');
    let value;
    if (existsSync(file)) {
        value = JSON.parse(gunzipSync(readFileSync(file)));
        assert.equal(value.physicsSHA256, physicsSHA256);
        assert.deepEqual(value.entry, JSON.parse(JSON.stringify(entry)));
    } else {
        value = {entry, physicsSHA256, ...await simulatePose3dCandidate(entry)};
        writeFileSync(file, gzipSync(JSON.stringify(value)), {flag: 'wx'});
    }
    const row = {candidateId: entry.candidateId, functionalEntities: entry.prediction.functionalEntities,
        supportEntities: entry.prediction.supportEntities, label: value.label,
        localExtension: entry.localExtension ?? null, quality: value.quality, productionParity: value.productionParity};
    rows.push(row);
    saveResults();
    console.log(JSON.stringify({candidateId: row.candidateId, count: row.functionalEntities,
        status: row.label.status, reason: row.label.reason, time_s: row.label.successfulEffectiveMotionTime_s,
        cut: row.localExtension?.cut, insertedModel: row.localExtension?.insertedModel}));
    return row;
}
function portfolio(candidates) {
    const groups = new Map();
    for (const entry of candidates) {
        const key = entry.localExtension.parentCandidateId + ':' + entry.localExtension.insertedModel;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(entry);
    }
    const priority = model => {
        const index = ['2', '4', '11', '12'].indexOf(model);
        return index >= 0 ? index : 4 + Number(model);
    };
    const ordered = [...groups.values()].sort((a, b) => priority(a[0].localExtension.insertedModel)
        - priority(b[0].localExtension.insertedModel) || a[0].localExtension.parentCandidateId.localeCompare(b[0].localExtension.parentCandidateId));
    for (const group of ordered) {
        const cuts = new Map();
        for (const entry of group.sort((a, b) => b.localExtension.cut - a.localExtension.cut || a.candidateId.localeCompare(b.candidateId))) {
            if (!cuts.has(entry.localExtension.cut)) cuts.set(entry.localExtension.cut, []);
            cuts.get(entry.localExtension.cut).push(entry);
        }
        const alternatives = [...cuts.values()], interleaved = [];
        for (let rank = 0; alternatives.some(items => items[rank]); rank++) {
            for (const items of alternatives) if (items[rank]) interleaved.push(items[rank]);
        }
        group.splice(0, group.length, ...interleaved);
    }
    const selected = [];
    for (let rank = 0; selected.length < perDepthBudget && ordered.some(group => group[rank]); rank++) {
        for (const group of ordered) if (group[rank] && selected.length < perDepthBudget) selected.push(group[rank]);
    }
    return selected;
}

const baseline = await evaluate(source);
assert.equal(baseline.label.status, 'success');
assert.equal(baseline.label.successfulEffectiveMotionTime_s, sourceLabel.successfulEffectiveMotionTime_s);
let parents = [source];
for (let count = source.prediction.functionalEntities + 1; count <= target && parents.length; count++) {
    const candidates = new Map(), generation = {count, parents: parents.map(entry => entry.candidateId), generated: 0, evaluated: 0, passed: 0};
    for (const parent of parents) {
        const result = extendValidatedRoute(parent, input);
        for (const entry of result.candidates) {
            assert.equal(entry.prediction.functionalEntities, count);
            candidates.set(entry.candidateId, entry);
        }
    }
    generation.generated = candidates.size;
    const selected = portfolio([...candidates.values()]);
    generations.push(generation);
    const passed = [];
    for (const entry of selected) {
        const row = await evaluate(entry);
        generation.evaluated++;
        if (row.label.status === 'success') {generation.passed++; passed.push({entry, row});}
    }
    passed.sort((a, b) => b.row.label.successfulEffectiveMotionTime_s - a.row.label.successfulEffectiveMotionTime_s
        || a.entry.candidateId.localeCompare(b.entry.candidateId));
    parents = passed.slice(0, beam).map(value => value.entry);
    saveResults();
    console.log(JSON.stringify({generation}));
}
const successes = rows.filter(row => row.label.status === 'success').sort((a, b) =>
    b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s || a.candidateId.localeCompare(b.candidateId));
const best = successes[0];
const summary = {version: VERSION, kitNumber, sourceCandidateId: source.candidateId,
    baselineTime_s: sourceLabel.successfulEffectiveMotionTime_s, target, perDepthBudget, beam,
    evaluated: rows.length, successful: successes.length, maximumSuccessfulFunctional: Math.max(...successes.map(row => row.functionalEntities)),
    bestCandidateId: best.candidateId, bestTime_s: best.label.successfulEffectiveMotionTime_s, generations, physicsSHA256};
writeFileSync(resolve(directory, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify(summary));
