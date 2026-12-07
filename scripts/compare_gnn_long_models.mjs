import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const root = resolve('output/gnn-long-training/v1');
const directory = resolve(root, 'comparison');
mkdirSync(directory, {recursive: true}); mkdirSync(resolve(directory, 'records'), {recursive: true});
mkdirSync(resolve(directory, 'step-cache'), {recursive: true});
const evaluateNumber = Number(process.argv.find(value => value.startsWith('--evaluate-kit='))?.slice(15) ?? 0);
assert(Number.isInteger(evaluateNumber) && evaluateNumber >= 0 && evaluateNumber <= 12);
const cases = read('output/gnn-cache/v1/api-cases.json');
const oldModel = resolve('algorithms/track_gnn/ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048');
const newModel = resolve(root, 'model');
const physicsSHA256 = sha(readFileSync('algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'));
let protocol = {createdAt: new Date().toISOString(), physicsSHA256, allSearchesFromEmpty: true,
    runtimeSHA256: sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),
    sourcePins: Object.fromEntries(['scripts/compare_gnn_long_models.mjs', 'scripts/design_gnn_model_comparison.mjs',
        'scripts/lib/gnn-offline-scorer.mjs', 'scripts/lib/gnn-extension-step-check.mjs'].map(file => [file, sha(readFileSync(file))])),
    sameGenerator: 'rendered-pose3d-web-search-v8', oldModelSHA256: sha(readFileSync(resolve(oldModel, 'review-manifest.json'))),
    newModelSHA256: sha(readFileSync(resolve(newModel, 'review-manifest.json'))),
    budget: 64, beamWidth: 4, seed: 20261110, layers: [1, 2, 3, 4], kits: 12,
    inputs: cases.map(test => ({kitNumber: test.number, input: test.input})),
    stableSelection: {frequencies: [1920, 3840, 7680], relativeSpreadLimit: .05, maximumCandidatesCheckedPerModel: 4},
    legacyBaseline: 'Frozen original default rounds. One old-model search is replayed to verify exact candidate retention.',
    teacherSeedsOrLocalExtensionsInSearch: false, qualification: 'Development comparison on the twelve registered inventories'};
for (const test of cases) {
    assert.equal(test.input.budget, protocol.budget);
    assert.equal(test.input.beamWidth, protocol.beamWidth);
    assert.equal(test.input.seed, protocol.seed);
    assert.equal(test.input.minimumLayers, 1);
    assert.equal(test.input.maxLayers, 4);
}
if (existsSync(resolve(directory, 'protocol.json'))) {
    const saved = read(resolve(directory, 'protocol.json'));
    assert.equal(saved.newModelSHA256, protocol.newModelSHA256);
    assert.equal(saved.physicsSHA256, physicsSHA256);
    assert.deepEqual(saved.sourcePins, protocol.sourcePins);
    protocol = saved;
} else writeFileSync(resolve(directory, 'protocol.json'), JSON.stringify(protocol, null, 2) + '\n');
assert.equal(protocol.runtimeSHA256, read(resolve(newModel, 'protocol.json')).runtimeSHA256);
async function design(test, modelDirectory, suffix) {
    const folder = resolve(directory, 'kit-' + String(test.number).padStart(2, '0') + '-' + suffix);
    mkdirSync(folder, {recursive: true});
    const file = resolve(folder, 'design.json');
    if (existsSync(file)) {
        const result = read(file);
        assert.equal(result.modelManifestSHA256, sha(readFileSync(resolve(modelDirectory, 'review-manifest.json'))));
        return result;
    }
    const {arm, ...input} = test.input;
    const child = spawn(process.execPath, ['scripts/design_gnn_model_comparison.mjs'],
        {windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']});
    const stdout = [], stderr = [];
    child.stdout.on('data', data => stdout.push(data)); child.stderr.on('data', data => stderr.push(data));
    child.stdin.end(JSON.stringify({input, directory: folder, modelDirectory}));
    const code = await new Promise((done, fail) => {child.once('error', fail); child.once('close', done);});
    writeFileSync(resolve(folder, 'stdout.log'), Buffer.concat(stdout));
    writeFileSync(resolve(folder, 'stderr.log'), Buffer.concat(stderr));
    assert.equal(code, 0, Buffer.concat(stderr).toString());
    return read(file);
}
installExactQueryCache();
const previous = new Map();
for (const row of readFileSync(resolve(root, 'data/candidate-ledger.jsonl'), 'utf8').trim().split('\n').filter(Boolean).map(JSON.parse)) previous.set(row.physical, row.file);
async function measure(entry) {
    const key = sha(stable(entry.static)), file = resolve(directory, 'records', key + '.json.gz');
    let measured;
    if (existsSync(file)) measured = packed(file);
    else {
        measured = previous.has(key) ? packed(resolve(previous.get(key))) : {entry, physicsSHA256, ...await simulatePose3dCandidate(entry)};
        const temporary = file + '.' + process.pid + '.tmp';
        writeFileSync(temporary, gzipSync(JSON.stringify(measured))); renameSync(temporary, file);
    }
    assert.equal(measured.physicsSHA256, physicsSHA256);
    assert.equal(stable(measured.entry.static), stable(entry.static));
    assert.equal(measured.productionParity.passed, true);
    return measured;
}
async function stableBest(entries, rows) {
    const passed = rows.filter(row => row.label.status === 'success').sort((a, b) =>
        b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s).slice(0, 4);
    const checks = [];
    for (const row of passed) {
        const entry = entries.find(candidate => candidate.candidateId === row.candidateId), value = await measure(entry);
        assert.equal(value.label.status, row.label.status);
        assert.equal(value.label.successfulEffectiveMotionTime_s, row.label.successfulEffectiveMotionTime_s);
        const measurements = [{frequency: 3840, label: value.label}];
        const key = sha(stable(entry.static));
        for (const frequency of [1920, 7680]) {
            const file = resolve(directory, 'step-cache', key + '-' + frequency + '.json.gz');
            const existing = resolve(root, 'qualification', key + '-' + frequency + '.json.gz');
            let result;
            if (existsSync(file)) result = packed(file);
            else {
                result = existsSync(existing) ? packed(existing) : await checkExtensionAtFrequency(entry, frequency);
                const temporary = file + '.' + process.pid + '.tmp';
                writeFileSync(temporary, gzipSync(JSON.stringify(result))); renameSync(temporary, file);
            }
            assert.equal(result.originalSHA256, physicsSHA256);
            assert.equal(stable(result.record.plan), stable(entry.static.plan));
            assert.equal(stable(result.record.scheme), stable(entry.static.scheme));
            measurements.push({frequency, label: result.label});
        }
        const allPassed = measurements.every(result => result.label.status === 'success');
        const times = measurements.map(result => result.label.successfulEffectiveMotionTime_s);
        const relativeSpread = allPassed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b, 0) / 3) : null;
        const stepStable = allPassed && relativeSpread <= .05;
        checks.push({candidateId: row.candidateId, stable: stepStable, relativeSpread, measurements});
        if (stepStable) return {candidateId: row.candidateId, time_s: row.label.successfulEffectiveMotionTime_s, checks};
    }
    return {candidateId: null, time_s: 0, checks};
}
async function evaluateKit(test, result) {
    const prefix = 'kit-' + String(test.number).padStart(2, '0');
    const old = read(resolve('output/gnn-length-search/v1', prefix + '-platform-comparison.json'));
    const oldDesign = read(resolve('output/gnn-length-search/v1', prefix + '-platform-design.json'));
    const rows = [];
    for (const entry of result.entries) {
        const measured = await measure(entry);
        rows.push({candidateId: entry.candidateId, total: entry.prediction.totalEntities,
            functional: entry.prediction.functionalEntities, support: entry.prediction.supportEntities,
            layers: entry.prediction.actualLayers, label: measured.label});
    }
    const passed = rows.filter(row => row.label.status === 'success').sort((a, b) => b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s);
    const best = passed[0] ?? null, oldTime = old.bestSuccessfulTime_s ?? 0, newTime = best?.label.successfulEffectiveMotionTime_s ?? 0;
    const oldStable = await stableBest(oldDesign.entries, old.rows), newStable = await stableBest(result.entries, rows);
    const value = {kitNumber: test.number, input: result.input, oldTime_s: oldTime, newTime_s: newTime,
        difference_s: newTime - oldTime, outcome: newTime > oldTime + 1 / 240 ? 'improved' : newTime < oldTime - 1 / 240 ? 'regressed' : 'tie',
        bestCandidateId: best?.candidateId ?? null, bestTotal: best?.total ?? null, bestLayers: best?.layers ?? null,
        candidates: rows.length, successful: passed.length, oldStable, newStable,
        stableOutcome: newStable.time_s > oldStable.time_s + 1 / 240 ? 'improved' : newStable.time_s < oldStable.time_s - 1 / 240 ? 'regressed' : 'tie', rows};
    writeFileSync(resolve(directory, prefix + '-result.json'), JSON.stringify(value, null, 2) + '\n');
    console.log(JSON.stringify({kit: test.number, oldTime_s: oldTime, newTime_s: newTime, outcome: value.outcome,
        stableOldTime_s: oldStable.time_s, stableNewTime_s: newStable.time_s}));
    return value;
}
if (evaluateNumber) {
    const test = cases[evaluateNumber - 1];
    const result = read(resolve(directory, 'kit-' + String(evaluateNumber).padStart(2, '0') + '-new/design.json'));
    await evaluateKit(test, result);
} else {
    const replay = await design(cases[0], oldModel, 'old-replay');
    const original = read('output/gnn-length-search/v1/kit-01-platform-design.json');
    assert.deepEqual(replay.entries.map(entry => entry.candidateId), original.entries.map(entry => entry.candidateId));
    const queue = [...cases], results = [];
    function save() {
        results.sort((a, b) => a.kitNumber - b.kitNumber);
        const summary = {protocol, oldReplayCandidateIdsExact: true, kits: results,
        improved: results.filter(row => row.outcome === 'improved').length,
        regressed: results.filter(row => row.outcome === 'regressed').length,
        tied: results.filter(row => row.outcome === 'tie').length,
        meanOldTime_s: results.reduce((sum, row) => sum + row.oldTime_s, 0) / results.length,
        meanNewTime_s: results.reduce((sum, row) => sum + row.newTime_s, 0) / results.length,
        stable: {improved: results.filter(row => row.stableOutcome === 'improved').length,
            regressed: results.filter(row => row.stableOutcome === 'regressed').length,
            tied: results.filter(row => row.stableOutcome === 'tie').length,
            meanOldTime_s: results.reduce((sum, row) => sum + row.oldStable.time_s, 0) / results.length,
            meanNewTime_s: results.reduce((sum, row) => sum + row.newStable.time_s, 0) / results.length}};
        writeFileSync(resolve(directory, 'report.json'), JSON.stringify(summary, null, 2) + '\n');
    }
    async function worker() {
        for (;;) {
            const test = queue.shift(); if (!test) return;
            const result = await design(test, newModel, 'new');
            console.log(JSON.stringify({kit: test.number, designed: result.entries.length}));
            const file = resolve(directory, 'kit-' + String(test.number).padStart(2, '0') + '-result.json');
            if (!existsSync(file)) {
                const child = spawn(process.execPath, ['scripts/compare_gnn_long_models.mjs', '--evaluate-kit=' + test.number],
                    {windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
                const stdout = [], stderr = [];
                child.stdout.on('data', data => stdout.push(data)); child.stderr.on('data', data => stderr.push(data));
                const code = await new Promise((done, fail) => {child.once('error', fail); child.once('close', done);});
                writeFileSync(file + '.log', Buffer.concat([...stdout, ...stderr]));
                assert.equal(code, 0, Buffer.concat(stderr).toString());
            }
            const measured = read(file); results.push(measured); save();
            console.log(JSON.stringify({kit: test.number, stableOutcome: measured.stableOutcome}));
        }
    }
    await Promise.all([worker(), worker()]);
    const modelReport = read(resolve(newModel, 'report.json'));
    modelReport.planningEvaluationPending = false;
    modelReport.planningComparison = {file: resolve(directory, 'report.json'), summary: read(resolve(directory, 'report.json')).stable};
    writeFileSync(resolve(newModel, 'report.json'), JSON.stringify(modelReport, null, 2) + '\n');
}
