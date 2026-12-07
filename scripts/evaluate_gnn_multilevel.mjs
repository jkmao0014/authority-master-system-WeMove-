import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {gzipSync, gunzipSync} from 'node:zlib';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const directory = resolve('output/gnn-multilevel-reuse/v3');
const modelDirectory = resolve('algorithms/track_gnn/ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048');
const cases = read('output/gnn-cache/v1/api-cases.json').filter(row => [4, 11].includes(row.number));
const selected = process.argv.find(value => value.startsWith('--kits='))?.slice(7).split(',').map(Number) ?? [4, 11];
const kitNumber = Number(process.argv.find(value => value.startsWith('--kit='))?.slice(6) ?? 0);
const version = Number(process.argv.find(value => value.startsWith('--version='))?.slice(10) ?? 0);
assert(selected.every(number => cases.some(row => row.number === number)));
assert(kitNumber === 0 || cases.some(row => row.number === kitNumber));
assert(version === 0 || [10, 11].includes(version));
for (const name of ['', 'records', 'step-cache']) mkdirSync(resolve(directory, name), {recursive: true});
const sourceFiles = ['scripts/evaluate_gnn_multilevel.mjs', 'scripts/design_gnn_multilevel.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v4.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v11.mjs', 'scripts/lib/gnn-extension-step-check.mjs'];
const protocol = {version: 'two-three-layer-side-to-side-reuse-v3', clientDate: '2026-11-18', kits: [4, 11],
    budget: 64, layers: [2, 3], beamWidth: 4, seed: 20261110,
    modelManifestSHA256: sha(readFileSync(resolve(modelDirectory, 'review-manifest.json'))),
    physicsSHA256: sha(readFileSync('packages/marble-physics/simulate.mjs')),
    runtimeManifestSHA256: sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),
    sourcePins: Object.fromEntries(sourceFiles.map(file => [file, sha(readFileSync(file))])),
    inputs: cases.map(row => {const {arm, ...input} = row.input;
        return {kitNumber: row.number, input: {...input, minimumLayers: 2, maxLayers: 3, budget: 64}};}),
    stability: 'All successful retained candidates checked at1920/3840/7680Hz with relative spread<=5%',
    teacherSeedsUsed: false, weightsRetrained: false, independentTest: false,
    qualification: 'Two known inventories, one seed, two-layer and three-layer from-empty searches. More static checks per expansion in v11.'};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), protocol);
else writeFileSync(protocolFile, JSON.stringify(protocol, null, 2) + '\n', {flag: 'wx'});
function verify() {
    for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
    assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')), protocol.runtimeManifestSHA256);
    for (const file of ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
        'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'])
        assert.equal(sha(readFileSync(file)), protocol.physicsSHA256);
}
function atomic(file, bytes) {
    const temporary = file + '.' + process.pid + '.tmp';
    writeFileSync(temporary, bytes); renameSync(temporary, file);
}
async function launch(script, args, body, logPrefix) {
    const child = spawn(process.execPath, [script, ...args], {windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']});
    const output = [], errors = [];
    child.stdout.on('data', bytes => {output.push(bytes); process.stdout.write(bytes);});
    child.stderr.on('data', bytes => errors.push(bytes));
    child.stdin.end(body ? JSON.stringify(body) : undefined);
    const code = await new Promise((done, fail) => {child.once('error', fail); child.once('close', done);});
    writeFileSync(logPrefix + '-stdout.log', Buffer.concat(output));
    writeFileSync(logPrefix + '-stderr.log', Buffer.concat(errors));
    assert.equal(code, 0, Buffer.concat(errors).toString());
}
installExactQueryCache();
const oldCaches = ['output/gnn-multilevel-reuse/v1', 'output/gnn-multilevel-reuse/v2',
    'output/gnn-coverage-search/v1', 'output/gnn-coverage-search/v2', 'output/gnn-long-training/v1/comparison'];
async function measure(entry) {
    const key = sha(stable(entry.static)), name = key + '.json.gz';
    const available = [resolve(directory, 'records', name), ...oldCaches.map(folder => resolve(folder, 'records', name))].find(existsSync);
    const value = available ? packed(available) : {entry, physicsSHA256: protocol.physicsSHA256, ...await simulatePose3dCandidate(entry)};
    assert.equal(value.physicsSHA256, protocol.physicsSHA256);
    assert.equal(stable(value.entry.static), stable(entry.static));
    assert.equal(value.productionParity.passed, true);
    if (!available) atomic(resolve(directory, 'records', name), gzipSync(JSON.stringify(value)));
    return value;
}
async function qualify(entry, measured) {
    const key = sha(stable(entry.static)), measurements = [{frequency: 3840, label: measured.label}];
    for (const frequency of [1920, 7680]) {
        const name = key + '-' + frequency + '.json.gz';
        const available = [resolve(directory, 'step-cache', name), ...oldCaches.map(folder => resolve(folder, 'step-cache', name))].find(existsSync);
        const value = available ? packed(available) : await checkExtensionAtFrequency(entry, frequency);
        assert.equal(value.originalSHA256, protocol.physicsSHA256);
        assert.equal(stable(value.record.plan), stable(entry.static.plan));
        assert.equal(stable(value.record.scheme), stable(entry.static.scheme));
        if (!available) atomic(resolve(directory, 'step-cache', name), gzipSync(JSON.stringify(value)));
        measurements.push({frequency, label: value.label});
    }
    const passed = measurements.every(value => value.label.status === 'success');
    const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
    const spread = passed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b) / times.length) : null;
    return {passed: passed && spread <= .05, spread, measurements};
}
async function evaluate(number, arm) {
    verify();
    const input = protocol.inputs.find(row => row.kitNumber === number).input;
    const folder = resolve(directory, 'kit-' + String(number).padStart(2, '0') + '-v' + arm);
    mkdirSync(folder, {recursive: true});
    if (!existsSync(resolve(folder, 'design.json'))) await launch('scripts/design_gnn_multilevel.mjs', [],
        {input, version: arm, directory: folder, modelDirectory}, resolve(folder, 'design'));
    const design = read(resolve(folder, 'design.json'));
    assert.deepEqual(design.input, input);
    assert.equal(design.modelManifestSHA256, protocol.modelManifestSHA256);
    assert(design.diagnostics.expanded <= input.budget);
    const rows = [];
    for (const entry of design.entries) {
        const measured = await measure(entry);
        const stability = measured.label.status === 'success' ? await qualify(entry, measured) : null;
        rows.push({candidateId: entry.candidateId, ...entry.prediction, reuse: entry.reuse,
            label: measured.label, stability});
        console.log(JSON.stringify({kit: number, version: arm, phase: 'physics',
            functional: entry.prediction.functionalEntities, layers: entry.reuse.routeLayers,
            reused: entry.reuse.reusedBodies, upperThenLower: entry.reuse.upperThenLowerBodies,
            status: measured.label.status, stable: stability?.passed ?? false}));
    }
    const stableRows = rows.filter(row => row.stability?.passed);
    const best = stableRows.sort((a, b) => b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s)[0];
    const summary = {kitNumber: number, version: arm, input, elapsed_s: design.elapsed_s,
        expanded: design.diagnostics.expanded, candidates: rows.length,
        maximumFunctional: Math.max(0, ...rows.map(row => row.functionalEntities)),
        reusedCandidates: rows.filter(row => row.reuse.reusedBodies).length,
        upperThenLowerCandidates: rows.filter(row => row.reuse.upperThenLowerBodies).length,
        stableCount: stableRows.length, stableReuseCount: stableRows.filter(row => row.reuse.reusedBodies).length,
        stableUpperThenLowerCount: stableRows.filter(row => row.reuse.upperThenLowerBodies).length,
        maximumStableFunctional: Math.max(0, ...stableRows.map(row => row.functionalEntities)),
        bestStableId: best?.candidateId ?? null, bestStableTime_s: best?.label.successfulEffectiveMotionTime_s ?? 0, rows};
    verify(); atomic(resolve(folder, 'result.json'), JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify({kit: number, version: arm, phase: 'complete', bestStableTime_s: summary.bestStableTime_s,
        upperThenLower: summary.upperThenLowerCandidates, stableUpperThenLower: summary.stableUpperThenLowerCount}));
}
if (kitNumber) await evaluate(kitNumber, version);
else {
    const tasks = selected.flatMap(number => [{number, arm: 11}, {number, arm: 10}]);
    async function worker() {
        for (;;) {
            const task = tasks.shift(); if (!task) return;
            const name = 'kit-' + String(task.number).padStart(2, '0') + '-v' + task.arm;
            if (existsSync(resolve(directory, name, 'result.json'))) continue;
            await launch('scripts/evaluate_gnn_multilevel.mjs', ['--kit=' + task.number, '--version=' + task.arm],
                null, resolve(directory, name + '-worker'));
        }
    }
    await Promise.all([worker(), worker()]);
    const results = selected.map(number => ({kitNumber: number,
        previous: read(resolve(directory, 'kit-' + String(number).padStart(2, '0') + '-v10/result.json')),
        current: read(resolve(directory, 'kit-' + String(number).padStart(2, '0') + '-v11/result.json'))}));
    const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
    const report = {completed: results.length === 2, protocol, kits: results,
        meanPreviousStableTime_s: mean(results.map(row => row.previous.bestStableTime_s)),
        meanCurrentStableTime_s: mean(results.map(row => row.current.bestStableTime_s)),
        upperThenLowerCandidates: results.reduce((sum, row) => sum + row.current.upperThenLowerCandidates, 0),
        stableUpperThenLowerCandidates: results.reduce((sum, row) => sum + row.current.stableUpperThenLowerCount, 0)};
    verify(); atomic(resolve(directory, 'report.json'), JSON.stringify(report, null, 2) + '\n');
    console.log(JSON.stringify({completed: report.completed, meanPrevious_s: report.meanPreviousStableTime_s,
        meanCurrent_s: report.meanCurrentStableTime_s, upperThenLower: report.upperThenLowerCandidates,
        stableUpperThenLower: report.stableUpperThenLowerCandidates}));
}
