import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const directory = resolve('output/gnn-coverage-search/v1');
const oldTraining = resolve('output/gnn-long-training/v1');
const modelDirectory = resolve('algorithms/track_gnn/ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048');
const cases = read('output/gnn-cache/v1/api-cases.json');
const kitNumber = Number(process.argv.find(argument => argument.startsWith('--kit='))?.slice(6) ?? 0);
assert(Number.isInteger(kitNumber) && kitNumber >= 0 && kitNumber <= 12);
mkdirSync(directory, {recursive: true});
for (const folder of ['records', 'step-cache']) mkdirSync(resolve(directory, folder), {recursive: true});
const physicsSHA256 = sha(readFileSync('packages/marble-physics/simulate.mjs'));
const sources = ['scripts/evaluate_gnn_coverage.mjs', 'scripts/design_gnn_coverage.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v9.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-coverage-search-policy-v1.mjs',
    'scripts/lib/gnn-offline-scorer.mjs', 'scripts/lib/gnn-extension-step-check.mjs'];
const current = {version: 'gnn-generator-coverage-comparison-v1', clientDate: '2026-11-18',
    budget: 64, beamWidth: 4, seed: 20261110, layers: [1, 2, 3, 4], kits: 12,
    modelDirectory, modelManifestSHA256: sha(readFileSync(resolve(modelDirectory, 'review-manifest.json'))),
    physicsSHA256, runtimeManifestSHA256: sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),
    sourcePins: Object.fromEntries(sources.map(file => [file, sha(readFileSync(file))])),
    inputs: cases.map(row => ({number: row.number, input: row.input})),
    comparison: 'Frozen v8 and v9 from-empty search with identical active checkpoint ensemble, inventory, node budget, seed and beam width',
    stableSelection: {frequencies: [1920, 3840, 7680], maximumChecked: 4, relativeSpread: .05},
    teacherRoutesInjected: false, weightsRetrained: false, independentTest: false};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), current);
else writeFileSync(protocolFile, JSON.stringify(current, null, 2) + '\n', {flag: 'wx'});
const protocol = read(protocolFile);
function verifyPins() {
    for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
    assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')), protocol.runtimeManifestSHA256);
    assert.equal(sha(readFileSync('packages/marble-physics/simulate.mjs')), physicsSHA256);
    assert.equal(sha(readFileSync('apps/web/public/vendor/marble-sim.mjs')), physicsSHA256);
    const manifest = read(resolve(modelDirectory, 'review-manifest.json'));
    for (const [file, pin] of Object.entries(manifest.files)) assert.equal(sha(readFileSync(resolve(modelDirectory, file))), pin);
}
verifyPins();
function atomic(file, bytes) {
    const temporary = file + '.' + process.pid + '.tmp';
    writeFileSync(temporary, bytes); renameSync(temporary, file);
}
async function child(script, args, input, prefix) {
    const processChild = spawn(process.execPath, [script, ...args], {windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']});
    const output = [], error = [];
    processChild.stdout.on('data', chunk => {output.push(chunk); process.stdout.write(chunk);});
    processChild.stderr.on('data', chunk => error.push(chunk));
    processChild.stdin.end(input ? JSON.stringify(input) : undefined);
    const code = await new Promise((done, fail) => {processChild.once('error', fail); processChild.once('close', done);});
    writeFileSync(prefix + '-stdout.log', Buffer.concat(output));
    writeFileSync(prefix + '-stderr.log', Buffer.concat(error));
    assert.equal(code, 0, Buffer.concat(error).toString());
}
installExactQueryCache();
async function measure(entry) {
    const key = sha(stable(entry.static)), file = resolve(directory, 'records', key + '.json.gz');
    for (const candidate of [file, resolve(oldTraining, 'comparison/records', key + '.json.gz')]) {
        if (!existsSync(candidate)) continue;
        const value = packed(candidate);
        assert.equal(value.physicsSHA256, physicsSHA256);
        assert.equal(stable(value.entry.static), stable(entry.static));
        assert.equal(value.productionParity.passed, true);
        return value;
    }
    const value = {entry, physicsSHA256, ...await simulatePose3dCandidate(entry)};
    assert.equal(value.productionParity.passed, true);
    atomic(file, gzipSync(JSON.stringify(value)));
    return value;
}
async function stableBest(entries, rows) {
    const successful = rows.filter(row => row.label.status === 'success').sort((a, b) =>
        b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s
        || a.candidateId.localeCompare(b.candidateId)).slice(0, protocol.stableSelection.maximumChecked);
    const checks = [];
    for (const row of successful) {
        const entry = entries.find(candidate => candidate.candidateId === row.candidateId), measurements = [{frequency: 3840, label: row.label}];
        const key = sha(stable(entry.static));
        for (const frequency of [1920, 7680]) {
            const file = resolve(directory, 'step-cache', key + '-' + frequency + '.json.gz');
            const available = [file, resolve(oldTraining, 'comparison/step-cache', key + '-' + frequency + '.json.gz'),
                resolve(oldTraining, 'qualification', key + '-' + frequency + '.json.gz')].find(existsSync);
            const value = available ? packed(available) : await checkExtensionAtFrequency(entry, frequency);
            assert.equal(value.originalSHA256, physicsSHA256);
            assert.equal(stable(value.record.plan), stable(entry.static.plan));
            assert.equal(stable(value.record.scheme), stable(entry.static.scheme));
            if (!available) atomic(file, gzipSync(JSON.stringify(value)));
            measurements.push({frequency, label: value.label});
        }
        const passed = measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = passed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b) / times.length) : null;
        const stablePassed = passed && spread <= protocol.stableSelection.relativeSpread;
        checks.push({candidateId: row.candidateId, stable: stablePassed, spread, measurements});
        if (stablePassed) return {candidateId: row.candidateId, time_s: row.label.successfulEffectiveMotionTime_s,
            functional: row.functional, total: row.total, layers: row.layers, checks};
    }
    return {candidateId: null, time_s: 0, functional: 0, total: 0, layers: null, checks};
}
async function evaluate(number) {
    const test = cases.find(row => row.number === number), prefix = 'kit-' + String(number).padStart(2, '0');
    const folder = resolve(directory, prefix);
    mkdirSync(folder, {recursive: true});
    const {arm, ...input} = test.input;
    assert.equal(input.budget, protocol.budget);
    assert.equal(input.beamWidth, protocol.beamWidth);
    assert.equal(input.seed, protocol.seed);
    if (!existsSync(resolve(folder, 'design.json'))) await child('scripts/design_gnn_coverage.mjs', [],
        {input, modelDirectory, directory: folder}, resolve(folder, 'design'));
    const design = read(resolve(folder, 'design.json'));
    assert.deepEqual(design.input, input);
    assert.equal(design.modelManifestSHA256, protocol.modelManifestSHA256);
    assert(design.diagnostics.expanded <= input.budget);
    assert.equal(design.diagnostics.alignedModePruned, 0);
    const oldDesign = read(resolve('output/gnn-length-search/v1', prefix + '-platform-design.json'));
    const baseline = read(resolve(oldTraining, 'comparison', prefix + '-result.json'));
    assert.deepEqual(baseline.input, input);
    const rows = [];
    for (const entry of design.entries) {
        const value = await measure(entry);
        rows.push({candidateId: entry.candidateId, total: entry.prediction.totalEntities,
            functional: entry.prediction.functionalEntities, support: entry.prediction.supportEntities,
            layers: entry.prediction.actualLayers, label: value.label});
        console.log(JSON.stringify({kit: number, phase: 'physics', candidateId: entry.candidateId, functional: entry.prediction.functionalEntities, status: value.label.status}));
    }
    const passed = rows.filter(row => row.label.status === 'success');
    const stableChoice = await stableBest(design.entries, rows);
    const bestDefault = Math.max(0, ...passed.map(row => row.label.successfulEffectiveMotionTime_s));
    const oldMaximumFunctional = Math.max(0, ...oldDesign.entries.map(row => row.prediction.functionalEntities));
    const value = {kitNumber: number, input, version: design.diagnostics.version,
        oldTime_s: baseline.oldTime_s, newTime_s: bestDefault,
        oldStable: baseline.oldStable, newStable: stableChoice,
        stableOutcome: stableChoice.time_s > baseline.oldStable.time_s + 1 / 240 ? 'improved'
            : stableChoice.time_s < baseline.oldStable.time_s - 1 / 240 ? 'regressed' : 'tie',
        oldMaximumFunctional, maximumFunctional: Math.max(0, ...rows.map(row => row.functional)),
        maximumSuccessfulFunctional: Math.max(0, ...passed.map(row => row.functional)),
        candidateCount: rows.length, successfulCount: passed.length, elapsed_s: design.elapsed_s,
        expanded: design.diagnostics.expanded, alignedModePruned: design.diagnostics.alignedModePruned,
        expandedByLayer: design.diagnostics.allocation.expandedByLayer, rows};
    verifyPins();
    atomic(resolve(folder, 'result.json'), JSON.stringify(value, null, 2) + '\n');
    console.log(JSON.stringify({kit: number, phase: 'complete', maximumFunctional: value.maximumFunctional,
        maximumSuccessfulFunctional: value.maximumSuccessfulFunctional, oldStable_s: value.oldStable.time_s,
        newStable_s: value.newStable.time_s, outcome: value.stableOutcome}));
    return value;
}
if (kitNumber) {
    await evaluate(kitNumber);
} else {
    const selected = process.argv.find(value => value.startsWith('--kits='))?.slice(7).split(',').map(Number)
        ?? cases.map(row => row.number);
    assert(selected.every(number => cases.some(row => row.number === number)));
    const queue = [...selected];
    async function worker() {
        for (;;) {
            const number = queue.shift();
            if (number === undefined) return;
            const prefix = 'kit-' + String(number).padStart(2, '0');
            if (existsSync(resolve(directory, prefix, 'result.json'))) continue;
            await child('scripts/evaluate_gnn_coverage.mjs', ['--kit=' + number], null, resolve(directory, prefix + '-worker'));
        }
    }
    await Promise.all([worker(), worker()]);
    const results = selected.map(number => read(resolve(directory, 'kit-' + String(number).padStart(2, '0'), 'result.json')));
    const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
    const report = {completed: results.length === 12, protocol, kits: results,
        stable: {improved: results.filter(row => row.stableOutcome === 'improved').length,
            regressed: results.filter(row => row.stableOutcome === 'regressed').length,
            tied: results.filter(row => row.stableOutcome === 'tie').length,
            meanOldTime_s: mean(results.map(row => row.oldStable.time_s)),
            meanNewTime_s: mean(results.map(row => row.newStable.time_s))},
        meanOldMaximumFunctional: mean(results.map(row => row.oldMaximumFunctional)),
        meanMaximumFunctional: mean(results.map(row => row.maximumFunctional)),
        meanMaximumSuccessfulFunctional: mean(results.map(row => row.maximumSuccessfulFunctional)),
        meanDesignTime_s: mean(results.map(row => row.elapsed_s)),
        allAlignedModesCovered: results.every(row => row.alignedModePruned === 0)};
    verifyPins();
    atomic(resolve(directory, 'report.json'), JSON.stringify(report, null, 2) + '\n');
    console.log(JSON.stringify({completed: report.completed, stable: report.stable,
        meanMaximumFunctional: report.meanMaximumFunctional, meanMaximumSuccessfulFunctional: report.meanMaximumSuccessfulFunctional}));
}
