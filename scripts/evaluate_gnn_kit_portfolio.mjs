import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {adaptRouteToKit, fitsInventory} from './lib/gnn-kit-route-transfer.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const directory = resolve('output/gnn-kit-refinement/v1');
const physicsSHA256 = sha(readFileSync('algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'));
const runtimeSHA256 = sha(readFileSync('algorithms/track_gnn/runtime-manifest.json'));
const frequencies = [1920, 3840, 7680], relativeSpreadLimit = .05;
const cases = read('output/gnn-cache/v1/api-cases.json');
for (const folder of ['physical-cache', 'step-cache', 'kits']) mkdirSync(resolve(directory, folder), {recursive: true});
installExactQueryCache();
let newPhysicsRuns = 0, reusedPhysicsRuns = 0, newStepRuns = 0;
const key = entry => sha(stable({runtimeSHA256, physicsSHA256, static: entry.static}));
function write(file, value) {
    writeFileSync(file + '.tmp', gzipSync(JSON.stringify(value)));
    renameSync(file + '.tmp', file);
}
async function evaluate(entry, sourceFile) {
    const file = resolve(directory, 'physical-cache', key(entry) + '.json.gz');
    let result;
    if (existsSync(file)) {result = packed(file); reusedPhysicsRuns++;}
    else if (sourceFile) {
        result = packed(sourceFile);
        assert.equal(result.physicsSHA256, physicsSHA256);
        assert.equal(stable(result.entry.static), stable(entry.static));
        reusedPhysicsRuns++;
        await write(file, result);
    } else {
        result = {entry, physicsSHA256, runtimeSHA256, ...await simulatePose3dCandidate(entry)};
        newPhysicsRuns++;
        await write(file, result);
    }
    assert.equal(result.physicsSHA256, physicsSHA256);
    assert.equal(stable(result.entry.static), stable(entry.static));
    return {entry, physicalKey: key(entry), label: result.label, quality: result.quality,
        productionParity: result.productionParity, stepSHA256: result.record.stepSHA256};
}
async function check(candidate) {
    const measurements = [];
    for (const frequency of frequencies) {
        const file = resolve(directory, 'step-cache', candidate.physicalKey + '-' + frequency + '.json.gz');
        let result;
        if (existsSync(file)) result = packed(file);
        else {
            const previousRecord = resolve('output/gnn-local-extension/v1/records', candidate.entry.candidateId + '.json.gz');
            const previousStep = resolve('output/gnn-local-extension/v1/step-checks', candidate.entry.candidateId + '-' + frequency + '.json.gz');
            if (existsSync(previousRecord) && existsSync(previousStep)
                && stable(packed(previousRecord).entry.static) === stable(candidate.entry.static)) result = packed(previousStep);
            else {
                result = await checkExtensionAtFrequency(candidate.entry, frequency);
                newStepRuns++;
            }
            await write(file, result);
        }
        assert.equal(result.originalSHA256, physicsSHA256);
        if (frequency === 3840) assert.equal(result.record.stepSHA256, candidate.stepSHA256);
        measurements.push({frequency, label: result.label, quality: result.quality});
    }
    const allPassed = measurements.every(row => row.label.status === 'success');
    const times = measurements.map(row => row.label.successfulEffectiveMotionTime_s);
    const relativeSpread = allPassed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b, 0) / times.length) : null;
    return {candidateId: candidate.entry.candidateId, physicalKey: candidate.physicalKey,
        stable: allPassed && relativeSpread <= relativeSpreadLimit, allPassed, relativeSpread, measurements};
}
function selectSearchEntries(entries) {
    const chosen = new Map();
    // Cover every offered layer and retain its longest candidate, then the scored first candidate.
    for (const layer of [1, 2, 3, 4]) {
        const rows = entries.filter(entry => entry.prediction.actualLayers === layer);
        const longest = [...rows].sort((a, b) => b.prediction.functionalEntities - a.prediction.functionalEntities)[0];
        for (const entry of [longest, rows[0]]) if (entry) chosen.set(entry.candidateId, entry);
    }
    return [...chosen.values()];
}
const shared = read('output/gnn-local-extension/v1/stability.json').selected
    .filter(row => row.functionalEntities >= 8)
    .map(row => ({...packed(resolve('output/gnn-local-extension/v1/records', row.candidateId + '.json.gz')),
        sourceFile: resolve('output/gnn-local-extension/v1/records', row.candidateId + '.json.gz')}));
const previousKitOne = resolve(directory, 'kits/kit-01.json');
if (existsSync(previousKitOne)) {
    const selected = read(previousKitOne).selected;
    if (selected.verification.stable && selected.entry.prediction.functionalEntities >= 10)
        shared.push({entry: selected.entry, sourceFile: resolve(directory, 'physical-cache', selected.physicalKey + '.json.gz')});
}
const report = {version: 'twelve-kit-local-refinement-v1', runtimeSHA256, physicsSHA256,
    frequencies, relativeSpreadLimit, selection: 'Best verified effective time among the finite baseline, search portfolio and local extensions.',
    qualification: {developmentSelection: true, sixSettingQualified: false, realWorldValidated: false, trainingEligible: false}, kits: []};
function save() {
    Object.assign(report, {updatedAt: new Date().toISOString(), newPhysicsRuns, reusedPhysicsRuns, newStepRuns});
    writeFileSync(resolve(directory, 'report.json'), JSON.stringify(report, null, 2) + '\n');
}
for (const test of cases) {
    const prefix = 'kit-' + String(test.number).padStart(2, '0');
    const required = [resolve(directory, prefix + '-local/summary.json'),
        ...['auto128', 'fixed64'].map(suffix => resolve(directory, prefix + '-' + suffix, 'design.json'))];
    while (!required.every(existsSync)) await new Promise(done => setTimeout(done, 5000));
    const {arm, ...input} = test.input;
    const baselineRound = read(resolve('output/gnn-length-search/v1', prefix + '-platform-design.json'));
    const baselineComparison = read(resolve('output/gnn-length-search/v1', prefix + '-platform-comparison.json'));
    const oldBest = baselineRound.entries.find(entry => entry.candidateId === baselineComparison.bestCandidateId);
    const items = new Map(), origins = new Map();
    function add(entry, origin, sourceFile) {
        if (!fitsInventory(entry, input)) throw Error('Stock exceeded for kit ' + test.number);
        const id = key(entry);
        if (!items.has(id)) items.set(id, {entry, sourceFile});
        if (!origins.has(id)) origins.set(id, []);
        origins.get(id).push(origin);
    }
    add(oldBest, {kind: 'existing-default', searchId: baselineRound.searchId});
    const localDir = resolve(directory, prefix + '-local');
    const localResults = read(resolve(localDir, 'results.json'));
    // All locally evaluated attempts remain in their full log, including failures.
    const successes = localResults.rows.filter(row => row.label.status === 'success')
        .sort((a, b) => b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s);
    for (const row of successes) {
        const sourceFile = resolve(localDir, 'records', row.candidateId + '.json.gz');
        add(packed(sourceFile).entry, {kind: 'kit-local-extension'}, sourceFile);
    }
    const searchCoverage = [];
    for (const suffix of ['auto128', 'fixed64']) {
        const folder = resolve(directory, prefix + '-' + suffix);
        const round = read(resolve(folder, 'design.json')), searchInput = read(resolve(folder, 'input.json'));
        const selected = selectSearchEntries(round.entries);
        searchCoverage.push({configuration: suffix, input: searchInput, offered: round.entries.length, simulated: selected.length,
            offeredByLayer: Object.fromEntries([1, 2, 3, 4].map(layer => [layer, round.entries.filter(entry => entry.prediction.actualLayers === layer).length]))});
        for (const entry of selected) add(entry, {kind: 'from-empty-GNN', configuration: suffix});
    }
    for (const original of shared) {
        const adapted = adaptRouteToKit(original.entry, input);
        // Include each replacement model before additional rotations of the same model.
        adapted.sort((a, b) => (a.localAdaptation?.replacementModel ?? '').localeCompare(b.localAdaptation?.replacementModel ?? '') || a.candidateId.localeCompare(b.candidateId));
        const firstByModel = new Map();
        for (const entry of adapted) if (!firstByModel.has(entry.localAdaptation?.replacementModel)) firstByModel.set(entry.localAdaptation?.replacementModel, entry);
        const chosen = [...new Map([...firstByModel.values(), ...adapted].map(entry => [entry.candidateId, entry])).values()].slice(0, 8);
        for (const entry of chosen) add(entry, {kind: entry.localAdaptation ? 'cross-kit-real-channel-replacement' : 'identical-geometry-transfer', sourceKit: 1},
            entry === original.entry ? original.sourceFile : undefined);
    }
    const rows = [];
    for (const [id, item] of items) {
        const measured = await evaluate(item.entry, item.sourceFile);
        rows.push({...measured, origins: origins.get(id)});
        console.log(JSON.stringify({kit: test.number, candidate: item.entry.candidateId, status: measured.label.status,
            blocks: item.entry.prediction.functionalEntities, time: measured.label.successfulEffectiveMotionTime_s}));
    }
    const passed = rows.filter(row => row.label.status === 'success').sort((a, b) =>
        b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s || a.entry.candidateId.localeCompare(b.entry.candidateId));
    const checks = [];
    let selected;
    for (const row of passed) {
        const verification = await check(row);
        checks.push(verification);
        if (verification.stable) {selected = {...row, verification}; break;}
    }
    assert(selected, 'No numerically stable candidate for ' + prefix);
    const value = {kitNumber: test.number, kitId: test.kitId, kitVersion: test.kitVersion, projectId: test.projectId,
        input, baseline: {candidateId: oldBest.candidateId, time_s: baselineComparison.bestSuccessfulTime_s,
            functionalEntities: oldBest.prediction.functionalEntities, actualLayers: oldBest.prediction.actualLayers},
        searchCoverage, localAttempts: localResults.rows.length - 1,
        evaluated: rows.length, passed: passed.length, selected, checks, rows};
    writeFileSync(resolve(directory, 'kits', prefix + '.json'), JSON.stringify(value, null, 2) + '\n');
    report.kits.push({kitNumber: test.number, kitId: test.kitId, baseline: value.baseline, candidateId: selected.entry.candidateId,
        functionalEntities: selected.entry.prediction.functionalEntities, supportEntities: selected.entry.prediction.supportEntities,
        actualLayers: selected.entry.prediction.actualLayers, time_s: selected.label.successfulEffectiveMotionTime_s,
        relativeSpread: selected.verification.relativeSpread, improved: selected.label.successfulEffectiveMotionTime_s > value.baseline.time_s,
        evaluated: rows.length, passed: passed.length, checked: checks.length, searchCoverage, localAttempts: value.localAttempts});
    save();
    console.log(JSON.stringify({kit: test.number, bestTime_s: selected.label.successfulEffectiveMotionTime_s, stable: true}));
}
save();
