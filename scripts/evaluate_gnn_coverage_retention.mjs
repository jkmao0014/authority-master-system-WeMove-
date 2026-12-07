import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {gzipSync, gunzipSync} from 'node:zlib';
import {retainCoverageResult} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v10.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {pose3dEnvironment} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const source = resolve('output/gnn-coverage-search/v1'), directory = resolve('output/gnn-coverage-search/v2');
const training = resolve('output/gnn-long-training/v1');
const kitNumber = Number(process.argv.find(value => value.startsWith('--kit='))?.slice(6) ?? 0);
assert(Number.isInteger(kitNumber) && kitNumber >= 0 && kitNumber <= 12);
for (const folder of ['', 'records', 'step-cache']) mkdirSync(resolve(directory, folder), {recursive: true});
const baseProtocol = read(resolve(source, 'protocol.json'));
const files = ['scripts/evaluate_gnn_coverage_retention.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v10.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v9.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-coverage-search-policy-v1.mjs',
    'scripts/lib/gnn-extension-step-check.mjs'];
const protocol = {version: 'coverage-score-core-retention-v1', clientDate: '2026-11-18',
    baseProtocolSHA256: sha(readFileSync(resolve(source, 'protocol.json'))),
    modelManifestSHA256: baseProtocol.modelManifestSHA256, physicsSHA256: baseProtocol.physicsSHA256,
    budget: 64, beamWidth: 4, seed: 20261110, layers: [1, 2, 3, 4],
    maximumCandidatesPerLayer: 6, maximumStableChecks: 4,
    sourcePins: Object.fromEntries(files.map(file => [file, sha(readFileSync(file))])),
    additionalSearchExpansions: 0, additionalScoringQueries: 0,
    selectionUsesPhysicalLabels: false, independentTest: false,
    qualification: 'Development correction of candidate retention. Reuses the full frozen v9 search archives and scores. Physical outcomes are consulted after deterministic retention.'};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), protocol);
else writeFileSync(protocolFile, JSON.stringify(protocol, null, 2) + '\n', {flag: 'wx'});
function verify() {
    for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
    assert.equal(sha(readFileSync('packages/marble-physics/simulate.mjs')), protocol.physicsSHA256);
}
function atomic(file, value) {
    const temporary = file + '.' + process.pid + '.tmp';
    writeFileSync(temporary, value); renameSync(temporary, file);
}
installExactQueryCache();
async function measure(entry) {
    const key = sha(stable(entry.static));
    const available = [resolve(directory, 'records', key + '.json.gz'), resolve(source, 'records', key + '.json.gz'),
        resolve(training, 'comparison/records', key + '.json.gz')].find(existsSync);
    const value = available ? packed(available) : {entry, physicsSHA256: protocol.physicsSHA256, ...await simulatePose3dCandidate(entry)};
    assert.equal(value.physicsSHA256, protocol.physicsSHA256);
    assert.equal(stable(value.entry.static), stable(entry.static));
    assert.equal(value.productionParity.passed, true);
    if (!available) atomic(resolve(directory, 'records', key + '.json.gz'), gzipSync(JSON.stringify(value)));
    return value;
}
async function stableChoice(entries, rows) {
    const candidates = rows.filter(row => row.label.status === 'success').sort((a, b) =>
        b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s || a.candidateId.localeCompare(b.candidateId)).slice(0, 4);
    const checks = [];
    for (const row of candidates) {
        const entry = entries.find(candidate => candidate.candidateId === row.candidateId), key = sha(stable(entry.static));
        const measurements = [{frequency: 3840, label: row.label}];
        for (const frequency of [1920, 7680]) {
            const name = key + '-' + frequency + '.json.gz';
            const available = [resolve(directory, 'step-cache', name), resolve(source, 'step-cache', name),
                resolve(training, 'comparison/step-cache', name), resolve(training, 'qualification', name)].find(existsSync);
            const value = available ? packed(available) : await checkExtensionAtFrequency(entry, frequency);
            assert.equal(value.originalSHA256, protocol.physicsSHA256);
            assert.equal(stable(value.record.plan), stable(entry.static.plan));
            assert.equal(stable(value.record.scheme), stable(entry.static.scheme));
            if (!available) atomic(resolve(directory, 'step-cache', name), gzipSync(JSON.stringify(value)));
            measurements.push({frequency, label: value.label});
        }
        const allPassed = measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = allPassed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b) / times.length) : null;
        const passed = allPassed && spread <= .05;
        checks.push({candidateId: row.candidateId, stable: passed, spread, measurements});
        if (passed) return {...row, time_s: row.label.successfulEffectiveMotionTime_s, checks};
    }
    return {candidateId: null, time_s: 0, functional: 0, total: 0, layers: null, checks};
}
async function evaluate(number) {
    const prefix = 'kit-' + String(number).padStart(2, '0'), folder = resolve(directory, prefix);
    mkdirSync(folder, {recursive: true});
    const baseline = read(resolve(source, prefix, 'result.json'));
    const originalDesign = read(resolve(source, prefix, 'design.json'));
    const evidenceFile = resolve(source, prefix, 'search-evidence.json.gz');
    const result = retainCoverageResult(packed(evidenceFile), baseline.input);
    assert.equal(result.diagnostics.expanded, 64);
    assert.equal(result.diagnostics.alignedModePruned, 0);
    const entries = result.entries.map(candidate => {
        const candidateId = 'pose3d-prefix-' + candidate.key.slice(0, 24);
        const scheme = {...candidate.candidate.scheme, scheme_id: candidateId,
            name: '继续搜索GNN候选 · ' + candidate.actualLayers + '层 · ' + candidate.totalEntities + '块',
            description: '从套装库存和原始通道逐步搜索，支撑计入16块。候选尚需当前平台物理仿真复核。'};
        return {candidateId, environmentHash: pose3dEnvironment().environmentHash,
            static: {geometryFamily: 'rendered-pose3d', plan: candidate.candidate.plan, scheme},
            prediction: {...Object.fromEntries(['totalEntities', 'functionalEntities', 'supportEntities', 'actualLayers', 'routeLayers',
                'routeVisits', 'used', 'unused'].map(key => [key, candidate[key]])),
                valueProxy: candidate.prediction.score, captureScore: candidate.prediction.probability,
                predictedMovingTime_s: candidate.prediction.movingTime_s}};
    });
    const design = {input: baseline.input, entries, diagnostics: result.diagnostics,
        modelManifestSHA256: originalDesign.modelManifestSHA256, elapsed_s: originalDesign.elapsed_s,
        sourceEvidenceFile: evidenceFile, sourceEvidenceSHA256: sha(readFileSync(evidenceFile))};
    atomic(resolve(folder, 'design.json'), JSON.stringify(design, null, 2) + '\n');
    const rows = [];
    for (const entry of entries) {
        const value = await measure(entry);
        rows.push({candidateId: entry.candidateId, functional: entry.prediction.functionalEntities,
            total: entry.prediction.totalEntities, support: entry.prediction.supportEntities,
            layers: entry.prediction.actualLayers, label: value.label});
    }
    const selected = await stableChoice(entries, rows);
    const value = {kitNumber: number, input: baseline.input, candidateCount: rows.length,
        successfulCount: rows.filter(row => row.label.status === 'success').length,
        oldStable: baseline.oldStable, initialCoverageStable: baseline.newStable, newStable: selected,
        stableOutcome: selected.time_s > baseline.oldStable.time_s + 1 / 240 ? 'improved'
            : selected.time_s < baseline.oldStable.time_s - 1 / 240 ? 'regressed' : 'tie',
        oldMaximumFunctional: baseline.oldMaximumFunctional,
        maximumFunctional: Math.max(0, ...rows.map(row => row.functional)),
        maximumSuccessfulFunctional: Math.max(0, ...rows.filter(row => row.label.status === 'success').map(row => row.functional)),
        sourceEvidenceFile: evidenceFile, sourceEvidenceSHA256: design.sourceEvidenceSHA256, rows};
    verify();
    atomic(resolve(folder, 'result.json'), JSON.stringify(value, null, 2) + '\n');
    console.log(JSON.stringify({kit: number, phase: 'retention-complete', oldStable_s: value.oldStable.time_s,
        initialStable_s: value.initialCoverageStable.time_s, correctedStable_s: selected.time_s,
        maximumSuccessfulFunctional: value.maximumSuccessfulFunctional}));
}
if (kitNumber) await evaluate(kitNumber);
else {
    const selected = process.argv.find(value => value.startsWith('--kits='))?.slice(7).split(',').map(Number)
        ?? Array.from({length: 12}, (_, index) => index + 1);
    const queue = [...selected];
    async function worker() {
        for (;;) {
            const number = queue.shift(); if (number === undefined) return;
            const folder = resolve(directory, 'kit-' + String(number).padStart(2, '0'));
            if (existsSync(resolve(folder, 'result.json'))) continue;
            const child = spawn(process.execPath, ['scripts/evaluate_gnn_coverage_retention.mjs', '--kit=' + number],
                {windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
            const errors = [];
            child.stdout.on('data', value => process.stdout.write(value));
            child.stderr.on('data', value => errors.push(value));
            const code = await new Promise((done, fail) => {child.once('error', fail); child.once('close', done);});
            assert.equal(code, 0, Buffer.concat(errors).toString());
        }
    }
    await Promise.all([worker(), worker()]);
    const results = selected.map(number => read(resolve(directory, 'kit-' + String(number).padStart(2, '0'), 'result.json')));
    const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
    const report = {completed: results.length === 12, protocol, kits: results,
        stable: {meanOldTime_s: mean(results.map(row => row.oldStable.time_s)),
            meanInitialCoverageTime_s: mean(results.map(row => row.initialCoverageStable.time_s)),
            meanNewTime_s: mean(results.map(row => row.newStable.time_s)),
            improved: results.filter(row => row.stableOutcome === 'improved').length,
            regressed: results.filter(row => row.stableOutcome === 'regressed').length,
            tied: results.filter(row => row.stableOutcome === 'tie').length},
        maximumFunctional: Math.max(...results.map(row => row.maximumFunctional)),
        maximumSuccessfulFunctional: Math.max(...results.map(row => row.maximumSuccessfulFunctional))};
    verify(); atomic(resolve(directory, 'report.json'), JSON.stringify(report, null, 2) + '\n');
    console.log(JSON.stringify({completed: report.completed, stable: report.stable}));
}
