import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { gunzipSync } from 'node:zlib';
import { createResultCache, DEFAULT_CACHE_SECONDS } from '../algorithms/track_gnn/result-cache.mjs';
import {
    ARM, MODEL_ID, MODEL_DIRECTORY, LEGACY_CACHE_REVISION, singleLayerModel,
    singleLayerDesignView, singleLayerPhysicalRow, singleLayerComparison,
} from '../algorithms/track_gnn/scripts/lib/platform-single-layer-v1.mjs';
import { sha, stable } from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file));
const source = resolve('output/search-rule-comparison/v1');
const destination = resolve('output/gnn-single-layer-platform/v1');
const runtime = resolve('algorithms/track_gnn');
const manifestFile = resolve(runtime, 'runtime-manifest.json');
const baseline = read(resolve(source, 'protocol.json'));
const report = read(resolve(source, 'report.json'));
const final = read(resolve(source, 'final-summary.json'));
const physicalPins = read(resolve(source, 'physical-record-manifest.json'));
const budgetReport = read('output/single-layer-search-budget/v1/report.json');
const budget512 = read('output/single-layer-search-budget/v1/search-512.json');
const before = readFileSync(manifestFile);
const manifest = JSON.parse(before);
assert(sha(before) === baseline.runtimePin || manifest.singleLayerModelId === MODEL_ID);
assert.equal(baseline.runtimePin, LEGACY_CACHE_REVISION);
assert(report.completed && final.audit.passed && final.audit.matchedPairs === 36 && budgetReport.completed);
assert.equal(report.protocolKey, sha(stable(baseline)));
assert.deepEqual(report.summary, final.summary);
const budgetProtocol = read('output/single-layer-search-budget/v1/protocol.json');
assert.equal(budgetProtocol.baselineReportSHA256, sha(readFileSync(resolve(source, 'report.json'))));
assert.equal(budgetReport.protocolKey, sha(stable(budgetProtocol)));
assert.equal(budgetReport.protocolKey, budget512.protocolKey);
const budgetRunner = readFileSync('scripts/evaluate_single_layer_search_budget.mjs');
assert.equal(sha(budgetRunner), budgetProtocol.runnerSHA256);

function write(file, value) {
    const temporary = file + '.tmp';
    writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n');
    renameSync(temporary, file);
}
function verifyPins(pins) {
    for (const [file, pin] of Object.entries(pins)) assert.equal(sha(readFileSync(file)), pin, file);
}

verifyPins({ ...baseline.sourcePins, ...baseline.physicsPins });
mkdirSync(destination, { recursive: true });
const backup = resolve(destination, 'previous-runtime-manifest.json');
if (!existsSync(backup)) {
    assert.equal(sha(before), baseline.runtimePin);
    writeFileSync(backup, before, { flag: 'wx' });
}
assert.equal(sha(readFileSync(backup)), baseline.runtimePin);
const adapted = [
    'bounded-planning-cache', 'gnn-fair-root-search', 'opening-exploration-frontier',
    'single-layer-clock-check', 'single-layer-guided-search', 'single-layer-long-sampler',
    'single-layer-opening-search-v2',
].map(name => name + '.mjs');
for (const file of adapted) {
    const bytes = readFileSync(resolve('scripts/lib', file));
    const expected = baseline.sourcePins['scripts/lib/' + file];
    if (expected) assert.equal(sha(bytes), expected, file);
    writeFileSync(resolve(runtime, 'scripts/lib', file),
        bytes.toString('utf8').replaceAll('../../algorithms/track_gnn/scripts/lib/', './'));
}
const manifestBytes = readFileSync(resolve(baseline.model, 'review-manifest.json'));
assert.equal(sha(manifestBytes), baseline.modelManifestPin);
for (const [file, pin] of Object.entries(baseline.modelFiles)) {
    const bytes = readFileSync(resolve(baseline.model, file));
    assert.equal(sha(bytes), pin, file);
    mkdirSync(resolve(MODEL_DIRECTORY, file, '..'), { recursive: true });
    writeFileSync(resolve(MODEL_DIRECTORY, file), bytes);
}
writeFileSync(resolve(MODEL_DIRECTORY, 'review-manifest.json'), manifestBytes);

const metadataFile = resolve(runtime, 'metadata.json');
const metadata = read(metadataFile);
const bestByKit = new Map();
for (const row of report.summary.paired) {
    const previous = bestByKit.get(row.kit);
    if (row.newRules.bestTime_s !== null && (!previous || row.newRules.bestTime_s > previous.newRules.bestTime_s)) {
        bestByKit.set(row.kit, row);
    }
}
assert.equal(bestByKit.size, 12);
const seedKey = inventory => Object.keys(inventory).sort().map(key => key + ':' + inventory[key]).join(',');
const defaultSeedsByStock = Object.fromEntries([...bestByKit.values()].map(best => {
    const row = report.cases.find(candidate => candidate.kit === best.kit && candidate.seed === best.seed);
    return [seedKey(row.input.inventory), best.seed];
}));
assert.equal(Object.keys(defaultSeedsByStock).length, 12);
metadata.arms = [...new Set([...metadata.arms, ARM])];
metadata.renderedSingleLayer = { ...singleLayerModel(), defaultSeedsByStock };
write(metadataFile, metadata);

const files = [
    'metadata.json', 'service.mjs', 'result-cache.mjs',
    'scripts/lib/platform-web-v14.mjs', 'scripts/lib/platform-web-v16.mjs',
    'scripts/lib/platform-single-layer-v1.mjs', 'scripts/lib/rendered-pose3d-boundary-scorer-v1.mjs',
    'scripts/run-platform-single-layer-design-v1.mjs', 'scripts/run-platform-single-layer-compare-v1.mjs',
    ...adapted.map(file => 'scripts/lib/' + file),
    ...[...Object.keys(baseline.modelFiles), 'review-manifest.json']
        .map(file => 'ml/experiments/platform-single-layer/v1/' + file),
];
assert(!files.includes('assets/vendor/wemove-numerics/v1/marble-sim.mjs'));
for (const file of files) {
    const bytes = readFileSync(resolve(runtime, file));
    manifest.entries[file] = {
        sha256: sha(bytes), bytes: bytes.length, upstreamSHA256: manifest.entries[file]?.upstreamSHA256 ?? null,
    };
}
manifest.singleLayerModelId = MODEL_ID;
for (const [file, pin] of Object.entries(manifest.entries)) {
    assert.equal(sha(readFileSync(resolve(runtime, file))), pin.sha256, file);
}
write(manifestFile, manifest);
const revision = sha(readFileSync(manifestFile));
const cache = createResultCache({
    root: runtime, directory: resolve('.local-data/gnn-cache'), revision, modelId: MODEL_ID,
    ttlSeconds: Number(process.env.GNN_CACHE_TTL_SECONDS || DEFAULT_CACHE_SECONDS),
});

function addCase(input, design, jobs, bestExpectedTime, fromBaseline, measuredAt) {
    const result = { searchId: randomUUID(), arm: ARM,
        ...singleLayerDesignView(input, design.candidates, design.diagnostics) };
    const round = { ...result, input, evidenceSource: fromBaseline ? 'matched-search-rules-v1' : 'search-budget-v1' };
    const values = [], records = new Map();
    for (const [index, candidate] of design.candidates.entries()) {
        const entry = result.entries[index];
        const job = fromBaseline ? jobs[candidate.jobId]
            : jobs.find(checked => checked.file.endsWith(sha(stable(candidate.static)) + '.json.gz'));
        assert(job && job.status === 'checked');
        const raw = readFileSync(job.file);
        if (fromBaseline) assert.equal(sha(raw), physicalPins[job.file]);
        const physics = JSON.parse(gunzipSync(raw));
        assert.deepEqual(physics.entry.static, entry.static);
        assert.deepEqual(physics.label, job.label);
        assert.equal(physics.record.environmentHash, entry.environmentHash);
        assert.equal(physics.productionParity.originalSHA256, baseline.physicsPins['packages/marble-physics/simulate.mjs']);
        assert(physics.productionParity.passed && physics.productionParity.exactTraceAndSimulation);
        assert.deepEqual(physics.record.parameters.gravity, [0, 0, -9.81]);
        assert.equal(physics.record.parameters.dt, Math.fround(1 / 3840));
        const checkFiles = [1920, 7680].map(hz => job.file.replace('.json.gz', '-clock-' + hz + '.json.gz'));
        if (job.label.status === 'success') {
            for (const file of checkFiles) {
                const probe = readFileSync(file);
                if (fromBaseline) assert.equal(sha(probe), physicalPins[file]);
            }
            assert.equal(job.qualification.runs.length, 3);
        }
        values.push(singleLayerPhysicalRow(entry, job));
        records.set(entry.candidateId, physics.record);
    }
    const comparison = singleLayerComparison(round, randomUUID(), values, records);
    assert.equal(comparison.bestSuccessfulTime_s, bestExpectedTime);
    const entry = cache.seed({ ...input, arm: ARM }, result, round, comparison, measuredAt);
    assert(entry.comparison?.threeStepStabilityChecked === true);
    return { seed: input.seed, budget: input.budget, key: entry.key,
        bestTime_s: comparison.bestSuccessfulTime_s, candidateCount: result.entries.length };
}

const warmed = [];
const baselineTime = new Date((await import('node:fs')).statSync(resolve(source, 'report.json')).mtimeMs).toISOString();
for (const row of report.cases) {
    assert.equal(row.input.budget, 256);
    assert.deepEqual(row.input, row.arms.newRules.input);
    const expected = report.summary.paired.find(test => test.kit === row.kit && test.seed === row.seed);
    warmed.push({ kit: row.kit, ...addCase(row.input, row.arms.newRules, report.jobs, expected.newRules.bestTime_s, true, baselineTime) });
}
const probe = budgetReport.results.find(row => row.budget === 512);
const probeTime = new Date((await import('node:fs')).statSync('output/single-layer-search-budget/v1/report.json').mtimeMs).toISOString();
warmed.push({ kit: budgetProtocol.kit, ...addCase({ ...budgetProtocol.input, budget: 512 },
    budget512, budgetReport.jobs, probe.bestTime_s, false, probeTime) });
verifyPins(baseline.physicsPins);
const install = { installed: true, modelId: MODEL_ID, arm: ARM, manifestSHA256: revision,
    modelManifestSHA256: sha(manifestBytes), filesVerified: Object.keys(manifest.entries).length,
    verifiedBudgets: [256, 512], defaultBudget: 256, defaultSeedsByStock, warmed, installedAt: new Date().toISOString() };
write(resolve(destination, 'deployment.json'), install);
console.log(JSON.stringify({ installed: true, modelId: MODEL_ID, cached: warmed.length, filesVerified: install.filesVerified }));
