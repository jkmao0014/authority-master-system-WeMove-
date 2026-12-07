import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { Worker } from 'node:worker_threads';
import { extendValidatedRoute } from './lib/gnn-local-extension.mjs';
import { installBoundedPlanningCache } from './lib/bounded-planning-cache.mjs';
import { qualifyClocks } from './lib/single-layer-clock-check.mjs';
import { sha, stable } from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import { renderedCatalog } from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';

const read = file => JSON.parse(readFileSync(file));
const unpack = file => JSON.parse(gunzipSync(readFileSync(file)));
const original = resolve('output/search-rule-comparison/v1');
const reportFile = resolve(original, 'report.json');
const originalReport = read(reportFile);
const originalProtocol = read(resolve(original, 'protocol.json'));
const originalPhysicsRecords = read(resolve(original, 'physical-record-manifest.json'));
const { physicsPins } = originalProtocol;
const directory = resolve('output/kit08-single-layer-15-blocks/v1');
const records = resolve(directory, 'records');
const models = ['2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', 'MK'];
const kit = 8, seed = 2026112002;
assert(originalReport.completed);
assert.equal(originalReport.protocolKey, sha(stable(originalProtocol)));
const sample = originalReport.cases.find(row => row.kit === kit && row.seed === seed);
const pair = originalReport.summary.paired.find(row => row.kit === kit && row.seed === seed);
const source = originalReport.jobs[pair.newRules.bestJobId];
const parent = source.entry;
assert.equal(pair.newRules.bestBodies, 14);
assert(source.qualification.passed);
assert.equal(sha(readFileSync(source.file)), originalPhysicsRecords[source.file]);

function verifyPins(pins) {
    for (const [file, hash] of Object.entries(pins)) {
        assert.equal(sha(readFileSync(file)), hash, 'Changed file: ' + file);
    }
}
function save(file, value) {
    const temporary = file + '.tmp';
    writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n');
    renameSync(temporary, file);
}

verifyPins(physicsPins);
mkdirSync(records, { recursive: true });
const engineSHA256 = physicsPins['packages/marble-physics/simulate.mjs'];
const configuration = {
    kit, seed, expectedCandidates: 24, input: sample.input, parentHash: sha(stable(parent.static)),
    originalProtocolKey: originalReport.protocolKey, parentRecordSHA256: originalPhysicsRecords[source.file],
    physicsPins, clocks: [1920, 3840, 7680], maximumRelativeSpread: 0.05, timingMargin_s: 0.02,
    sourcePins: Object.fromEntries([
        'scripts/evaluate_kit08_single_layer_extension.mjs', 'scripts/lib/gnn-local-extension.mjs',
        'scripts/lib/bounded-planning-cache.mjs', 'scripts/lib/single-layer-clock-check.mjs',
        'scripts/lib/single-layer-physics-worker.mjs',
    ].map(file => [file, sha(readFileSync(file))])),
};
const configFile = resolve(directory, 'protocol.json');
if (existsSync(configFile)) assert.deepEqual(read(configFile), configuration);
else save(configFile, configuration);
const protocolKey = sha(stable(configuration));
console.log(JSON.stringify({ phase: 'generate', expectedCandidates: 24 }));
const candidateFile = resolve(directory, 'candidates.json');
let extension;
if (existsSync(candidateFile)) {
    extension = read(candidateFile);
    assert.equal(extension.protocolKey, protocolKey);
} else {
    installBoundedPlanningCache();
    extension = { ...extendValidatedRoute(parent, sample.input), protocolKey };
    save(candidateFile, extension);
}
assert.equal(extension.candidates.length, configuration.expectedCandidates);
assert.equal(new Set(extension.candidates.map(value => value.candidateId)).size, 24);
const { WTrack } = renderedCatalog();
const jobs = extension.candidates.map((entry, id) => {
    const { plan, scheme } = entry.static;
    const used = Object.fromEntries(models.map(model => [model, plan.entities.filter(e => e.model === model).length]));
    assert.equal(plan.entities.length, 15);
    assert.equal(new Set(plan.visits.map(visit => visit.id)).size, 15);
    assert(plan.entities.every(e => e.center_mm[2] === 24) && entry.prediction.supportEntities === 0);
    assert(models.every(model => used[model] === sample.input.inventory[model + '.glb']));
    assert.equal(entry.localExtension.insertedModel, '12');
    assert.deepEqual(scheme.ball, parent.static.scheme.ball);
    assert(WTrack.simulationReady(scheme).ready);
    return { id, entry, file: resolve(records, entry.candidateId + '.json.gz'), physicsPins };
});
const baseline = { time_s: pair.newRules.bestTime_s, interval: pair.newRules.interval,
    runs: source.qualification.runs, bodies: 14, profile: parent.static.scheme.ball };
console.log(JSON.stringify({ phase: 'generated', count: jobs.length, baselineTime_s: baseline.time_s }));

const output = resolve(directory, 'report.json');
const result = { protocolKey, completed: false, baseline, jobs: [] };
save(output, result);
const workerCount = 3;
const workers = Array.from({ length: workerCount }, () =>
    new Worker(new URL('./lib/single-layer-physics-worker.mjs', import.meta.url)));
const queue = [...jobs];
const originalEntities = new Map(parent.static.plan.entities.map(entity => [entity.id, entity.model]));
const recordPins = {};
try {
    await Promise.all(workers.map(worker => new Promise((done, fail) => {
        const dispatch = () => {
            const job = queue.shift();
            if (!job) return done();
            worker.postMessage({ ...job, existingFile: existsSync(job.file) ? job.file : undefined });
        };
        worker.on('error', fail);
        worker.on('message', value => {
            try {
                if (value.error) throw Error(value.error);
                const job = jobs[value.id];
                const { entry } = job;
                const raw = unpack(job.file);
                assert.equal(stable(raw.entry.static), stable(entry.static));
                assert.deepEqual(raw.label, value.label);
                assert.deepEqual(raw.physicsPins, physicsPins);
                assert.deepEqual(raw.record.scheme.ball, baseline.profile);
                assert.deepEqual(raw.record.parameters.gravity, [0, 0, -9.81]);
                assert.equal(raw.record.parameters.dt, Math.fround(1 / 3840));
                assert(raw.productionParity.passed && raw.productionParity.exactTraceAndSimulation);
                assert.equal(raw.productionParity.originalSHA256, engineSHA256);
                recordPins[job.file] = sha(readFileSync(job.file));
                if (value.label.status === 'success') {
                    const probes = [1920, 7680].map(hz => {
                        const file = job.file.replace('.json.gz', '-clock-' + hz + '.json.gz');
                        const probe = unpack(file);
                        assert.equal(probe.record.parameters.dt, Math.fround(1 / hz));
                        assert(probe.productionParity.passed && probe.productionParity.exactTraceAndSimulation);
                        assert.equal(probe.productionParity.originalSHA256, engineSHA256);
                        recordPins[file] = sha(readFileSync(file));
                        return probe;
                    });
                    assert.deepEqual(qualifyClocks(raw, probes), value.qualification);
                } else assert(!value.qualification);
                const { cut } = entry.localExtension;
                const insertedId = entry.static.plan.visits[cut].id;
                const inserted = raw.record.observation.visits.find(visit => visit.id === insertedId);
                const failed = raw.record.observation.visits.find(visit => !visit.passed);
                const entities = new Map(entry.static.plan.entities.map(entity => [entity.id, entity.model]));
                assert.equal(entities.get(insertedId), '12');
                const outcome = {
                    ...value, candidateId: entry.candidateId, cut,
                    joint: [originalEntities.get(parent.static.plan.visits[cut - 1].id),
                        originalEntities.get(parent.static.plan.visits[cut].id)].join('→'),
                    entered12: Boolean(inserted?.entry), passed12: Boolean(inserted?.passed),
                    firstUnpassedModel: failed ? entities.get(failed.id) : null,
                    termination: raw.record.simulation.termination,
                };
                result.jobs.push(outcome);
                save(output, result);
                console.log(JSON.stringify({ phase: 'physics', done: result.jobs.length, id: value.id,
                    joint: outcome.joint, status: value.label.status, stable: value.qualification?.passed ?? false,
                    passed12: outcome.passed12, time_s: value.label.successfulEffectiveMotionTime_s }));
                dispatch();
            } catch (error) {
                fail(error);
            }
        });
        dispatch();
    })));
} finally {
    for (const worker of workers) await worker.terminate();
}
verifyPins({ ...physicsPins, ...configuration.sourcePins });
assert.equal(result.jobs.length, jobs.length);
result.jobs.sort((a, b) => a.id - b.id);
const stablePasses = result.jobs.filter(job => job.qualification?.passed)
    .sort((a, b) => b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s);
const schemes = resolve(directory, 'verified-schemes');
mkdirSync(schemes, { recursive: true });
for (const [index, job] of stablePasses.entries()) {
    const scheme = structuredClone(jobs[job.id].entry.static.scheme);
    scheme.name = '随机08 · 单层15块 · ' + job.label.successfulEffectiveMotionTime_s.toFixed(3) + '秒';
    scheme.description = '由通过复核的14块方案插入12号。1920、3840、7680 Hz均跑通，计时相对极差不超过5%。';
    job.schemeFile = resolve(schemes, '随机08-15块-' + String(index + 1).padStart(2, '0') + '.json');
    save(job.schemeFile, scheme);
}
const best = stablePasses[0];
result.summary = {
    candidates: jobs.length, entered12: result.jobs.filter(job => job.entered12).length,
    passed12: result.jobs.filter(job => job.passed12).length,
    defaultPassed: result.jobs.filter(job => job.label.status === 'success').length,
    passedAllThree: result.jobs.filter(job => job.qualification?.runs.every(run => run.passed)).length,
    stablePassed: stablePasses.length, best: best ?? null,
    robustlyLongerThan14: Boolean(best &&
        Math.min(...best.qualification.runs.map(run => run.time_s)) > baseline.interval.upper_s + 0.02),
};
result.completed = true;
save(resolve(directory, 'physical-record-manifest.json'), recordPins);
save(output, result);
console.log(JSON.stringify({ phase: 'complete', ...result.summary }));
