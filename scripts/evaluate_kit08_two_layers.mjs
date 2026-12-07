import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { Worker } from 'node:worker_threads';
import { generateTwoLayerContinuations, LIMITS } from './lib/kit08-two-layer-continuations.mjs';
import { installBoundedPlanningCache } from './lib/bounded-planning-cache.mjs';
import { qualifyClocks } from './lib/single-layer-clock-check.mjs';
import { physicalKey } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import { staticRoute } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import { sha, stable } from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import { renderedCatalog } from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';

const read = f => JSON.parse(readFileSync(f));
const unpack = f => JSON.parse(gunzipSync(readFileSync(f)));
const directory = resolve('output/kit08-two-layer-continuations/v1');
const oldFolder = resolve('output/search-rule-comparison/v1');
const reference = read(resolve(oldFolder, 'report.json'));
const oldProtocol = read(resolve(oldFolder, 'protocol.json'));
const physicalPins = read(resolve(oldFolder, 'physical-record-manifest.json'));
const { physicsPins } = oldProtocol;
assert(reference.completed);
assert.equal(reference.protocolKey, sha(stable(oldProtocol)));
const cases = reference.cases.filter(row => row.kit === 8);
const raw = { ...cases.find(row => row.seed === 2026112002).input, minimumLayers: 2, maxLayers: 2 };
const inventory = Object.fromEntries(Object.entries(raw.inventory).map(([key, n]) => [key.slice(0, -4), n]));
const engineSHA256 = physicsPins['packages/marble-physics/simulate.mjs'];
const parentCases = cases.flatMap(row => Object.entries(row.arms).flatMap(([arm, value]) => value.candidates
    .map(candidate => ({ arm, seed: row.seed, bodies: candidate.bodies, job: reference.jobs[candidate.jobId] }))))
    .filter(row => row.bodies >= 13 && row.job.qualification?.passed)
    .sort((a, b) => b.bodies - a.bodies || b.job.label.successfulEffectiveMotionTime_s - a.job.label.successfulEffectiveMotionTime_s);
const seen = new Set();
const parents = parentCases.filter(row => {
    const key = physicalKey(staticRoute(row.job.entry.static, inventory));
    if (seen.has(key)) return false;
    seen.add(key);
    assert.equal(sha(readFileSync(row.job.file)), physicalPins[row.job.file]);
    return true;
}).slice(0, 4);
assert(parents.length >= 2);
const singleLayer = reference.summary.paired.filter(row => row.kit === 8).flatMap(row => ['oldRules', 'newRules']
    .filter(arm => row[arm].interval).map(arm => ({ arm, seed: row.seed, ...row[arm] })));
const current = singleLayer.find(row => row.arm === 'newRules' && row.seed === 2026112002);
const strongest = singleLayer.sort((a, b) => b.bestTime_s - a.bestTime_s)[0];

function save(f, value) {
    writeFileSync(f + '.tmp', JSON.stringify(value, null, 2) + '\n');
    renameSync(f + '.tmp', f);
}
const sourcePins = Object.fromEntries([
    'scripts/evaluate_kit08_two_layers.mjs', 'scripts/lib/kit08-two-layer-continuations.mjs',
    'scripts/lib/single-layer-physics-worker.mjs', 'scripts/lib/single-layer-clock-check.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs',
].map(file => [file, sha(readFileSync(file))]));
function verify() {
    for (const [file, hash] of Object.entries({ ...sourcePins, ...physicsPins })) {
        assert.equal(sha(readFileSync(file)), hash, file);
    }
}
verify();
mkdirSync(resolve(directory, 'records'), { recursive: true });
const protocol = { kit: 8, raw, limits: LIMITS, parents: parents.map(row =>
    ({ candidateId: row.job.entry.candidateId, bodies: row.bodies, arm: row.arm, seed: row.seed,
        baselineTime_s: row.job.label.successfulEffectiveMotionTime_s, recordSHA256: physicalPins[row.job.file] })),
    sourcePins, physicsPins, threeClockSpreadLimit: 0.05, physicallyPositiveTimingMargin_s: 0.02 };
const key = sha(stable(protocol));
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), protocol);
else save(protocolFile, protocol);
console.log(JSON.stringify({ phase: 'generate', parents: protocol.parents }));
const candidateFile = resolve(directory, 'candidates.json');
if (!existsSync(candidateFile)) {
    installBoundedPlanningCache();
    const generated = generateTwoLayerContinuations(parents.map(row => row.job.entry), raw,
        event => process.stdout.write(JSON.stringify(event) + '\n'));
    save(candidateFile, { key, ...generated });
}
const generated = read(candidateFile);
assert.equal(generated.key, key);
const { WTrack } = renderedCatalog();
const ball = { radius_m: .008, initial_speed_mps: .85, friction: .2, restitution: .05 };
const jobs = generated.candidates.map((entry, id) => {
    const { plan, scheme } = entry.static;
    assert.equal(entry.prediction.actualLayers, 2);
    assert.equal(entry.reuse.routeLayers, 2);
    assert(entry.prediction.totalEntities <= 16);
    for (const [model, n] of Object.entries(entry.prediction.used)) assert(n <= inventory[model]);
    assert(plan.entities.every(e => [24, 72].includes(e.center_mm[2])));
    assert.deepEqual(ball, scheme.ball);
    assert(WTrack.simulationReady(scheme).ready);
    return { id, entry, physicsPins, file: resolve(directory, 'records', entry.candidateId + '.json.gz') };
});
console.log(JSON.stringify({ phase: 'generated', candidates: jobs.length, counts: generated.counts }));
const result = { key, completed: false, baselines: { current, strongest }, generation: generated.counts, rows: [] };
const reportFile = resolve(directory, 'report.json');
save(reportFile, result);
const queue = [...jobs], recordPins = {};
const workers = Array.from({ length: Math.min(3, jobs.length) }, () =>
    new Worker(new URL('./lib/single-layer-physics-worker.mjs', import.meta.url)));
try {
    await Promise.all(workers.map(worker => new Promise((done, fail) => {
        const dispatch = () => {
            const job = queue.shift();
            if (!job) return done();
            worker.postMessage({ ...job, existingFile: existsSync(job.file) ? job.file : undefined });
        };
        worker.on('error', fail);
        worker.on('message', measured => {
            try {
                if (measured.error) throw Error(measured.error);
                const job = jobs[measured.id], raw = unpack(job.file), { entry } = job;
                assert.equal(stable(raw.entry.static), stable(entry.static));
                assert.deepEqual(raw.label, measured.label);
                assert.deepEqual(raw.physicsPins, physicsPins);
                assert.deepEqual(raw.record.parameters.gravity, [0, 0, -9.81]);
                assert.deepEqual(raw.record.scheme.ball, ball);
                assert.equal(raw.record.parameters.dt, Math.fround(1 / 3840));
                assert(raw.productionParity.passed && raw.productionParity.exactTraceAndSimulation);
                assert.equal(raw.productionParity.originalSHA256, engineSHA256);
                recordPins[job.file] = sha(readFileSync(job.file));
                if (measured.label.status === 'success') {
                    const probes = [1920, 7680].map(hz => {
                        const file = job.file.replace('.json.gz', '-clock-' + hz + '.json.gz');
                        const probe = unpack(file);
                        assert(probe.productionParity.passed && probe.productionParity.exactTraceAndSimulation);
                        assert.equal(probe.productionParity.originalSHA256, engineSHA256);
                        assert.equal(probe.record.parameters.dt, Math.fround(1 / hz));
                        recordPins[file] = sha(readFileSync(file));
                        return probe;
                    });
                    assert.deepEqual(qualifyClocks(raw, probes), measured.qualification);
                }
                const failed = raw.record.observation.visits.find(visit => !visit.passed);
                const entity = raw.record.plan.entities.find(body => body.id === failed?.id);
                const row = { ...measured, candidateId: entry.candidateId, stock: entry.prediction,
                    reuse: entry.reuse, parentCandidateId: entry.parentCandidateId, cut: entry.cut,
                    descentModels: entry.descentModels, firstUnpassed: failed ? { model: entity.model,
                        entered: Boolean(failed.entry), heightOfBody_mm: entity.center_mm[2] } : null,
                    termination: raw.record.simulation.termination };
                result.rows.push(row);
                save(reportFile, result);
                console.log(JSON.stringify({ phase: 'physics', checked: result.rows.length, total: jobs.length,
                    bodies: row.stock.functionalEntities, placed: row.stock.totalEntities,
                    status: row.label.status, qualified: row.qualification?.passed ?? false,
                    time_s: row.label.successfulEffectiveMotionTime_s, firstUnpassed: row.firstUnpassed }));
                dispatch();
            } catch (error) { fail(error); }
        });
        dispatch();
    })));
} finally {
    for (const worker of workers) await worker.terminate();
}
verify();
assert.equal(result.rows.length, jobs.length);
result.rows.sort((a, b) => a.id - b.id);
const qualified = result.rows.filter(row => row.qualification?.passed)
    .sort((a, b) => b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s);
const schemes = resolve(directory, 'verified-schemes');
mkdirSync(schemes, { recursive: true });
for (const [index, row] of qualified.entries()) {
    const scheme = structuredClone(jobs[row.id].entry.static.scheme);
    scheme.name = '随机08 · 二层 · 通行' + row.stock.functionalEntities + '块 · '
        + row.label.successfulEffectiveMotionTime_s.toFixed(3) + '秒';
    scheme.description = '同一套16块库存，二层前段接合已验证单层后段；三步长仿真均完整通过。';
    row.schemeFile = resolve(schemes, '随机08-二层-' + String(index + 1).padStart(2, '0') + '.json');
    save(row.schemeFile, scheme);
}
const best = qualified[0];
const minimum = best ? Math.min(...best.qualification.runs.map(run => run.time_s)) : null;
result.summary = { tested: jobs.length, frequency3840Passed: result.rows.filter(row => row.label.status === 'success').length,
    qualified: qualified.length, best: best ?? null,
    maximumQualifiedVisited: Math.max(0, ...qualified.map(row => row.stock.functionalEntities)),
    maximumQualifiedPlaced: Math.max(0, ...qualified.map(row => row.stock.totalEntities)),
    robustlyLongerThanDefault: minimum !== null && minimum > current.interval.upper_s + .02,
    robustlyLongerThanStrongest: minimum !== null && minimum > strongest.interval.upper_s + .02 };
result.completed = true;
save(resolve(directory, 'physical-record-manifest.json'), recordPins);
save(reportFile, result);
console.log(JSON.stringify({ phase: 'complete', ...result.summary }));
