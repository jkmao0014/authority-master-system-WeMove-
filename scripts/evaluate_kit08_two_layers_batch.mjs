import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, existsSync, writeFileSync, renameSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { Worker } from 'node:worker_threads';
import { stable } from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import { renderedCatalog } from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import { qualifyClocks } from './lib/single-layer-clock-check.mjs';

const designFile = resolve(process.argv[2]);
const destination = dirname(designFile), records = resolve(destination, 'records');
const baseline = JSON.parse(readFileSync('output/kit08-two-layer-continuations/v1/report.json')).baselines;
const { physicsPins, raw } = JSON.parse(readFileSync('output/kit08-two-layer-continuations/v1/protocol.json'));
const designBytes = readFileSync(designFile), design = JSON.parse(designBytes);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const readRecord = file => JSON.parse(gunzipSync(readFileSync(file)));
const save = (file, value) => {
    const next = file + '.tmp';
    writeFileSync(next, JSON.stringify(value, null, 2) + '\n');
    renameSync(next, file);
};
const verifyPhysics = () => {
    for (const [file, pin] of Object.entries(physicsPins)) assert.equal(hash(readFileSync(file)), pin, file);
};
verifyPhysics();
assert.deepEqual(design.input.inventory, raw.inventory);
assert.equal(design.input.maxLayers, 2);
mkdirSync(records, { recursive: true });
const { WTrack } = renderedCatalog();
const ball = { radius_m: .008, initial_speed_mps: .85, friction: .2, restitution: .05 };
const jobs = design.entries.map((entry, id) => {
    const { plan, scheme } = entry.static;
    const occupied = new Set(plan.entities.map(e => e.center_mm.join(',')));
    const visited = new Set(plan.visits.map(v => v.id));
    assert(plan.entities.length <= 16 && occupied.size === plan.entities.length);
    assert(plan.entities.every(e => [24, 72].includes(e.center_mm[2])));
    assert(plan.entities.filter(e => e.center_mm[2] === 72).every(e =>
        occupied.has([e.center_mm[0], e.center_mm[1], 24].join(','))));
    const used = {};
    for (const e of plan.entities) used[e.model] = (used[e.model] ?? 0) + 1;
    for (const [model, n] of Object.entries(used)) assert(n <= raw.inventory[model + '.glb']);
    assert.equal(new Set(plan.entities.filter(e => visited.has(e.id)).map(e => e.center_mm[2])).size, 2);
    assert.equal(entry.prediction.functionalEntities, visited.size);
    assert.deepEqual(scheme.ball, ball);
    assert(WTrack.simulationReady(scheme).ready);
    return { id, entry, physicsPins, file: resolve(records, entry.candidateId + '.json.gz') };
});
const reportFile = resolve(destination, 'physics-report.json');
const report = { completed: false, designSHA256: hash(designBytes), baseline, physicsPins, rows: [] };
save(reportFile, report);
const todo = [...jobs], recordPins = {};
const workers = jobs.length ? Array.from({ length: Math.min(3, jobs.length) },
    () => new Worker(new URL('./lib/single-layer-physics-worker.mjs', import.meta.url))) : [];
try {
    await Promise.all(workers.map(worker => new Promise((done, fail) => {
        const send = () => {
            const job = todo.shift();
            if (!job) return done();
            worker.postMessage({ ...job, existingFile: existsSync(job.file) ? job.file : undefined });
        };
        worker.on('error', fail);
        worker.on('message', message => {
            try {
                if (message.error) throw Error(message.error);
                const { entry, file } = jobs[message.id];
                const recorded = readRecord(file);
                assert.equal(stable(recorded.entry.static), stable(entry.static));
                assert.deepEqual(recorded.label, message.label);
                assert.deepEqual(recorded.record.scheme.ball, ball);
                assert.deepEqual(recorded.record.parameters.gravity, [0, 0, -9.81]);
                assert.equal(recorded.record.parameters.dt, Math.fround(1 / 3840));
                assert(recorded.productionParity.passed && recorded.productionParity.exactTraceAndSimulation);
                assert.equal(recorded.productionParity.originalSHA256, physicsPins['packages/marble-physics/simulate.mjs']);
                recordPins[file] = hash(readFileSync(file));
                if (message.label.status === 'success') {
                    const probes = [1920, 7680].map(hz => {
                        const probeFile = file.replace('.json.gz', '-clock-' + hz + '.json.gz');
                        const probe = readRecord(probeFile);
                        assert(probe.productionParity.passed && probe.productionParity.exactTraceAndSimulation);
                        assert.equal(probe.productionParity.originalSHA256, recorded.productionParity.originalSHA256);
                        assert.equal(probe.record.parameters.dt, Math.fround(1 / hz));
                        recordPins[probeFile] = hash(readFileSync(probeFile));
                        return probe;
                    });
                    assert.deepEqual(qualifyClocks(recorded, probes), message.qualification);
                }
                const firstMiss = recorded.record.observation.visits.find(visit => !visit.passed);
                const missed = recorded.record.plan.entities.find(entity => entity.id === firstMiss?.id);
                report.rows.push({ ...message, candidateId: entry.candidateId, stock: entry.prediction, reuse: entry.reuse,
                    firstMiss: firstMiss ? { model: missed.model, height_mm: missed.center_mm[2], entered: Boolean(firstMiss.entry) } : null,
                    termination: recorded.record.simulation.termination });
                save(reportFile, report);
                console.log(JSON.stringify({ checked: report.rows.length, total: jobs.length, id: message.id,
                    visited: entry.prediction.functionalEntities, placed: entry.prediction.totalEntities,
                    status: message.label.status, stable: message.qualification?.passed ?? false,
                    time_s: message.label.successfulEffectiveMotionTime_s }));
                send();
            } catch (error) { fail(error); }
        });
        send();
    })));
} finally {
    for (const worker of workers) await worker.terminate();
}
verifyPhysics();
assert.equal(report.rows.length, jobs.length);
const passed = report.rows.filter(row => row.qualification?.passed)
    .sort((a, b) => b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s);
const schemes = resolve(destination, 'verified-schemes');
mkdirSync(schemes, { recursive: true });
for (const [i, row] of passed.entries()) {
    const scheme = structuredClone(jobs[row.id].entry.static.scheme);
    scheme.name = '随机08 · 二层 · 通行' + row.stock.functionalEntities + '块 · '
        + row.label.successfulEffectiveMotionTime_s.toFixed(3) + '秒';
    scheme.description = '随机08原16块套装，原参数下通过三档步长物理复核。';
    WTrack.validate(scheme);
    row.schemeFile = resolve(schemes, '随机08-二层-' + String(i + 1).padStart(2, '0') + '.json');
    save(row.schemeFile, scheme);
}
const best = passed[0];
report.summary = {
    tested: jobs.length, defaultPassed: report.rows.filter(row => row.label.status === 'success').length,
    stablePassed: passed.length, maximumQualifiedPlaced: Math.max(0, ...passed.map(r => r.stock.totalEntities)),
    maximumQualifiedVisited: Math.max(0, ...passed.map(r => r.stock.functionalEntities)),
    bestTime_s: best?.label.successfulEffectiveMotionTime_s ?? null, best: best ?? null,
};
report.completed = true;
save(resolve(destination, 'physical-record-manifest.json'), recordPins);
save(reportFile, report);
console.log(JSON.stringify({ phase: 'complete', ...report.summary }));
