import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import { performance } from 'node:perf_hooks';
import { installBoundedPlanningCache } from './lib/bounded-planning-cache.mjs';
import { offlineScorer } from './lib/gnn-offline-scorer.mjs';
import { openingRootContext, searchOpeningAware } from './lib/single-layer-opening-search-v2.mjs';
import { measureArm } from './lib/paired-search-metrics.mjs';
import { canonicalState, prefixState } from './lib/single-layer-action-rollouts.mjs';
import { surfaceProposals } from './lib/single-layer-long-sampler.mjs';
import { staticRoute } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import { physicalKey } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import { stateKey } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import { sha, stable } from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file));
const previousDirectory = resolve('output/search-rule-comparison/v1');
const previousFile = resolve(previousDirectory, 'report.json');
const previous = read(previousFile);
const baselineProtocol = read(resolve(previousDirectory, 'protocol.json'));
const directory = resolve('output/single-layer-search-budget/v1');
const kit = 8;
const seed = 2026112001;
const budgets = [512, 1024];
const baseline = previous.cases.find(row => row.kit === kit && row.seed === seed);
const measured = previous.summary.paired.find(row => row.kit === kit && row.seed === seed);
const target = previous.jobs[measured.oldRules.bestJobId].entry.static;
assert(previous.completed);
assert.equal(previous.protocolKey, sha(stable(baselineProtocol)));

function verifyPins() {
    const pins = {
        ...baselineProtocol.sourcePins,
        ...baselineProtocol.physicsPins,
        ...Object.fromEntries(Object.entries(baselineProtocol.modelFiles)
            .map(([file, hash]) => [resolve(baselineProtocol.model, file), hash])),
        [resolve(baselineProtocol.model, 'review-manifest.json')]: baselineProtocol.modelManifestPin,
        'algorithms/track_gnn/runtime-manifest.json': baselineProtocol.runtimePin,
    };
    for (const [file, hash] of Object.entries(pins)) {
        assert.equal(sha(readFileSync(file)), hash, 'Baseline input changed: ' + file);
    }
}

function save(file, value) {
    const temporary = file + '.tmp';
    writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n');
    renameSync(temporary, file);
}

verifyPins();
mkdirSync(resolve(directory, 'records'), { recursive: true });
const protocol = {
    kit, seed, input: baseline.input, budgets: [256, ...budgets], physicalCandidates: 6,
    baselineProtocolKey: previous.protocolKey, baselineReportSHA256: sha(readFileSync(previousFile)),
    runnerSHA256: sha(readFileSync(new URL(import.meta.url))),
    qualification: baselineProtocol.qualification,
    scope: 'One development case. Same search rule, weights, beam, candidate count and physics. Only expansion budget changes.',
};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), protocol);
else save(protocolFile, protocol);
const protocolKey = sha(stable(protocol));

installBoundedPlanningCache();
const firstContext = openingRootContext(baseline.input);
const inventory = firstContext.input.nativeInventory;
const targetGeometry = physicalKey(staticRoute(target, inventory));
const prefixGeometry = state => physicalKey(canonicalState(state));
const rootGeometry = prefixGeometry(prefixState(target.plan, 1, inventory));
const openingGeometry = prefixGeometry(prefixState(target.plan, 2, inventory));
const targetRoot = firstContext.roots.find(row => prefixGeometry(row.state) === rootGeometry);
assert(targetRoot);
const targetRootIndex = firstContext.roots.indexOf(targetRoot) + 1;
const openingKeys = new Set(surfaceProposals(targetRoot.state, firstContext.area, firstContext.modes)
    .map(proposal => firstContext.append(targetRoot.state, proposal))
    .filter(child => child && prefixGeometry(child.state) === openingGeometry)
    .map(child => stateKey(child.state)));
assert(openingKeys.size);

const baselineResult = {
    budget: 256,
    expanded: baseline.arms.newRules.diagnostics.expanded,
    deepRoots: baseline.arms.newRules.diagnostics.deepProbedRootCount,
    targetRootExpanded: baseline.arms.newRules.diagnostics.rootAllocation.find(row => row.modeId === targetRoot.modeId).expanded,
    targetOpeningExpanded: false,
    targetGeometryReturned: baseline.arms.newRules.candidates.some(row => physicalKey(staticRoute(row.static, inventory)) === targetGeometry),
    ...measured.newRules,
};
assert.equal(baselineResult.targetRootExpanded, 1);
const log = data => console.log(JSON.stringify(data));
const logFile = resolve(directory, 'scorer.log');
let scorer;

async function design(budget) {
    const file = resolve(directory, 'search-' + budget + '.json');
    if (existsSync(file)) {
        const cached = read(file);
        assert.equal(cached.protocolKey, protocolKey);
        assert.equal(cached.budget, budget);
        return cached;
    }
    if (!scorer) {
        scorer = await offlineScorer(baselineProtocol.model, undefined, chunk => {
            writeFileSync(logFile, chunk, { flag: 'a' });
        });
        const prediction = await scorer.score(baseline.arms.newRules.candidates.map(candidate => ({
            kind: 'route', input: staticRoute(candidate.static, inventory),
        })));
        for (const [i, actual] of prediction.entries()) {
            const expected = baseline.arms.newRules.candidates[i].prediction.score;
            assert(Math.abs(actual.score - expected) <= 1e-5 * Math.max(1, Math.abs(expected)));
        }
        log({ phase: 'baseline-score-replay', verified: prediction.length });
    }
    let lastProgress = 0;
    const begin = performance.now();
    const result = await searchOpeningAware({ ...baseline.input, budget }, {
        score: scorer.score,
        progress(event) {
            if (event.expanded - lastProgress < 64 && event.expanded !== budget) return;
            lastProgress = event.expanded;
            log({ phase: 'search', budget, expanded: event.expanded });
        },
    });
    assert.equal(result.diagnostics.expanded, budget);
    assert.equal(result.entries.length, protocol.physicalCandidates);
    assert.deepEqual(result.diagnostics.rootModes, baseline.arms.newRules.diagnostics.rootModes);
    const targetEvidence = result.evidence.find(row => row.rootModeId === targetRoot.modeId);
    assert(targetEvidence.events[0].children.some(child => openingKeys.has(child.key)));
    const value = {
        protocolKey, budget, diagnostics: result.diagnostics,
        searchWall_s: (performance.now() - begin) / 1000,
        targetOpeningExpanded: targetEvidence.events.some(event => openingKeys.has(event.stateKey)),
        targetGeometryGenerated: result.evidence.some(root => root.candidates.some(route => route.physicalKey === targetGeometry)),
        candidates: result.entries.map(row => ({
            key: row.key, physicalKey: row.physicalKey, bodies: row.functionalEntities, prediction: row.prediction,
            static: { geometryFamily: 'rendered-pose3d', plan: row.candidate.plan, scheme: row.candidate.scheme },
        })),
    };
    save(file, value);
    return value;
}

const jobByHash = new Map();
const jobs = [];
const worker = new Worker(new URL('./lib/single-layer-physics-worker.mjs', import.meta.url));
async function checkCandidates(candidates) {
    for (const [index, candidate] of candidates.entries()) {
        const hash = sha(stable(candidate.static));
        if (jobByHash.has(hash)) {
            candidate.jobId = jobByHash.get(hash);
            continue;
        }
        const id = jobs.length;
        const file = resolve(directory, 'records', hash + '.json.gz');
        const entry = { candidateId: 'budget-probe-' + hash.slice(0, 24), static: candidate.static };
        const job = await new Promise((done, fail) => {
            const onError = error => {
                worker.off('message', onMessage);
                fail(error);
            };
            const onMessage = result => {
                worker.off('error', onError);
                if (result.error) fail(Error(result.error));
                else done(result);
            };
            worker.once('error', onError);
            worker.once('message', onMessage);
            worker.postMessage({ id, entry, file, physicsPins: baselineProtocol.physicsPins,
                existingFile: existsSync(file) ? file : undefined });
        });
        assert.equal(job.id, id);
        assert(job.productionParity.passed && job.productionParity.exactTraceAndSimulation);
        assert.equal(job.productionParity.originalSHA256, baselineProtocol.physicsPins['packages/marble-physics/simulate.mjs']);
        jobs.push({ ...job, status: 'checked' });
        jobByHash.set(hash, id);
        candidate.jobId = id;
        log({ phase: 'physics', candidate: index + 1, qualified: job.qualification?.passed ?? false });
    }
}

const outputFile = resolve(directory, 'report.json');
const report = {
    protocolKey, completed: false, kit, seed, targetRootIndex, targetTime_s: measured.oldRules.bestTime_s,
    targetInterval: measured.oldRules.interval, results: [baselineResult], jobs,
};
try {
    save(outputFile, report);
    for (const budget of budgets) {
        const row = await design(budget);
        log({ phase: 'search-complete', budget, deepRoots: row.diagnostics.deepProbedRootCount,
            targetOpeningExpanded: row.targetOpeningExpanded, targetGeometryGenerated: row.targetGeometryGenerated });
        await checkCandidates(row.candidates);
        const result = {
            budget,
            expanded: row.diagnostics.expanded,
            deepRoots: row.diagnostics.deepProbedRootCount,
            targetRootExpanded: row.diagnostics.rootAllocation.find(root => root.modeId === targetRoot.modeId).expanded,
            targetOpeningExpanded: row.targetOpeningExpanded,
            targetGeometryGenerated: row.targetGeometryGenerated,
            targetGeometryReturned: row.candidates.some(candidate => candidate.physicalKey === targetGeometry),
            searchWall_s: row.searchWall_s,
            ...measureArm(row, jobs),
        };
        if (result.bestJobId !== null) {
            const best = row.candidates.find(candidate => candidate.jobId === result.bestJobId);
            result.bestSchemeFile = resolve(directory, 'best-' + budget + '.json');
            save(result.bestSchemeFile, best.static.scheme);
        }
        report.results.push(result);
        save(outputFile, report);
        log({ phase: 'measured', ...result });
    }
    verifyPins();
    report.completed = true;
    save(outputFile, report);
    log({ completed: true, results: report.results });
} finally {
    scorer?.close();
    await worker.terminate();
}
