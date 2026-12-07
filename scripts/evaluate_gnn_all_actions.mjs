import '../algorithms/track_gnn/python-runtime.mjs';
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {gzipSync, gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {designPose3dLive} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v8.mjs';
import {searchPose3dWeb as previousSearch} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v8.mjs';
import {searchPose3dWeb as currentSearch} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v12.mjs';
import {pose3dModel as previousModel, MODEL_DIRECTORY} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v8.mjs';
import {pose3dModel as currentModel} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v12.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';

const directory = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file, 'utf8'));
const save = (file, value) => writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
const cases = read('output/gnn-cache/v1/api-cases.json');
const modelDirectory = resolve('algorithms/track_gnn', MODEL_DIRECTORY);
mkdirSync(directory, {recursive: true});
const workerKit = process.argv.find(value => value.startsWith('--worker-kit='))?.slice(13);
const workerArm = process.argv.find(value => value.startsWith('--arm='))?.slice(6);
const physicsFiles = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'];
const modelManifest = read(resolve(modelDirectory, 'review-manifest.json'));
const modelPins = Object.fromEntries(Object.keys(modelManifest.files).map(file => [file, sha(readFileSync(resolve(modelDirectory, file)))]));
for (const [file, hash] of Object.entries(modelManifest.files)) assert.equal(modelPins[file], hash);
const physicsPins = Object.fromEntries(physicsFiles.map(file => [file, sha(readFileSync(file))]));
assert.equal(new Set(Object.values(physicsPins)).size, 1);
const inputs = cases.map(row => {const {arm, ...input} = row.input; return {number: row.number, input};});
const currentProtocol = {version: 'all-actions-isolated-comparison-v1', kits: 12,
    modelDirectory, modelPins, physicsPins, inputs,
    changedVariable: 'All aligned proposals enter existing append and joint checks before GNN scoring. Original root, beam, expansion, closure and retention policies retained.',
    weightsRetrained: false, teacherRoutesInjected: false, candidatePoolOnly: true,
    timing: 'Sequential fresh Node and GNN worker per kit and arm. Search elapsed includes scorer initialization. Exact query caches start empty per worker.'};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), currentProtocol);
else save(protocolFile, currentProtocol);

if (workerKit) {
    assert(['old', 'all'].includes(workerArm));
    const selected = inputs.find(row => row.number === Number(workerKit));
    assert(selected);
    const folder = resolve(directory, 'kit-' + workerKit.padStart(2, '0'), workerArm);
    mkdirSync(folder, {recursive: true});
    const search = workerArm === 'all' ? currentSearch : previousSearch;
    let evidence;
    const started = performance.now();
    const design = await designPose3dLive(selected.input, {modelProvider: workerArm === 'all' ? currentModel : previousModel,
        search: async (input, options) => {evidence = await search(input, options); return evidence;},
        progress: value => process.stderr.write(JSON.stringify(value) + '\n')});
    assert(evidence.diagnostics.expanded <= selected.input.budget);
    if (workerArm === 'all') assert(evidence.searches.every(row => row.counts.modePruned === 0));
    const counts = {};
    for (const row of evidence.searches) for (const [name, count] of Object.entries(row.counts)) counts[name] = (counts[name] ?? 0) + count;
    writeFileSync(resolve(folder, 'search-evidence.json.gz'), gzipSync(JSON.stringify(evidence)));
    save(resolve(folder, 'design.json'), {...design, input: selected.input, counts,
        wallTime_s: (performance.now() - started) / 1000, modelPins, physicsPins});
    console.log(JSON.stringify({kit: Number(workerKit), arm: workerArm, counts, elapsed_s: design.diagnostics.elapsed_s,
        candidates: design.entries.length, maximumFunctional: Math.max(0, ...design.entries.map(row => row.prediction.functionalEntities))}));
} else {
    mkdirSync(resolve(directory, 'records'), {recursive: true});
    installExactQueryCache();
    const kits = process.argv.find(value => value.startsWith('--kits='))?.slice(7).split(',').map(Number)
        ?? cases.map(row => row.number);
    const rows = [];
    async function designCase(number, arm) {
        const folder = resolve(directory, 'kit-' + String(number).padStart(2, '0'), arm);
        mkdirSync(folder, {recursive: true});
        const file = resolve(folder, 'design.json');
        if (!existsSync(file)) {
            console.log(JSON.stringify({kit: number, arm, phase: 'search-started'}));
            const child = spawn(process.execPath, ['scripts/evaluate_gnn_all_actions.mjs', '--worker-kit=' + number, '--arm=' + arm],
                {windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
            const output = [], errors = [];
            child.stdout.on('data', chunk => {output.push(chunk); process.stdout.write(chunk);});
            child.stderr.on('data', chunk => {errors.push(chunk); writeFileSync(resolve(folder, 'progress.log'), Buffer.concat(errors));});
            const code = await new Promise((yes, no) => {child.once('error', no); child.once('close', yes);});
            writeFileSync(resolve(folder, 'stdout.log'), Buffer.concat(output));
            assert.equal(code, 0, Buffer.concat(errors).toString());
        }
        const design = read(file);
        assert.deepEqual(design.modelPins, modelPins);
        assert.deepEqual(design.physicsPins, physicsPins);
        assert.deepEqual(design.input, inputs.find(row => row.number === number).input);
        return design;
    }
    async function measure(entry) {
        const key = sha(stable(entry.static)), file = resolve(directory, 'records', key + '.json.gz');
        if (existsSync(file)) {
            const value = JSON.parse(gunzipSync(readFileSync(file)));
            assert.equal(stable(value.entry.static), stable(entry.static));
            assert.deepEqual(value.physicsPins, physicsPins);
            return value;
        }
        for (const folder of ['output/gnn-coverage-search/v1/records', 'output/gnn-coverage-search/v2/records',
            'output/gnn-long-training/v1/comparison/records']) {
            const previousFile = resolve(folder, key + '.json.gz');
            if (!existsSync(previousFile)) continue;
            const previous = JSON.parse(gunzipSync(readFileSync(previousFile)));
            if (stable(previous.entry?.static) !== stable(entry.static)
                || previous.productionParity?.originalSHA256 !== physicsPins[physicsFiles[0]]
                || !previous.productionParity.exactTraceAndSimulation
                || previous.record?.observation?.version !== 'rendered-multilayer-declared-gates-contacted-bore-v2') continue;
            const value = {...previous, entry, physicsPins, reusedPhysicalEvidence: previousFile};
            writeFileSync(file, gzipSync(JSON.stringify(value)));
            return value;
        }
        const value = {...await simulatePose3dCandidate(entry), entry, physicsPins};
        assert(value.productionParity.passed);
        writeFileSync(file, gzipSync(JSON.stringify(value)));
        return value;
    }
    function publish() {
        const mean = values => values.reduce((a, b) => a + b, 0) / values.length;
        const aggregate = Object.fromEntries(['old', 'all'].map(arm => [arm, {
            meanBestTime_s: mean(rows.map(row => row[arm].bestTime_s ?? 0)),
            meanSearchTime_s: mean(rows.map(row => row[arm].searchTime_s)),
            candidateCount: rows.reduce((n, row) => n + row[arm].candidateCount, 0),
            successCount: rows.reduce((n, row) => n + row[arm].successCount, 0),
            maximumSuccessfulFunctional: Math.max(0, ...rows.map(row => row[arm].maximumSuccessfulFunctional))
        }]));
        save(resolve(directory, 'report.json'), {completed: rows.length === 12, protocol: currentProtocol, kits: rows, aggregate,
            improved: rows.filter(row => row.all.bestTime_s > row.old.bestTime_s + 1e-12).length,
            regressed: rows.filter(row => (row.all.bestTime_s ?? 0) < (row.old.bestTime_s ?? 0) - 1e-12).length,
            qualification: 'Development search comparison. Default-frequency labels include production parity and numerical quality. Three-frequency stability and independent held-out search generalization are separate checks.'});
    }
    for (const number of kits) {
        const resultFile = resolve(directory, 'kit-' + String(number).padStart(2, '0'), 'result.json');
        if (existsSync(resultFile)) {rows.push(read(resultFile)); publish(); continue;}
        const result = {kitNumber: number, input: inputs.find(row => row.number === number).input};
        for (const arm of ['old', 'all']) {
            const design = await designCase(number, arm), physical = [];
            for (const entry of design.entries) {
                const value = await measure(entry);
                physical.push({candidateId: entry.candidateId, functional: entry.prediction.functionalEntities,
                    total: entry.prediction.totalEntities, layers: entry.prediction.actualLayers, label: value.label});
                console.log(JSON.stringify({kit: number, arm, phase: 'physics-candidate',
                    evaluated: physical.length, total: design.entries.length, status: value.label.status}));
            }
            const successes = physical.filter(row => row.label.status === 'success');
            result[arm] = {candidateCount: physical.length, successCount: successes.length,
                bestTime_s: successes.length ? Math.max(...successes.map(row => row.label.successfulEffectiveMotionTime_s)) : null,
                maximumFunctional: Math.max(0, ...physical.map(row => row.functional)),
                maximumSuccessfulFunctional: Math.max(0, ...successes.map(row => row.functional)),
                searchTime_s: design.diagnostics.elapsed_s, counts: design.counts, physical};
            console.log(JSON.stringify({kit: number, arm, phase: 'physics-complete', best: result[arm].bestTime_s,
                successCount: successes.length, maximumSuccessfulFunctional: result[arm].maximumSuccessfulFunctional}));
        }
        save(resultFile, result); rows.push(result); publish();
    }
    console.log(JSON.stringify({completed: rows.length === 12, kits: rows.length}));
}
