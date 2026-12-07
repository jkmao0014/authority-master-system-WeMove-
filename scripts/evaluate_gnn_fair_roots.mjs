import '../algorithms/track_gnn/python-runtime.mjs';
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {gzipSync, gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {designPose3dLive} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v8.mjs';
import {searchPose3dWeb} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v12.mjs';
import {pose3dModel} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v12.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {searchFairRoots, VERSION} from './lib/gnn-fair-root-search.mjs';

const directory = resolve('output/gnn-fair-root-search/v1');
const baselineDirectory = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file));
const save = (file, value) => writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
const baseline = read(resolve(baselineDirectory, 'report.json'));
const delivery = read(resolve(baselineDirectory, 'delivery.json'));
assert(baseline.completed && baseline.kits.length === 12);
const manifestFile = resolve('algorithms/track_gnn/runtime-manifest.json');
assert.equal(sha(readFileSync(manifestFile)), delivery.runtimeSHA256);
for (const [file, pin] of Object.entries(read(manifestFile).entries))
    assert.equal(sha(readFileSync(resolve('algorithms/track_gnn', file))), pin.sha256);
for (const [file, hash] of Object.entries(baseline.protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
for (const [file, hash] of Object.entries(baseline.protocol.modelPins))
    assert.equal(sha(readFileSync(resolve(baseline.protocol.modelDirectory, file))), hash);
const sourcePins = Object.fromEntries(['scripts/evaluate_gnn_fair_roots.mjs', 'scripts/lib/gnn-fair-root-search.mjs']
    .map(file => [file, sha(readFileSync(file))]));
mkdirSync(resolve(directory, 'records'), {recursive: true});
const allCases = ['fair-64-01', 'fair-256-01', 'legacy-256-01',
    ...baseline.kits.slice(1).map(row => 'fair-256-' + String(row.kitNumber).padStart(2, '0'))];
const protocol = {version: VERSION, clientDate: '2026-11-19',
    sourceBaseline: baselineDirectory, baselineReportSHA256: sha(readFileSync(resolve(baselineDirectory, 'report.json'))),
    runtimeSHA256: delivery.runtimeSHA256, physicsPins: baseline.protocol.physicsPins, modelPins: baseline.protocol.modelPins,
    changedVariables: ['Enable per-functional-count frontier policy at expansion one',
        'Allocate expansions to the least-expanded active roots from expansion one', 'Raise the 12-kit acceptance budget from 64 to 256'],
    unchanged: ['GNN checkpoint and scoring formula', 'All-aligned proposals and hard geometry/inventory checks',
        'Root portfolio and support variants', 'Beam width, seed, candidate slot selection and physics'],
    cases: allCases, perKitInputs: baseline.kits.map(row => ({kit: row.kitNumber, input: {...row.input, budget: 256}})),
    equalBudgetAblationKit: 1, ablationBudgets: [64, 256],
    concurrentWork: 'Independent roots advance one node per round concurrently; each model scoring request is unchanged and processed by the same frozen scorer.',
    teacherRoutesInjected: false, weightsRetrained: false, independentTest: false,
    qualification: 'The main 12-kit comparison jointly changes scheduling and budget. Kit01 includes same-budget controls. No hidden budget expansion, no exhaustive coverage or optimality claim.'};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), protocol); else save(protocolFile, protocol);
const worker = process.argv.find(value => value.startsWith('--worker-case='))?.slice(14);
function settings(name) {
    const match = /^(fair|legacy)-(64|256)-(\d\d)$/.exec(name);
    assert(match && allCases.includes(name), 'Unknown case ' + name);
    const kit = baseline.kits.find(row => row.kitNumber === Number(match[3]));
    assert(kit);
    return {name, arm: match[1], kit, input: {...kit.input, budget: Number(match[2])}};
}
if (worker) {
    const {arm, kit, input} = settings(worker), folder = resolve(directory, worker);
    mkdirSync(folder, {recursive: true});
    let evidence;
    const design = await designPose3dLive(input, {
        modelProvider: () => ({...pose3dModel(), modelId: arm === 'fair' ? VERSION : pose3dModel().modelId}),
        search: async (raw, options) => {
            evidence = await (arm === 'fair' ? searchFairRoots : searchPose3dWeb)(raw, options);
            return evidence;
        }, progress: event => process.stderr.write(JSON.stringify(event) + '\n')
    });
    const previous = read(resolve(baselineDirectory, 'kit-' + String(kit.kitNumber).padStart(2, '0'), 'all/design.json'));
    assert.deepEqual(design.diagnostics.rootTrials, previous.diagnostics.rootTrials);
    assert.equal(design.environmentHash, previous.environmentHash);
    assert(evidence.diagnostics.expanded <= input.budget);
    assert(evidence.searches.every(row => row.counts.modePruned === 0));
    if (arm === 'fair') {
        assert(evidence.diagnostics.frontierEnabledFromFirstExpansion);
        assert(evidence.diagnostics.activeRootExpansionSpread <= 1);
        if (input.budget >= evidence.diagnostics.recommendedBudget) assert(evidence.diagnostics.rootAllocation
            .filter(row => row.hasFrontier).every(row => row.expanded >= 16));
    }
    const counts = {};
    for (const row of evidence.searches) for (const [key, value] of Object.entries(row.counts)) counts[key] = (counts[key] ?? 0) + value;
    writeFileSync(resolve(folder, 'search-evidence.json.gz'), gzipSync(JSON.stringify(evidence)));
    save(resolve(folder, 'design.json'), {...design, input, counts, sourcePins});
    console.log(JSON.stringify({case: worker, phase: 'search-complete', candidates: design.entries.length,
        maximumFunctional: Math.max(0, ...design.entries.map(entry => entry.prediction.functionalEntities)), elapsed_s: design.diagnostics.elapsed_s}));
} else {
    installExactQueryCache();
    const selected = process.argv.find(value => value.startsWith('--cases='))?.slice(8).split(',') ?? allCases;
    selected.forEach(settings);
    const results = [];
    async function designCase(name) {
        const folder = resolve(directory, name);
        mkdirSync(folder, {recursive: true});
        if (!existsSync(resolve(folder, 'design.json'))) {
            console.log(JSON.stringify({case: name, phase: 'search-started'}));
            const child = spawn(process.execPath, ['scripts/evaluate_gnn_fair_roots.mjs', '--worker-case=' + name],
                {windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
            const output = [], errors = [];
            child.stdout.on('data', value => {output.push(value); process.stdout.write(value);});
            child.stderr.on('data', value => {errors.push(value); writeFileSync(resolve(folder, 'progress.log'), Buffer.concat(errors));});
            const code = await new Promise((yes, no) => {child.once('error', no); child.once('close', yes);});
            writeFileSync(resolve(folder, 'stdout.log'), Buffer.concat(output));
            assert.equal(code, 0, Buffer.concat(errors).toString());
        }
        const design = read(resolve(folder, 'design.json'));
        assert.deepEqual(design.sourcePins, sourcePins, 'Experiment code changed; preserve this attempt and use a new output version');
        return design;
    }
    async function measure(entry) {
        const key = sha(stable(entry.static));
        for (const folder of [resolve(directory, 'records'), resolve(baselineDirectory, 'records'), resolve('output/gnn-rule-comparison/v1/records')]) {
            const file = resolve(folder, key + '.json.gz');
            if (!existsSync(file)) continue;
            const value = JSON.parse(gunzipSync(readFileSync(file)));
            assert.equal(stable(value.entry.static), stable(entry.static));
            assert.deepEqual(value.physicsPins, protocol.physicsPins);
            assert(value.productionParity.passed);
            return {value, file};
        }
        const value = {...await simulatePose3dCandidate(entry), entry, physicsPins: protocol.physicsPins};
        const file = resolve(directory, 'records', key + '.json.gz');
        assert(value.productionParity.passed);
        writeFileSync(file, gzipSync(JSON.stringify(value)));
        return {value, file};
    }
    function publish() {
        const cases = Object.fromEntries(results.map(row => [row.case, row]));
        const kits = baseline.kits.filter(row => cases['fair-256-' + String(row.kitNumber).padStart(2, '0')])
            .map(row => ({kit: row.kitNumber, old64: row.all,
                fair256: cases['fair-256-' + String(row.kitNumber).padStart(2, '0')]}));
        const aggregate = {};
        for (const arm of ['old64', 'fair256']) if (kits.length) aggregate[arm] = {
            meanBestTime_s: kits.reduce((n, row) => n + (row[arm].bestTime_s ?? 0), 0) / kits.length,
            candidateCount: kits.reduce((n, row) => n + row[arm].candidateCount, 0),
            successCount: kits.reduce((n, row) => n + row[arm].successCount, 0),
            maximumSuccessfulFunctional: Math.max(0, ...kits.map(row => row[arm].maximumSuccessfulFunctional)),
            meanSearchTime_s: kits.reduce((n, row) => n + row[arm].searchTime_s, 0) / kits.length};
        save(resolve(directory, 'report.json'), {completed: results.length === allCases.length, protocol, cases, kits, aggregate,
            better: kits.filter(row => (row.fair256.bestTime_s ?? 0) > (row.old64.bestTime_s ?? 0) + 1e-12).length,
            worse: kits.filter(row => (row.fair256.bestTime_s ?? 0) + 1e-12 < (row.old64.bestTime_s ?? 0)).length});
    }
    for (const name of selected) {
        const {kit, arm, input} = settings(name), folder = resolve(directory, name);
        const resultFile = resolve(folder, 'result.json');
        const design = await designCase(name);
        if (existsSync(resultFile)) {results.push(read(resultFile)); publish(); continue;}
        const physical = [];
        for (const entry of design.entries) {
            const {value, file} = await measure(entry);
            physical.push({candidateId: entry.candidateId, total: entry.prediction.totalEntities,
                functional: entry.prediction.functionalEntities, layers: entry.prediction.actualLayers, label: value.label, evidenceFile: file});
            console.log(JSON.stringify({case: name, phase: 'physics-candidate', checked: physical.length,
                total: design.entries.length, status: value.label.status}));
        }
        const passed = physical.filter(row => row.label.status === 'success');
        const result = {case: name, arm, kit: kit.kitNumber, input, candidateCount: physical.length,
            successCount: passed.length, bestTime_s: passed.length ? Math.max(...passed.map(row => row.label.successfulEffectiveMotionTime_s)) : null,
            maximumSuccessfulFunctional: Math.max(0, ...passed.map(row => row.functional)),
            maximumFunctional: Math.max(0, ...physical.map(row => row.functional)),
            searchTime_s: design.diagnostics.elapsed_s, counts: design.counts, physical};
        save(resultFile, result); results.push(result); publish();
        console.log(JSON.stringify({case: name, phase: 'complete', bestTime_s: result.bestTime_s,
            maximumSuccessfulFunctional: result.maximumSuccessfulFunctional}));
    }
}
