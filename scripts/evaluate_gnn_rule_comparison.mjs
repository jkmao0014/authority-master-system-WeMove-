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
import {ruleScores, RULE_VERSION} from './lib/gnn-rule-ranking.mjs';

const directory = resolve('output/gnn-rule-comparison/v1');
const baselineDirectory = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file));
const save = (file, value) => writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
const baseline = read(resolve(baselineDirectory, 'report.json'));
const delivery = read(resolve(baselineDirectory, 'delivery.json'));
assert(baseline.completed && baseline.kits.length === 12);
const manifestFile = resolve('algorithms/track_gnn/runtime-manifest.json');
assert.equal(sha(readFileSync(manifestFile)), delivery.runtimeSHA256);
const manifest = read(manifestFile);
for (const [file, pin] of Object.entries(manifest.entries))
    assert.equal(sha(readFileSync(resolve('algorithms/track_gnn', file))), pin.sha256);
for (const [file, hash] of Object.entries(baseline.protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
for (const [file, hash] of Object.entries(baseline.protocol.modelPins))
    assert.equal(sha(readFileSync(resolve(baseline.protocol.modelDirectory, file))), hash);
mkdirSync(resolve(directory, 'records'), {recursive: true});
const protocol = {version: 'rule-versus-gnn-aligned-search-v1', clientDate: '2026-11-19', rule: RULE_VERSION,
    ruleDefinition: 'Rank partial and complete routes by the sum of registered channel witness lengths in mm, including revisited channels.',
    sourceBaseline: baselineDirectory, baselineReportSHA256: sha(readFileSync(resolve(baselineDirectory, 'report.json'))),
    runtimeSHA256: delivery.runtimeSHA256, physicsPins: baseline.protocol.physicsPins, modelPins: baseline.protocol.modelPins,
    inputs: baseline.kits.map(row => ({kitNumber: row.kitNumber, input: row.input})),
    changedVariable: 'Score callback only. Both arms use the same all-aligned action generator, roots, support checks, beam, expansion budget, closure and candidate retention.',
    timing: 'GNN measurements reused from the verified preceding experiment. Rule trials use the same fresh-process adapter including common model initialization, with no GNN inference requests during ranking.',
    teacherRoutesInjected: false, weightsRetrained: false, independentTest: false};
const protocolFile = resolve(directory, 'protocol.json');
if (existsSync(protocolFile)) assert.deepEqual(read(protocolFile), protocol);
else save(protocolFile, protocol);
const selectedKit = process.argv.find(value => value.startsWith('--worker-kit='))?.slice(13);
if (selectedKit) {
    const kit = baseline.kits.find(row => row.kitNumber === Number(selectedKit));
    assert(kit);
    const folder = resolve(directory, 'kit-' + selectedKit.padStart(2, '0'));
    mkdirSync(folder, {recursive: true});
    let evidence, batches = 0, rankedItems = 0;
    const design = await designPose3dLive(kit.input, {
        modelProvider: () => ({...pose3dModel(), modelId: RULE_VERSION, modelDisplayName: '规则 · 已通行通道长度'}),
        search: async (input, options) => {
            evidence = await searchPose3dWeb(input, {...options, score: async items => {
                batches++; rankedItems += items.length; return ruleScores(items);
            }});
            return evidence;
        }, progress: event => process.stderr.write(JSON.stringify(event) + '\n')
    });
    const previous = read(resolve(baselineDirectory, 'kit-' + selectedKit.padStart(2, '0'), 'all/design.json'));
    assert.deepEqual(design.diagnostics.rootTrials, previous.diagnostics.rootTrials);
    assert.equal(design.environmentHash, previous.environmentHash);
    assert(evidence.diagnostics.expanded <= kit.input.budget);
    assert(evidence.searches.every(row => row.counts.modePruned === 0));
    const counts = {};
    for (const row of evidence.searches) for (const [name, value] of Object.entries(row.counts)) counts[name] = (counts[name] ?? 0) + value;
    writeFileSync(resolve(folder, 'search-evidence.json.gz'), gzipSync(JSON.stringify(evidence)));
    save(resolve(folder, 'design.json'), {...design, input: kit.input, counts,
        scoringPolicy: RULE_VERSION, gnnInferenceRequests: 0, ruleBatches: batches, rankedItems});
    console.log(JSON.stringify({kit: kit.kitNumber, phase: 'search-complete', candidates: design.entries.length,
        maximumFunctional: Math.max(0, ...design.entries.map(entry => entry.prediction.functionalEntities)), elapsed_s: design.diagnostics.elapsed_s}));
} else {
    installExactQueryCache();
    const selected = process.argv.find(value => value.startsWith('--kits='))?.slice(7).split(',').map(Number)
        ?? baseline.kits.map(row => row.kitNumber);
    const results = [];
    async function designCase(kit) {
        const folder = resolve(directory, 'kit-' + String(kit.kitNumber).padStart(2, '0'));
        mkdirSync(folder, {recursive: true});
        if (!existsSync(resolve(folder, 'design.json'))) {
            console.log(JSON.stringify({kit: kit.kitNumber, phase: 'search-started'}));
            const child = spawn(process.execPath, ['scripts/evaluate_gnn_rule_comparison.mjs', '--worker-kit=' + kit.kitNumber],
                {windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
            const output = [], errors = [];
            child.stdout.on('data', value => {output.push(value); process.stdout.write(value);});
            child.stderr.on('data', value => {errors.push(value); writeFileSync(resolve(folder, 'progress.log'), Buffer.concat(errors));});
            const code = await new Promise((yes, no) => {child.once('error', no); child.once('close', yes);});
            writeFileSync(resolve(folder, 'stdout.log'), Buffer.concat(output));
            assert.equal(code, 0, Buffer.concat(errors).toString());
        }
        return read(resolve(folder, 'design.json'));
    }
    async function measure(entry) {
        const key = sha(stable(entry.static));
        for (const folder of [resolve(directory, 'records'), resolve(baselineDirectory, 'records')]) {
            const file = resolve(folder, key + '.json.gz');
            if (!existsSync(file)) continue;
            const value = JSON.parse(gunzipSync(readFileSync(file)));
            assert.equal(stable(value.entry.static), stable(entry.static));
            assert.deepEqual(value.physicsPins, protocol.physicsPins);
            return {value, file};
        }
        const value = {...await simulatePose3dCandidate(entry), entry, physicsPins: protocol.physicsPins};
        const file = resolve(directory, 'records', key + '.json.gz');
        assert(value.productionParity.passed);
        writeFileSync(file, gzipSync(JSON.stringify(value)));
        return {value, file};
    }
    function publish() {
        const aggregate = {};
        for (const arm of ['gnn', 'rule']) aggregate[arm] = {
            meanBestTime_s: results.reduce((n, row) => n + (row[arm].bestTime_s ?? 0), 0) / results.length,
            meanSearchTime_s: results.reduce((n, row) => n + row[arm].searchTime_s, 0) / results.length,
            candidates: results.reduce((n, row) => n + row[arm].candidateCount, 0),
            passed: results.reduce((n, row) => n + row[arm].successCount, 0),
            maximumSuccessfulFunctional: Math.max(0, ...results.map(row => row[arm].maximumSuccessfulFunctional))};
        save(resolve(directory, 'report.json'), {completed: results.length === 12, protocol, kits: results, aggregate,
            ruleBetter: results.filter(row => (row.rule.bestTime_s ?? 0) > (row.gnn.bestTime_s ?? 0) + 1e-12).length,
            gnnBetter: results.filter(row => (row.gnn.bestTime_s ?? 0) > (row.rule.bestTime_s ?? 0) + 1e-12).length});
    }
    for (const kit of baseline.kits.filter(row => selected.includes(row.kitNumber))) {
        const folder = resolve(directory, 'kit-' + String(kit.kitNumber).padStart(2, '0'));
        const resultFile = resolve(folder, 'result.json');
        if (existsSync(resultFile)) {results.push(read(resultFile)); publish(); continue;}
        const design = await designCase(kit), rows = [];
        for (const entry of design.entries) {
            const {value, file} = await measure(entry);
            rows.push({candidateId: entry.candidateId, total: entry.prediction.totalEntities,
                functional: entry.prediction.functionalEntities, layers: entry.prediction.actualLayers, label: value.label, evidenceFile: file});
            console.log(JSON.stringify({kit: kit.kitNumber, phase: 'physics-candidate', checked: rows.length,
                total: design.entries.length, status: value.label.status}));
        }
        const passed = rows.filter(row => row.label.status === 'success');
        const result = {kitNumber: kit.kitNumber, input: kit.input, gnn: kit.all,
            rule: {candidateCount: rows.length, successCount: passed.length,
                bestTime_s: passed.length ? Math.max(...passed.map(row => row.label.successfulEffectiveMotionTime_s)) : null,
                maximumSuccessfulFunctional: Math.max(0, ...passed.map(row => row.functional)),
                maximumFunctional: Math.max(0, ...rows.map(row => row.functional)),
                searchTime_s: design.diagnostics.elapsed_s, counts: design.counts, physical: rows}};
        save(resultFile, result); results.push(result); publish();
        console.log(JSON.stringify({kit: kit.kitNumber, phase: 'complete', gnnTime_s: result.gnn.bestTime_s, ruleTime_s: result.rule.bestTime_s}));
    }
}
