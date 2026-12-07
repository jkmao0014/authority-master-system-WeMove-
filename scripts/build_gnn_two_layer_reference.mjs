import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {multiLevelModes, passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {worldPort, cubeRotations, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {bearing} from '../algorithms/track_gnn/scripts/lib/rendered-reverse-descent-v3.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {nativeKit, finishWebCandidate, candidateStock} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-two-layer-reference/v1');
const sourceFile = resolve('output/gnn-multilevel-reuse/v3/diagnostic-prefix/default.json.gz');
const source = JSON.parse(gunzipSync(readFileSync(sourceFile))).entry;
const input = JSON.parse(readFileSync('tests/fixtures/gnn-upper-lower-prefix.json')).input;
const frozenKit = JSON.parse(readFileSync('output/gnn-kit-refinement/v1/schemes/kit-04.json')).kit;
const modes = multiLevelModes(), policy = createSupportedGroovePolicy(), kit = nativeKit(input);
const plan = source.static.plan;
const near = (a, b) => Math.hypot(...a.map((value, index) => value - b[index])) < .00002;
const poseKey = value => value.model + stable(value.r);
const maximumCandidates = 192, targetStable = 3;
const protectedFiles = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs',
    'algorithms/track_gnn/runtime-manifest.json'];
const protectedHashes = Object.fromEntries(protectedFiles.map(file => [file, sha(readFileSync(file))]));
const physicsSHA256 = protectedHashes[protectedFiles[0]];
for (const file of protectedFiles.slice(0, 3)) assert.equal(protectedHashes[file], physicsSHA256);
mkdirSync(resolve(directory, 'records'), {recursive: true});
mkdirSync(resolve(directory, 'examples'), {recursive: true});
installExactQueryCache();

function writeJSON(file, value) {
    const temporary = file + '.tmp';
    writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n');
    renameSync(temporary, file);
}

const groups = new Map();
for (const mode of modes) {
    const key = poseKey(mode);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(mode);
}

function replacementOptions(entity) {
    const visits = plan.visits.filter(visit => visit.id === entity.id), options = [];
    if (!visits.length) {
        for (const [modelName, quantity] of Object.entries(input.inventory)) {
            const model = modelName.replace('.glb', '');
            if (!quantity || model === 'MK') continue;
            for (const r of cubeRotations()) {
                const replacement = {...entity, model, r, quaternion_xyzw: quaternion(r)};
                if (bearing(replacement, 'top').passed && bearing(replacement, 'bottom').passed)
                    options.push({entity: replacement, visits: []});
            }
        }
    } else for (const available of groups.values()) {
        const matched = visits.map(visit => {
            const ip = worldPort(entity, visit.input), op = worldPort(entity, visit.output);
            return available.find(mode => near(mode.ip, ip.position_mm.map((value, axis) => value - entity.center_mm[axis]))
                && near(mode.op, op.position_mm.map((value, axis) => value - entity.center_mm[axis]))
                && near(mode.inormal, ip.normal) && near(mode.onormal, op.normal));
        });
        if (matched.some(mode => !mode)) continue;
        const first = matched[0], replacement = {...entity, model: first.model,
            r: first.r, quaternion_xyzw: quaternion(first.r)};
        if (!bearing(replacement, entity.center_mm[2] > 24 ? 'bottom' : 'top').passed) continue;
        options.push({entity: replacement, visits: matched.map(mode => ({id: entity.id, input: mode.input,
            output: mode.output, witness: mode.localPoints, kind: mode.kind,
            provenance: mode.provenance, closedVertical: false}))});
    }
    const original = {entity, visits};
    return [original, ...options.filter(option => poseKey(option.entity) !== poseKey(entity))];
}

const active = plan.entities.filter(entity => entity.id !== 'finish');
const allOptions = new Map(active.map(entity => [entity.id, replacementOptions(entity)]));
const candidates = new Map(), counters = {attempted: 0, stockRejected: 0, policyRejected: 0, nativeRejected: 0};
function build(options, kind) {
    counters.attempted++;
    const entities = options.map(option => option.entity), used = {};
    for (const entity of entities) used[entity.model] = (used[entity.model] ?? 0) + 1;
    if (Object.entries(used).some(([model, count]) => count > input.inventory[model + '.glb'])) {
        counters.stockRejected++; return;
    }
    const visits = [], cursor = new Map();
    for (const visit of plan.visits.slice(0, -1)) {
        const option = options.find(option => option.entity.id === visit.id);
        const index = cursor.get(visit.id) ?? 0;
        visits.push(option.visits[index]); cursor.set(visit.id, index + 1);
    }
    const partial = {entities, visits};
    if (!policy.plan(partial).passed) {counters.policyRejected++; return;}
    const candidate = finishWebCandidate({...partial, inventory: Object.fromEntries(
        Object.entries(input.inventory).map(([name, count]) => [name.replace('.glb', ''), count]))}, kit,
        {cols: input.cols, rows: input.rows, maxLayers: 2}, policy);
    if (!candidate) {counters.nativeRejected++; return;}
    const key = nativeKey(candidate.plan);
    if (key === nativeKey(plan) || candidates.has(key)) return;
    const candidateId = 'two-layer-reference-' + key.slice(0, 24);
    candidate.scheme = {...candidate.scheme, scheme_id: candidateId,
        name: '二层上下通道复用 · 待物理复核',
        description: '在随机04原始16块库存内调整下降接收与承托姿态，物理参数采用当前统一配置。'};
    const usage = passageUsage(candidate.plan);
    assert.equal(usage.upperThenLowerBodies, 1);
    assert.equal(usage.routeLayers, 2);
    candidates.set(key, {candidateId, environmentHash: source.environmentHash,
        static: {geometryFamily: 'rendered-pose3d', plan: candidate.plan, scheme: candidate.scheme},
        prediction: candidateStock(candidate), reuse: usage,
        refinement: {kind, parentCandidateId: source.candidateId, fromEmptyGNN: false,
            changed: options.filter(option => poseKey(option.entity) !== poseKey(
                active.find(entity => entity.id === option.entity.id))).map(option => ({id: option.entity.id,
                before: active.find(entity => entity.id === option.entity.id).model, after: option.entity.model,
                r: option.entity.r}))}});
}

const originals = active.map(entity => allOptions.get(entity.id)[0]);
// Change the receiving block and the descent pose before widening the local neighbourhood.
const order = ['bearing-8883b14ecae3d8', 'action-736624ead3bda7', 'initial-bearing-4b4f07ce9e3f', 'start'];
for (const id of order) for (const option of allOptions.get(id).slice(1))
    build(originals.map(original => original.entity.id === id ? option : original), 'single-body-pose-or-model');

const pairs = [[order[0], order[1]], [order[0], order[2]], [order[1], order[2]],
    [order[0], order[3]], [order[1], order[3]]];
for (let round = 1; round < 40 && candidates.size < maximumCandidates; round++) {
    for (const [first, second] of pairs) {
        const firstOptions = allOptions.get(first), secondOptions = allOptions.get(second);
        for (let index = 1; index <= round; index++) {
            const other = round + 1 - index;
            if (!firstOptions[index] || !secondOptions[other]) continue;
            build(originals.map(original => original.entity.id === first ? firstOptions[index]
                : original.entity.id === second ? secondOptions[other] : original), 'two-body-pose-or-model');
            if (candidates.size >= maximumCandidates) break;
        }
        if (candidates.size >= maximumCandidates) break;
    }
}

const entries = [...candidates.values()].slice(0, maximumCandidates);
const protocol = {kind: 'local-two-layer-reference', kit: 4, input, sourceFile, sourceSHA256: sha(readFileSync(sourceFile)),
    scriptSHA256: sha(readFileSync(new URL(import.meta.url))), protectedHashes,
    candidateLimit: maximumCandidates, targetStable, stableCriterion: {frequencies: [1920, 3840, 7680],
        allOrderedPassagesAndMK: true, maximumRelativeTimeSpread: .05, rawMeshAndEnergyQualityRequired: true},
    changedPhysicsParameters: [], graphRetraining: false, fromEmptyGNN: false, exhaustive: false,
    optionCounts: Object.fromEntries([...allOptions].map(([id, options]) => [id, options.length])),
    generationCounts: counters, candidates: entries.length};
writeJSON(resolve(directory, 'protocol.json'), protocol);
writeJSON(resolve(directory, 'candidates.json'), entries);
console.log(JSON.stringify({phase: 'generated', candidates: entries.length, counts: counters,
    options: protocol.optionCounts}));
if (process.argv.includes('--generate-only')) process.exit(0);

const rows = [];
for (const entry of entries) {
    const file = resolve(directory, 'records', entry.candidateId + '.json.gz');
    let result;
    if (existsSync(file)) {
        result = JSON.parse(gunzipSync(readFileSync(file)));
        assert.equal(result.physicsSHA256, physicsSHA256);
        assert.equal(stable(result.entry.static), stable(entry.static));
    } else {
        const measured = await simulatePose3dCandidate(entry);
        result = {entry, physicsSHA256, ...measured};
        const measurements = [{frequency: 3840, label: measured.label}];
        if (measured.label.status === 'success') for (const frequency of [1920, 7680]) {
            const checked = await checkExtensionAtFrequency(entry, frequency);
            const stepFile = resolve(directory, 'records', entry.candidateId + '-' + frequency + '.json.gz');
            writeFileSync(stepFile, gzipSync(JSON.stringify(checked)));
            measurements.push({frequency, label: checked.label, quality: checked.quality, file: stepFile});
            if (checked.label.status !== 'success') break;
        }
        const allPassed = measurements.length === 3 && measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = allPassed ? (Math.max(...times) - Math.min(...times))
            / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
        result.stability = {passed: allPassed && spread <= .05, spread, measurements};
        writeFileSync(file, gzipSync(JSON.stringify(result)));
    }
    rows.push({candidateId: entry.candidateId, refinement: entry.refinement, reuse: entry.reuse,
        stock: entry.prediction, label: result.label, stability: result.stability,
        productionParity: result.productionParity, recordFile: file});
    const stableRows = rows.filter(row => row.stability.passed);
    writeJSON(resolve(directory, 'report.json'), {completed: false, protocol, tested: rows.length,
        defaultPassed: rows.filter(row => row.label.status === 'success').length,
        stablePassed: stableRows.length, rows});
    console.log(JSON.stringify({phase: 'physics', tested: rows.length, candidateId: entry.candidateId,
        changed: entry.refinement.changed.map(value => value.before + '>' + value.after),
        status: result.label.status, time: result.label.successfulEffectiveMotionTime_s,
        stable: result.stability.passed, spread: result.stability.spread, stableFound: stableRows.length}));
    if (stableRows.length >= targetStable) break;
}

const accepted = rows.filter(row => row.stability.passed);
for (const row of accepted) {
    const entry = entries.find(entry => entry.candidateId === row.candidateId);
    const scheme = structuredClone(entry.static.scheme);
    const definitions = new Map(frozenKit.data.items.map(item => [item.definition.model_id, item.definition]));
    for (const [name, definition] of Object.entries(scheme.definitions)) {
        const frozen = definitions.get(definition.model_id);
        assert(frozen && frozen.model_sha256 === definition.model_sha256);
        scheme.definitions[name] = structuredClone(frozen);
    }
    scheme.kit = frozenKit;
    scheme.name = '二层上下复用 · 三步长稳定通过';
    scheme.description = `5块实体，含功能积木承托，同一实体经过两种高度通道。三步长完整通过，时间相对极差${(row.stability.spread * 100).toFixed(2)}%。局部结构搜索获得。`;
    const {WTrack} = renderedCatalog();
    WTrack.validate(scheme);
    assert.equal(WTrack.inventory(scheme).issues.length, 0);
    writeJSON(resolve(directory, 'examples', row.candidateId + '.json'), scheme);
}
for (const file of protectedFiles) assert.equal(sha(readFileSync(file)), protectedHashes[file]);
writeJSON(resolve(directory, 'report.json'), {completed: true, protocol, tested: rows.length,
    stoppedAfterTarget: accepted.length >= targetStable, candidatesUntested: entries.length - rows.length,
    defaultPassed: rows.filter(row => row.label.status === 'success').length,
    stablePassed: accepted.length, rows});
console.log(JSON.stringify({completed: true, tested: rows.length, stablePassed: accepted.length,
    report: resolve(directory, 'report.json')}));
