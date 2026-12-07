import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {multiLevelModes, passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {worldPort, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {nativeKit, finishWebCandidate, candidateStock} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-two-layer-reference/v2');
const input = JSON.parse(readFileSync('tests/fixtures/gnn-upper-lower-prefix.json')).input;
const modes = multiLevelModes(), kit = nativeKit(input), policy = createSupportedGroovePolicy();
const near = (a, b) => Math.hypot(...a.map((value, index) => value - b[index])) < .00002;
const write = (name, value) => writeFileSync(resolve(directory, name), JSON.stringify(value, null, 2) + '\n');
const entity = (id, model, center_mm, r) => ({id, model, center_mm, r, quaternion_xyzw: quaternion(r)});
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const inverted = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
const quarterTurn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
const reversedTop = [[0, 1, 0], [1, 0, 0], [0, 0, -1]];
const protectedFiles = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs',
    'algorithms/track_gnn/runtime-manifest.json'];
const pins = Object.fromEntries(protectedFiles.map(file => [file, sha(readFileSync(file))]));
const physicsSHA256 = pins[protectedFiles[0]];
for (const file of protectedFiles.slice(0, 3)) assert.equal(pins[file], physicsSHA256);
mkdirSync(resolve(directory, 'records'), {recursive: true});
mkdirSync(resolve(directory, 'examples'), {recursive: true});
installExactQueryCache();

function visit(body, inputPoint, inputNormal, outputPoint, outputNormal) {
    const mode = modes.find(mode => mode.model === body.model && stable(mode.r) === stable(body.r)
        && near(mode.ip, inputPoint.map((value, axis) => value - body.center_mm[axis]))
        && near(mode.op, outputPoint.map((value, axis) => value - body.center_mm[axis]))
        && near(mode.inormal, inputNormal) && near(mode.onormal, outputNormal));
    if (!mode) return null;
    return {id: body.id, input: mode.input, output: mode.output, witness: mode.localPoints,
        kind: mode.kind, provenance: mode.provenance, closedVertical: false};
}

function groundOptions(id, center, inputNormal, outputNormal, models) {
    return modes.filter(mode => models.includes(mode.model) && mode.inormal[2] === 0 && mode.onormal[2] === 0
        && near(mode.ip, inputNormal.map((value, axis) => axis === 2 ? 24 : value * 24))
        && near(mode.op, outputNormal.map((value, axis) => axis === 2 ? 24 : value * 24))
        && near(mode.inormal, inputNormal) && near(mode.onormal, outputNormal))
        .map(mode => ({entity: entity(id, mode.model, center, mode.r),
            visit: {id, input: mode.input, output: mode.output, witness: mode.localPoints,
                kind: mode.kind, provenance: mode.provenance, closedVertical: false}}));
}

const candidates = new Map(), counts = {attempted: 0, policyRejected: 0, nativeRejected: 0};
function add(entities, visits, family) {
    counts.attempted++;
    if (visits.some(value => !value)) {counts.policyRejected++; return;}
    if (!policy.plan({entities, visits}).passed) {counts.policyRejected++; return;}
    const inventory = Object.fromEntries(Object.entries(input.inventory).map(([name, count]) => [name.replace('.glb', ''), count]));
    const candidate = finishWebCandidate({entities, visits, inventory}, kit,
        {cols: input.cols, rows: input.rows, maxLayers: 2}, policy);
    if (!candidate) {counts.nativeRejected++; return;}
    const key = nativeKey(candidate.plan);
    if (candidates.has(key)) return;
    const candidateId = 'sloping-reference-' + key.slice(0, 24);
    candidate.scheme = {...candidate.scheme, scheme_id: candidateId,
        name: '二层连续下降接法 · 待物理复核', description: '原始11号侧口下降后连接下层原始通道，重力9.81，原始16块库存。'};
    const reuse = passageUsage(candidate.plan);
    assert(reuse.upperThenLowerBodies === 1 && reuse.routeLayers === 2);
    candidates.set(key, {candidateId, static: {geometryFamily: 'rendered-pose3d',
        plan: candidate.plan, scheme: candidate.scheme}, prediction: candidateStock(candidate), reuse,
        refinement: {family, fromEmptyGNN: false, method: 'original-side-outlet-descent-and-ground-return'}});
}

// A side exit on the original sloping channel feeds actual lower-layer corners.
const root = entity('start', '4', [312, -312, 72], inverted);
const bearingRoot = entity('bearing-start', '2', [312, -312, 24], quarterTurn);
const descent = entity('descent', '11', [264, -312, 72], inverted);
const bearingDescent = entity('bearing-descent', '4', [264, -312, 24], identity);
const startVisit = visit(root, [336, -312, 72], [1, 0, 0], [288, -312, 72], [-1, 0, 0]);
const descentVisit = visit(descent, [288, -312, 72], [1, 0, 0], [264, -336, 48], [0, -1, 0]);
const reuseVisit = visit(root, [312, -336, 48], [0, -1, 0], [312, -288, 48], [0, 1, 0]);
for (const first of groundOptions('corner-a', [264, -360, 24], [0, 1, 0], [1, 0, 0], ['5', '6', '7', '8']))
    for (const second of groundOptions('corner-b', [312, -360, 24], [-1, 0, 0], [0, 1, 0], ['5', '6', '7', '8']))
        add([root, bearingRoot, descent, bearingDescent, first.entity, second.entity],
            [startVisit, descentVisit, first.visit, second.visit, reuseVisit], 'perpendicular-lower-channel-return');

for (const rootModel of ['2', '3']) {
    const source = entity('start', rootModel, [312, -312, 72], rootModel === '3' ? reversedTop : inverted);
    const floor = entity('bearing-start', rootModel === '3' ? '2' : '4', [312, -312, 24], identity);
    const initial = visit(source, [336, -312, 72], [1, 0, 0], [288, -312, 72], [-1, 0, 0]);
    const reused = visit(source, [336, -312, 48], [1, 0, 0], [288, -312, 48], [-1, 0, 0]);
    const afterReuse = visit(bearingDescent, [288, -312, 48], [1, 0, 0], [240, -312, 48], [-1, 0, 0]);
    const straight = groundOptions('straight', [312, -360, 24], [-1, 0, 0], [1, 0, 0], ['9'])[0];
    for (const a of groundOptions('corner-a', [264, -360, 24], [0, 1, 0], [1, 0, 0], ['5', '6', '7', '8']))
        for (const b of groundOptions('corner-b', [360, -360, 24], [-1, 0, 0], [0, 1, 0], ['5', '6', '7', '8']))
            for (const c of groundOptions('corner-c', [360, -312, 24], [0, -1, 0], [-1, 0, 0], ['5', '6', '7', '8']))
                add([source, floor, descent, bearingDescent, a.entity, straight.entity, b.entity, c.entity],
                    [initial, descentVisit, a.visit, straight.visit, b.visit, c.visit, reused, afterReuse],
                    'parallel-lower-channel-return');
}

const entries = [...candidates.values()];
const protocol = {kind: 'two-layer-original-side-descent', kit: 4, input, protectedHashes: pins,
    scriptSHA256: sha(readFileSync(new URL(import.meta.url))), candidates: entries.length, counts,
    maximumRelativeTimeSpread: .05, frequencies: [1920, 3840, 7680], exhaustive: false,
    fromEmptyGNN: false, changedPhysicsParameters: []};
write('protocol.json', protocol); write('candidates.json', entries);
console.log(JSON.stringify({phase: 'generated', candidates: entries.length, counts}));
if (process.argv.includes('--generate-only')) process.exit(0);
const rows = [];
for (const entry of entries) {
    const recordFile = resolve(directory, 'records', entry.candidateId + '.json.gz');
    let value;
    if (existsSync(recordFile)) {
        value = JSON.parse(gunzipSync(readFileSync(recordFile)));
        assert.equal(value.physicsSHA256, physicsSHA256);
        assert.equal(stable(value.entry.static), stable(entry.static));
    } else {
        value = {entry, physicsSHA256, ...await simulatePose3dCandidate(entry)};
        const measurements = [{frequency: 3840, label: value.label}];
        if (value.label.status === 'success') for (const frequency of [1920, 7680]) {
            const checked = await checkExtensionAtFrequency(entry, frequency);
            const file = resolve(directory, 'records', entry.candidateId + '-' + frequency + '.json.gz');
            writeFileSync(file, gzipSync(JSON.stringify(checked)));
            measurements.push({frequency, label: checked.label, quality: checked.quality, file});
            if (checked.label.status !== 'success') break;
        }
        const allPassed = measurements.length === 3 && measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = allPassed ? (Math.max(...times) - Math.min(...times))
            / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
        value.stability = {passed: allPassed && spread <= .05, spread, measurements};
        writeFileSync(recordFile, gzipSync(JSON.stringify(value)));
    }
    rows.push({candidateId: entry.candidateId, family: entry.refinement.family, stock: entry.prediction,
        reuse: entry.reuse, label: value.label, stability: value.stability, recordFile});
    write('report.json', {completed: false, protocol, tested: rows.length,
        stablePassed: rows.filter(row => row.stability.passed).length, rows});
    console.log(JSON.stringify({phase: 'physics', tested: rows.length, label: value.label,
        stable: value.stability.passed, spread: value.stability.spread}));
    if (rows.filter(row => row.stability.passed).length >= 3) break;
}
for (const file of protectedFiles) assert.equal(sha(readFileSync(file)), pins[file]);
write('report.json', {completed: true, protocol, tested: rows.length,
    stablePassed: rows.filter(row => row.stability.passed).length, rows});
console.log(JSON.stringify({completed: true, tested: rows.length, stablePassed: rows.filter(row => row.stability.passed).length}));
