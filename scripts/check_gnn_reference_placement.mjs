import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {nativeKit, finishWebCandidate, candidateStock} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory = resolve('output/gnn-two-layer-reference/placement');
mkdirSync(resolve(directory, 'records'), {recursive: true});
const sourceFile = 'output/gnn-multilevel-reuse/v3/diagnostic-prefix/default.json.gz';
const parent = JSON.parse(gunzipSync(readFileSync(sourceFile))).entry;
const input = JSON.parse(readFileSync('tests/fixtures/gnn-upper-lower-prefix.json')).input;
const kit = nativeKit(input), policy = createSupportedGroovePolicy();
const shifts = [[-240, 288, 0], [-192, 288, 0], [-240, 240, 0], [-192, 240, 0], [0, 288, 0], [-240, 0, 0]];
const protocol = {kind: 'rigid-grid-translation-control', sourceFile, sourceSHA256: sha(readFileSync(sourceFile)),
    scriptSHA256: sha(readFileSync(new URL(import.meta.url))), shifts, input,
    physicsSHA256: sha(readFileSync('packages/marble-physics/simulate.mjs')),
    maximumRelativeTimeSpread: .05, frequencies: [1920, 3840, 7680], fromEmptyGNN: false,
    changedPhysicsParameters: [], exhaustive: false};
const write = (file, value) => writeFileSync(resolve(directory, file), JSON.stringify(value, null, 2) + '\n');
write('protocol.json', protocol);
const rows = [];
for (const shift of shifts) {
    const entities = parent.static.plan.entities.filter(entity => entity.id !== 'finish').map(entity =>
        ({...entity, center_mm: entity.center_mm.map((value, axis) => value + shift[axis])}));
    const candidate = finishWebCandidate({entities, visits: parent.static.plan.visits.slice(0, -1)}, kit,
        {cols: input.cols, rows: input.rows, maxLayers: 2}, policy);
    assert(candidate);
    const candidateId = 'placement-reference-' + nativeKey(candidate.plan).slice(0, 24);
    const entry = {candidateId, static: {geometryFamily: 'rendered-pose3d', plan: candidate.plan,
        scheme: {...candidate.scheme, scheme_id: candidateId, name: '二层复用平移对照 · 待验证'}},
        prediction: candidateStock(candidate), reuse: passageUsage(candidate.plan), shift_mm: shift};
    const file = resolve(directory, 'records', candidateId + '.json.gz');
    let value;
    if (existsSync(file)) value = JSON.parse(gunzipSync(readFileSync(file)));
    else {
        value = {entry, physicsSHA256: protocol.physicsSHA256, ...await simulatePose3dCandidate(entry)};
        const measurements = [{frequency: 3840, label: value.label}];
        if (value.label.status === 'success') for (const frequency of [1920, 7680]) {
            const checked = await checkExtensionAtFrequency(entry, frequency);
            const stepFile = resolve(directory, 'records', candidateId + '-' + frequency + '.json.gz');
            writeFileSync(stepFile, gzipSync(JSON.stringify(checked)));
            measurements.push({frequency, label: checked.label, file: stepFile});
            if (checked.label.status !== 'success') break;
        }
        const allPassed = measurements.length === 3 && measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = allPassed ? (Math.max(...times) - Math.min(...times))
            / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
        value.stability = {passed: allPassed && spread <= .05, spread, measurements};
        writeFileSync(file, gzipSync(JSON.stringify(value)));
    }
    assert.equal(value.physicsSHA256, protocol.physicsSHA256);
    rows.push({candidateId, shift_mm: shift, label: value.label, stability: value.stability, recordFile: file});
    write('report.json', {completed: false, protocol, rows});
    console.log(JSON.stringify(rows.at(-1)));
}
write('report.json', {completed: true, protocol, rows});
