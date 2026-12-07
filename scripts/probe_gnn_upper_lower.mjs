import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {finishWithReuse, passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {nativeKit, candidateStock} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {pose3dEnvironment} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';

const fixture = JSON.parse(readFileSync('tests/fixtures/gnn-upper-lower-prefix.json'));
const directory = resolve('output/gnn-multilevel-reuse/v3/diagnostic-prefix');
mkdirSync(directory, {recursive: true}); installExactQueryCache();
const result = finishWithReuse(fixture.state, nativeKit(fixture.input),
    {cols: 12, rows: 12, maxLayers: 2}, createSupportedGroovePolicy());
assert(result.candidate);
const candidate = result.candidate, stock = candidateStock(candidate), usage = passageUsage(candidate.plan);
assert(usage.upperThenLowerBodies === 1 && usage.reusedBodies === 1);
const candidateId = 'pose3d-prefix-' + nativeKey(candidate.plan).slice(0, 24);
const scheme = {...candidate.scheme, scheme_id: candidateId,
    name: '上下通道复用诊断 · 同一3号实体 · 待物理验证'};
const entry = {candidateId, environmentHash: pose3dEnvironment().environmentHash,
    static: {geometryFamily: 'rendered-pose3d', plan: candidate.plan, scheme}, prediction: stock, reuse: usage};
const value = {entry, ...await simulatePose3dCandidate(entry)};
writeFileSync(resolve(directory, 'default.json.gz'), gzipSync(JSON.stringify(value)));
const measurements = [{frequency: 3840, label: value.label}];
for (const frequency of [1920, 7680]) {
    const checked = await checkExtensionAtFrequency(entry, frequency);
    writeFileSync(resolve(directory, frequency + '.json.gz'), gzipSync(JSON.stringify(checked)));
    measurements.push({frequency, label: checked.label});
}
const allPassed = measurements.every(row => row.label.status === 'success');
const times = measurements.map(row => row.label.successfulEffectiveMotionTime_s);
const spread = allPassed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b) / times.length) : null;
const report = {completed: true, kind: 'known-partial-scene-diagnostic', fromEmptyGNN: false,
    suppliedPrefixVisits: fixture.state.visits.length, stock, usage,
    stable: allPassed && spread <= .05, spread, measurements, candidateId};
const status = report.stable ? '三步长稳定通过' : value.label.status === 'success' ? '默认通过，步长不稳定' : '默认物理未通过';
scheme.name = '上下通道复用诊断 · 同一3号实体 · ' + status;
writeFileSync(resolve(directory, 'scheme.json'), JSON.stringify(scheme, null, 2) + '\n');
writeFileSync(resolve(directory, 'report.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report));
