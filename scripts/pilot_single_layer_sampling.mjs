import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {createSingleLayerSampler, pathFamily, VERSION} from './lib/single-layer-long-sampler.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory = resolve('output/single-layer-long/v1-pilot');
const read = file => JSON.parse(readFileSync(file));
const baseline = read('output/gnn-all-actions/v1/report.json');
for (const [file, hash] of Object.entries(baseline.protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
installExactQueryCache();
mkdirSync(resolve(directory, 'records'), {recursive: true});
const samplers = baseline.kits.map(kit => createSingleLayerSampler({...kit.input, maxLayers: 1, minimumLayers: 1}));
const manual = read('output/gnn-user-route-audit/v1/declared-plan.json');
const forbiddenFamilies = new Set([pathFamily(manual, samplers[0].inventory)]);
const forbiddenPhysical = new Set([physicalKey(staticRoute({plan: manual}, samplers[0].inventory))]);
const reference = JSON.parse(gunzipSync(readFileSync('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz')));
forbiddenPhysical.add(physicalKey(staticRoute({plan: reference.entry.static.plan}, samplers[0].inventory)));
const rows = [], seen = new Set();
let attempted = 0, duplicates = 0, referenceExcluded = 0;
for (let index = 0; index < 150 && rows.length < 30; index++) {
    attempted++;
    const kitIndex = index % 12, epoch = Math.floor(index / 12), sampler = samplers[kitIndex];
    const guides = sampler.roots.map((root, i) => ({root, i})).filter(row => ['straight', 'quarter-arc'].includes(row.root.state.visits[0].kind));
    const rootIndex = index % 10 === 9 ? (index + epoch * 5) % sampler.roots.length
        : guides[(index + epoch * 5) % guides.length].i;
    const result = sampler.walk({seed: Number.parseInt(sha('20261119:surface-pilot:' + index).slice(0, 8), 16),
        rootIndex, targetBodies: 10 + (epoch + kitIndex) % 6, maximumAttempts: 128});
    if (!result.candidate) continue;
    if (forbiddenFamilies.has(result.familyKey) || forbiddenPhysical.has(result.physicalKey)) {referenceExcluded++; continue;}
    if (seen.has(result.physicalKey)) {duplicates++; continue;}
    seen.add(result.physicalKey);
    const entry = {candidateId: 'surface-' + result.physicalKey.slice(0, 24), static: {
        geometryFamily: 'rendered-pose3d', plan: result.candidate.plan, scheme: result.candidate.scheme}};
    const value = await simulatePose3dCandidate(entry);
    assert(value.productionParity.passed);
    const file = resolve(directory, 'records', result.physicalKey + '.json.gz');
    writeFileSync(file, gzipSync(JSON.stringify({...value, entry, physicsPins: baseline.protocol.physicsPins})));
    const row = {kit: kitIndex + 1, walk: index, target: result.targetBodies, seed: '20261119:surface-pilot:' + index,
        physicalKey: result.physicalKey, familyKey: result.familyKey, counts: result.counts, label: value.label, file};
    rows.push(row);
    console.log(JSON.stringify({checked: rows.length, walk: index, bodies: row.counts.functionalEntities,
        visits: row.counts.routeVisits, status: row.label.status, reason: row.label.reason,
        time_s: row.label.successfulEffectiveMotionTime_s}));
    writeFileSync(resolve(directory, 'report.json'), JSON.stringify({version: VERSION, completed: false, attempted,
        rows, duplicates, referenceExcluded, stats: samplers.map(sampler => sampler.stats)}, null, 2) + '\n');
}
const passed = rows.filter(row => row.label.status === 'success');
const report = {version: VERSION, completed: true, attempted, checked: rows.length, passed: passed.length,
    maximumPassedBodies: Math.max(0, ...passed.map(row => row.counts.functionalEntities)),
    bestTime_s: Math.max(0, ...passed.map(row => row.label.successfulEffectiveMotionTime_s)),
    distinctPassedFamilies: new Set(passed.map(row => row.familyKey)).size,
    rows, duplicates, referenceExcluded, physicsPins: baseline.protocol.physicsPins,
    gnnCalls: 0, teacherLayoutsUsedForGeneration: false, manualReferenceExcludedFromData: true,
    singleFrequencyOnly: true, trainingDataWritten: false, stats: samplers.map(sampler => sampler.stats)};
writeFileSync(resolve(directory, 'report.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({completed: true, checked: rows.length, passed: passed.length,
    maximumPassedBodies: report.maximumPassedBodies, bestTime_s: report.bestTime_s, families: report.distinctPassedFamilies}));
