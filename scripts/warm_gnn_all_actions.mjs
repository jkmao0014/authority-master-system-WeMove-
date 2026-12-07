import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {randomUUID} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {createResultCache} from '../algorithms/track_gnn/result-cache.mjs';
import {recordView} from '../algorithms/track_gnn/scripts/lib/platform-web-v3.mjs';
import {bestMeasuredCandidate} from '../algorithms/track_gnn/scripts/lib/physical-candidate-choice-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const root = resolve('algorithms/track_gnn'), folder = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file));
const report = read(resolve(folder, 'report.json'));
assert(report.completed && report.kits.length === 12);
const revision = sha(readFileSync(resolve(root, 'runtime-manifest.json')));
const caches = new Map(), rows = [];
mkdirSync(resolve(root, 'output/platform-web/v1/designs'), {recursive: true});
for (const kit of report.kits) for (const arm of ['old', 'all']) {
    const evidence = resolve(folder, 'kit-' + String(kit.kitNumber).padStart(2, '0'), arm);
    const design = read(resolve(evidence, 'design.json'));
    assert.deepEqual(design.modelPins, report.protocol.modelPins);
    assert.deepEqual(design.physicsPins, report.protocol.physicsPins);
    if (!caches.has(design.modelId)) caches.set(design.modelId, createResultCache({root,
        directory: resolve('.local-data/gnn-cache'), revision, modelId: design.modelId}));
    const searchId = randomUUID(), comparisonId = randomUUID();
    const {input, modelPins, physicsPins, counts, wallTime_s, ...generated} = design;
    const searchArm = arm === 'all' ? 'stepwise-all-actions' : 'stepwise-paired';
    const result = {...generated, searchId, arm: searchArm};
    const round = {...result, input, evidenceDirectory: evidence,
        traceSHA256: sha(readFileSync(resolve(evidence, 'search-evidence.json.gz')))};
    const physical = [], records = new Map();
    for (const entry of design.entries) {
        const key = sha(stable(entry.static));
        const value = JSON.parse(gunzipSync(readFileSync(resolve(folder, 'records', key + '.json.gz'))));
        assert.equal(stable(value.entry.static), stable(entry.static));
        assert.deepEqual(value.physicsPins, physicsPins);
        records.set(entry.candidateId, value);
        physical.push({candidateId: entry.candidateId, totalEntities: entry.prediction.totalEntities,
            functionalEntities: entry.prediction.functionalEntities, supportEntities: entry.prediction.supportEntities,
            layers: entry.prediction.actualLayers, label: value.label, quality: value.quality, productionParity: value.productionParity});
    }
    const best = bestMeasuredCandidate(physical);
    const comparison = {searchId, comparisonId, modelId: design.modelId, environmentHash: design.environmentHash,
        completionVersion: design.completionVersion, rows: physical, bestCandidateId: best?.candidateId ?? null,
        bestSuccessfulTime_s: best?.label.successfulEffectiveMotionTime_s ?? null,
        successfulCandidates: physical.filter(row => row.label.status === 'success').length,
        physicsRuns: physical.length, candidatePoolOnly: true, singleProfileOnly: true, trainingEligible: false,
        bestPhysical: best ? recordView(records.get(best.candidateId).record, best.label) : null};
    writeFileSync(resolve(root, 'output/platform-web/v1/designs', searchId + '.json'), JSON.stringify(round), {flag: 'wx'});
    const seeded = caches.get(design.modelId).seed({...input, arm: searchArm}, result, round, comparison);
    rows.push({kitNumber: kit.kitNumber, arm: searchArm, sourceSearchId: searchId, candidates: design.entries.length,
        bestTime_s: comparison.bestSuccessfulTime_s, key: seeded.key, expiresAt: new Date(seeded.expiresAt).toISOString()});
}
writeFileSync(resolve(folder, 'warm-cache.json'), JSON.stringify({completed: true, revision, rows}, null, 2));
console.log(JSON.stringify({completed: true, cacheCases: rows.length, arms: [...new Set(rows.map(row => row.arm))]}));
