import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, appendFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {searchPose3dWeb as previousSearch} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v10.mjs';
import {searchPose3dWeb as reuseSearch, validatePose3dInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v11.mjs';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {pose3dEnvironment} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

let text = '';
for await (const chunk of process.stdin) text += chunk;
const {input, directory, modelDirectory, version} = JSON.parse(text);
assert([10, 11].includes(version));
const validated = validatePose3dInput(input), started = performance.now();
mkdirSync(directory, {recursive: true}); installExactQueryCache();
const scorer = await offlineScorer(modelDirectory,
    frame => appendFileSync(resolve(directory, 'scoring.jsonl'), JSON.stringify(frame) + '\n'),
    error => appendFileSync(resolve(directory, 'scorer-stderr.log'), error));
let result;
try {result = await (version === 11 ? reuseSearch : previousSearch)(input,
    {score: scorer.score, progress: row => process.stderr.write(JSON.stringify(row) + '\n')});}
finally {scorer.close();}
assert(result.diagnostics.expanded <= input.budget);
const entries = result.entries.map(candidate => {
    const candidateId = 'pose3d-prefix-' + candidate.key.slice(0, 24);
    for (const [model, count] of Object.entries(candidate.used)) assert(count <= validated.nativeInventory[model]);
    assert(candidate.totalEntities <= 16);
    const scheme = {...candidate.candidate.scheme, scheme_id: candidateId,
        name: '继续搜索GNN候选 · ' + candidate.actualLayers + '层 · ' + candidate.totalEntities + '块',
        description: '从套装库存和原始通道逐步搜索，支撑计入16块。候选尚需当前平台物理仿真复核。'};
    return {candidateId, environmentHash: pose3dEnvironment().environmentHash,
        static: {geometryFamily: 'rendered-pose3d', plan: candidate.candidate.plan, scheme},
        prediction: {...Object.fromEntries(['totalEntities', 'functionalEntities', 'supportEntities', 'actualLayers',
            'routeLayers', 'routeVisits', 'used', 'unused'].map(key => [key, candidate[key]])),
            valueProxy: candidate.prediction.score, captureScore: candidate.prediction.probability,
            predictedMovingTime_s: candidate.prediction.movingTime_s}, reuse: passageUsage(candidate.candidate.plan)};
});
const value = {input, version, elapsed_s: (performance.now() - started) / 1000,
    modelManifestSHA256: sha(readFileSync(resolve(modelDirectory, 'review-manifest.json'))), entries, diagnostics: result.diagnostics};
writeFileSync(resolve(directory, 'search-evidence.json.gz'), gzipSync(JSON.stringify(result)));
writeFileSync(resolve(directory, 'design.json'), JSON.stringify(value, null, 2) + '\n');
process.stdout.write(JSON.stringify({version, entries: entries.length, elapsed_s: value.elapsed_s,
    reused: entries.filter(entry => entry.reuse.reusedBodies).length,
    upperThenLower: entries.filter(entry => entry.reuse.upperThenLowerBodies).length}));
