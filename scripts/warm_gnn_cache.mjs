import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, statSync} from 'node:fs';
import {resolve, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {createResultCache} from '../algorithms/track_gnn/result-cache.mjs';

const platform = resolve(dirname(fileURLToPath(import.meta.url)), '..');
assert(process.argv[2], 'Provide the completed migration verification directory');
const evidence = resolve(process.argv[2]);
const root = resolve(platform, 'algorithms/track_gnn');
const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const beforeFile = resolve(platform, 'output/gnn-cache/v1/pre-cache-runtime-manifest.json');
const delivery = read(resolve(evidence, 'delivery.json'));
assert.equal(hash(readFileSync(beforeFile)), delivery.sourcePins['algorithms/track_gnn/runtime-manifest.json']);
const before = read(beforeFile), manifestFile = resolve(root, 'runtime-manifest.json');
const manifest = read(manifestFile), revision = hash(readFileSync(manifestFile));
for (const [name, pin] of Object.entries(before.entries)) {
    if (name !== 'service.mjs') assert.equal(manifest.entries[name]?.sha256, pin.sha256, 'Inference dependency changed ' + name);
}
const cache = createResultCache({root, directory: resolve(platform, '.local-data/gnn-cache'),
    revision, modelId: manifest.modelId});
const cases = read(resolve(evidence, 'cases.json')), rows = [];
for (const selected of cases) {
    const prefix = 'kit-' + String(selected.number).padStart(2, '0');
    const resultFile = resolve(evidence, prefix + '-platform-design.json');
    const comparisonFile = resolve(evidence, prefix + '-platform-comparison.json');
    const result = read(resultFile), comparison = read(comparisonFile);
    const round = read(resolve(root, 'output/platform-web/v1/designs', result.searchId + '.json'));
    assert.equal(round.searchId, result.searchId);
    assert.equal(round.modelId, result.modelId);
    assert.equal(comparison.searchId, result.searchId);
    const entry = cache.seed(selected.input, result, round, comparison,
        statSync(resultFile).mtime.toISOString(), statSync(comparisonFile).mtime.toISOString());
    rows.push({number: selected.number, key: entry.key, sourceSearchId: result.searchId,
        candidates: result.entries.length, physicalRows: comparison.rows.length,
        bestTime_s: comparison.bestSuccessfulTime_s, expiresAt: new Date(entry.expiresAt).toISOString()});
}
const summary = {revision, ttlSeconds: cache.ttlSeconds, cases: rows.length, rows};
writeFileSync(resolve(platform, 'output/gnn-cache/v1/warm.json'), JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify({warmed: rows.length, ttlSeconds: cache.ttlSeconds}));
