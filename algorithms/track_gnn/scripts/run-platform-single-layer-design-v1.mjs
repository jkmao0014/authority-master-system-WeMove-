import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { installBoundedPlanningCache } from './lib/bounded-planning-cache.mjs';
import { openingRootContext, searchOpeningAware } from './lib/single-layer-opening-search-v2.mjs';
import { boundaryScorer } from './lib/rendered-pose3d-boundary-scorer-v1.mjs';
import { MODEL_DIRECTORY, singleLayerDesignView } from './lib/platform-single-layer-v1.mjs';
import { PROJECT_ROOT as root, sha } from './lib/platform-simulation.mjs';

let text = '';
for await (const chunk of process.stdin) text += chunk;
const { input, directory } = JSON.parse(text);
assert((input.minimumLayers ?? 1) === 1 && input.maxLayers === 1, '单层长轨模型仅支持1层');
const manifest = JSON.parse(readFileSync(resolve(MODEL_DIRECTORY, 'review-manifest.json')));
for (const [file, hash] of Object.entries(manifest.files)) {
    assert.equal(sha(readFileSync(resolve(MODEL_DIRECTORY, file))), hash, '单层GNN权重校验失败');
}
installBoundedPlanningCache();
const started = performance.now();
const context = openingRootContext(input);
if (context.input.startModel !== 'auto') {
    const model = context.input.startModel.slice(0, -4);
    context.roots = context.roots.filter(row => row.state.entities[0].model === model);
    context.rootAudit = { ...context.rootAudit, startModel: model, retained: context.roots.length };
    assert(context.roots.length, '该积木没有满足单层规则的起点通道，请尝试自动选起点');
}
const scorer = await boundaryScorer({ modelDirectory: MODEL_DIRECTORY });
try {
    const result = await searchOpeningAware(input, {
        context, score: scorer.score, progress: event => process.stderr.write(JSON.stringify(event) + '\n'),
    });
    const rows = result.entries.map(row => ({
        key: row.key, prediction: row.prediction,
        static: { geometryFamily: 'rendered-pose3d', plan: row.candidate.plan, scheme: row.candidate.scheme },
    }));
    const value = singleLayerDesignView(input, rows, {
        ...result.diagnostics, elapsed_s: (performance.now() - started) / 1000,
    });
    writeFileSync(resolve(root, directory, 'search-evidence.json.gz'), gzipSync(JSON.stringify(result)));
    process.stdout.write(JSON.stringify(value));
} finally {
    scorer.close();
}
