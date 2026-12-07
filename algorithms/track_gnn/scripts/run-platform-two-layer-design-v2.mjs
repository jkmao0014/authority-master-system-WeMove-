import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {boundaryScorer} from './lib/rendered-pose3d-boundary-scorer-v1.mjs';
import {installBoundedPlanningCache} from './lib/bounded-planning-cache.mjs';
import {twoLayerDesignView, twoLayerInput, MODEL_DIRECTORY, CHECKPOINT_SHA256} from './lib/platform-two-layer-v2.mjs';
import {searchTwoLayer} from './lib/platform-two-layer-search-v2.mjs';
import {createHandoffScreen} from './lib/platform-two-layer-handoff-v1.mjs';
import {PROJECT_ROOT as root, sha} from './lib/platform-simulation.mjs';

let text = '';
for await (const chunk of process.stdin) text += chunk;
const {input, directory} = JSON.parse(text);
const checked = twoLayerInput(input);
assert.equal(sha(readFileSync(resolve(MODEL_DIRECTORY, 'model.pt'))), CHECKPOINT_SHA256, '二层 GNN 权重校验失败');
installBoundedPlanningCache();
const started = performance.now();
const handoff = createHandoffScreen();
const scorer = await boundaryScorer({modelDirectory: MODEL_DIRECTORY, entryScript: 'ml/serve_rendered_two_layer_v2.py'});
try {
    const result = await searchTwoLayer(checked, scorer.score, event =>
        process.stderr.write(JSON.stringify(event) + '\n'), handoff.screen);
    result.diagnostics.handoff = handoff.diagnostics();
    const value = twoLayerDesignView(checked, result.entries, {
        ...result.diagnostics, elapsed_s: (performance.now() - started) / 1000,
    });
    writeFileSync(resolve(root, directory, 'search-evidence.json.gz'), gzipSync(JSON.stringify(result)));
    process.stdout.write(JSON.stringify(value));
} finally {
    scorer.close();
}
