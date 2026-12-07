import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {pose3dModel as originalModel} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v8.mjs';
import {pose3dModel as allActionsModel} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v12.mjs';

const folder = resolve('output/gnn-all-actions/v1');
const root = resolve('algorithms/track_gnn');
const read = file => JSON.parse(readFileSync(file));
const protocol = read(resolve(folder, 'protocol.json'));
for (const [file, hash] of Object.entries(protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
for (const [file, hash] of Object.entries(protocol.modelPins)) assert.equal(sha(readFileSync(resolve(protocol.modelDirectory, file))), hash);
const metadata = read(resolve(root, 'metadata.json'));
metadata.arms = [...new Set([...metadata.arms, 'stepwise-all-actions'])];
metadata.rendered = {...metadata.rendered, ...originalModel()};
metadata.renderedAllActions = allActionsModel();
writeFileSync(resolve(root, 'metadata.json'), JSON.stringify(metadata, null, 2) + '\n');
const manifestFile = resolve(root, 'runtime-manifest.json'), manifest = read(manifestFile);
const files = ['metadata.json', 'service.mjs', 'result-cache.mjs',
    'scripts/lib/rendered-resumable-pose3d-search-v1.mjs', 'scripts/lib/rendered-pose3d-web-search-v8.mjs',
    'scripts/lib/rendered-pose3d-live-v8.mjs', 'scripts/lib/rendered-pose3d-web-search-v12.mjs',
    'scripts/lib/rendered-pose3d-model-v12.mjs', 'scripts/lib/rendered-pose3d-live-v12.mjs',
    'scripts/lib/platform-web-v14.mjs', 'scripts/lib/platform-web-v15.mjs',
    'scripts/run-rendered-pose3d-design-v12.mjs', 'scripts/run-rendered-pose3d-compare-v8.mjs'];
const changes = [];
for (const file of files) {
    const bytes = readFileSync(resolve(root, file)), previous = manifest.entries[file];
    const pin = {sha256: sha(bytes), bytes: bytes.length, upstreamSHA256: previous?.upstreamSHA256 ?? null};
    manifest.entries[file] = pin;
    changes.push({file, previous: previous?.sha256 ?? null, current: pin.sha256});
}
assert.equal(manifest.modelId, originalModel().modelId);
writeFileSync(manifestFile, JSON.stringify(manifest, null, 2) + '\n');
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(sha(readFileSync(resolve(root, file))), pin.sha256);
const deployment = {installed: true, defaultModelId: manifest.modelId,
    availableAllActionsModelId: allActionsModel().modelId, arm: 'stepwise-all-actions',
    filesVerified: Object.keys(manifest.entries).length, manifestSHA256: sha(readFileSync(manifestFile)),
    changes, physicsPins: protocol.physicsPins, weightsRetrained: false,
    decision: 'Expose all-action enumeration as a selectable comparison using the current GNN weights. Early controlled results regressed, so it requires physical comparison before promotion.'};
writeFileSync(resolve(folder, 'deployment.json'), JSON.stringify(deployment, null, 2) + '\n');
console.log(JSON.stringify({installed: true, filesVerified: deployment.filesVerified, arm: deployment.arm}));
