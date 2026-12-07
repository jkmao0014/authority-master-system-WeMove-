import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFileSync, writeFileSync, existsSync, openSync, closeSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {TURN_VERSION} from './lib/gnn-local-extension.mjs';

const root = resolve('output/gnn-long-training/v1');
mkdirSync(root, {recursive: true});
const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
async function command(program, args, name, input) {
    console.log(JSON.stringify({stage: name, startedAt: new Date().toISOString()}));
    const log = openSync(resolve(root, name + '.log'), 'a');
    const child = spawn(program, args, {windowsHide: true, stdio: ['pipe', log, log]});
    child.stdin.end(input);
    let code;
    try {code = await new Promise((done, fail) => {child.once('error', fail); child.once('close', done);});}
    finally {closeSync(log);}
    assert.equal(code, 0, name + ' failed. See its log.');
    console.log(JSON.stringify({stage: name, completedAt: new Date().toISOString()}));
}
const cases = read('output/gnn-cache/v1/api-cases.json');
const oldReplayFolder = resolve(root, 'comparison/kit-01-old-replay');
mkdirSync(oldReplayFolder, {recursive: true});
const {arm, ...input} = cases[0].input;
const replay = existsSync(resolve(oldReplayFolder, 'design.json')) ? Promise.resolve() : command(process.execPath,
    ['scripts/design_gnn_model_comparison.mjs'], 'old-model-replay', JSON.stringify({input, directory: oldReplayFolder,
        modelDirectory: resolve('algorithms/track_gnn/ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048')}));
const growthProtocol = {version: TURN_VERSION, primaryExpansionKits: [1, 2, 3, 4],
    priorSimulationInventories: 12, comparisonInventories: 12, totalStock: 16, maximumFunctionalEntities: 15,
    perDepth: 8, beam: 2, note: 'Four fixed inventory configurations receive the corrected turn-extension run. Earlier recorded inputs are preserved and qualified separately.'};
writeFileSync(resolve(root, 'growth-protocol.json'), JSON.stringify(growthProtocol, null, 2) + '\n');
await command(process.execPath, ['scripts/run_gnn_long_growth.mjs', '--kits=1,2,3,4'], 'growth-final');
await replay;
await command(process.execPath, ['scripts/prepare_gnn_long_training.mjs', '--limit=192'], 'qualification-final');
await command(resolve('.venv-gnn/Scripts/python.exe'), ['-X', 'utf8', 'scripts/train_gnn_long_routes.py'], 'training');
await command(process.execPath, ['scripts/compare_gnn_long_models.mjs'], 'model-comparison');
console.log(JSON.stringify({completed: true, finishedAt: new Date().toISOString()}));
