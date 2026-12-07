import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const mode = process.argv[2];
assert(['search', 'refine'].includes(mode));
const directory = resolve('output/gnn-kit-refinement/v1');
const moduleRoot = resolve('algorithms/track_gnn');
const runtimeSHA256 = createHash('sha256').update(readFileSync(resolve(moduleRoot, 'runtime-manifest.json'))).digest('hex');
const cases = read('output/gnn-cache/v1/api-cases.json');
mkdirSync(directory, {recursive: true});
const tasks = cases.flatMap(test => {
    const kit = 'kit-' + String(test.number).padStart(2, '0');
    if (mode === 'refine') return [{name: kit + '-local', test}];
    return [
        {name: kit + '-auto128', test, startModel: 'auto', budget: 128, seed: 20261111},
        {name: kit + '-fixed64', test, startModel: test.number % 2 ? '2.glb' : '4.glb', budget: 64, seed: 20261112}
    ];
});
const results = [];
async function run(task) {
    const folder = resolve(directory, task.name);
    mkdirSync(folder, {recursive: true});
    const done = resolve(folder, 'completed.json');
    if (existsSync(done)) {
        const previous = read(done);
        assert.equal(previous.runtimeSHA256 ?? previous.verifiedRuntimeSHA256, runtimeSHA256);
        results.push(previous);
        console.log(JSON.stringify({task: task.name, cached: true}));
        return;
    }
    const startedAt = new Date().toISOString();
    let input, args, cwd;
    if (mode === 'search') {
        const {arm, ...base} = task.test.input;
        input = {...base, startModel: task.startModel, budget: task.budget, seed: task.seed};
        args = ['--import', './python-runtime.mjs', 'scripts/run-rendered-pose3d-design-v8.mjs'];
        cwd = moduleRoot;
        writeFileSync(resolve(folder, 'input.json'), JSON.stringify(input, null, 2) + '\n');
    } else {
        args = ['scripts/refine_gnn_track.mjs', '--kit=' + task.test.number, '--target=10', '--per-depth=16', '--beam=2', '--output=' + folder];
        cwd = process.cwd();
    }
    console.log(JSON.stringify({task: task.name, startedAt}));
    const child = spawn(process.execPath, args, {cwd, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']});
    const stdout = [], stderr = [];
    child.stdout.on('data', data => stdout.push(data));
    child.stderr.on('data', data => stderr.push(data));
    child.stdin.end(mode === 'search' ? JSON.stringify({input, directory: resolve(folder, 'evidence')}) : undefined);
    const exitCode = await new Promise((accept, reject) => {child.once('error', reject); child.once('close', accept);});
    writeFileSync(resolve(folder, 'stdout.log'), Buffer.concat(stdout));
    writeFileSync(resolve(folder, 'stderr.log'), Buffer.concat(stderr));
    if (exitCode !== 0) throw Error(task.name + ' exited ' + exitCode + '\n' + Buffer.concat(stderr).toString().slice(-2000));
    if (mode === 'search') writeFileSync(resolve(folder, 'design.json'), JSON.stringify(JSON.parse(Buffer.concat(stdout)), null, 2) + '\n');
    const result = {task: task.name, kitNumber: task.test.number, startedAt, finishedAt: new Date().toISOString(), input, runtimeSHA256};
    writeFileSync(done, JSON.stringify(result, null, 2) + '\n');
    results.push(result);
    writeFileSync(resolve(directory, mode + '-progress.json'), JSON.stringify(results, null, 2) + '\n');
    console.log(JSON.stringify({task: task.name, finishedAt: result.finishedAt}));
}
async function worker() {for (;;) {const task = tasks.shift(); if (!task) return; await run(task);}}
await Promise.all([worker(), worker()]);
