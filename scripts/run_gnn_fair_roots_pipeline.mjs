// Search jobs have separate directories and independent Python scorers. Physics
// is intentionally left to one serial coordinator after every design is saved.
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory = resolve('output/gnn-fair-root-search/v1');
const protocol = JSON.parse(readFileSync(resolve(directory, 'protocol.json')));
const files = ['scripts/evaluate_gnn_fair_roots.mjs', 'scripts/lib/gnn-fair-root-search.mjs'];
const pins = Object.fromEntries(files.map(file => [file, sha(readFileSync(file))]));
const pending = protocol.cases.filter(name => {
    const file = resolve(directory, name, 'design.json');
    if (!existsSync(file)) return true;
    assert.deepEqual(JSON.parse(readFileSync(file)).sourcePins, pins);
    return false;
});
const started = Date.now(), completed = [], failures = [];
const adopted = process.env.GNN_FAIR_ADOPT_CASE;
assert(!adopted || pending.includes(adopted));
let cursor = 0;
async function work() {
    while (cursor < pending.length && !failures.length) {
        const name = pending[cursor++], folder = resolve(directory, name);
        mkdirSync(folder, {recursive: true});
        if (name === adopted) {
            console.log(JSON.stringify({phase: 'await-existing-search', case: name}));
            const deadline = Date.now() + 1800000;
            while (!existsSync(resolve(folder, 'design.json'))) {
                assert(Date.now() < deadline, 'Existing search did not finish');
                await new Promise(yes => setTimeout(yes, 1000));
            }
            assert.deepEqual(JSON.parse(readFileSync(resolve(folder, 'design.json'))).sourcePins, pins);
            completed.push(name);
            console.log(JSON.stringify({phase: 'existing-search-saved', case: name}));
            continue;
        }
        console.log(JSON.stringify({phase: 'parallel-search-started', case: name}));
        const child = spawn(process.execPath, ['scripts/evaluate_gnn_fair_roots.mjs', '--worker-case=' + name],
            {windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
        const out = [], err = [];
        child.stdout.on('data', data => {out.push(data); process.stdout.write(data);});
        child.stderr.on('data', data => {err.push(data); writeFileSync(resolve(folder, 'progress.log'), Buffer.concat(err));});
        const code = await new Promise((yes, no) => {child.once('error', no); child.once('close', yes);});
        writeFileSync(resolve(folder, 'pipeline-stdout.log'), Buffer.concat(out));
        if (code !== 0) {failures.push({case: name, code, error: Buffer.concat(err).toString()}); break;}
        assert.deepEqual(JSON.parse(readFileSync(resolve(folder, 'design.json'))).sourcePins, pins);
        completed.push(name);
        writeFileSync(resolve(directory, 'pipeline.json'), JSON.stringify({searchConcurrency: 2,
            physicsConcurrency: 1, reusedDesigns: protocol.cases.length - pending.length,
            completed, failures, elapsed_s: (Date.now() - started) / 1000}, null, 2) + '\n');
        console.log(JSON.stringify({phase: 'parallel-search-complete', case: name, completed: completed.length, total: pending.length}));
    }
}
await Promise.all([work(), work()]);
assert.equal(failures.length, 0, JSON.stringify(failures));
console.log(JSON.stringify({phase: 'all-searches-saved-starting-serial-physics'}));
const child = spawn(process.execPath, ['scripts/evaluate_gnn_fair_roots.mjs'], {windowsHide: true, stdio: 'inherit'});
const code = await new Promise((yes, no) => {child.once('error', no); child.once('close', yes);});
assert.equal(code, 0);
console.log(JSON.stringify({phase: 'all-cases-complete', elapsed_s: (Date.now() - started) / 1000}));
