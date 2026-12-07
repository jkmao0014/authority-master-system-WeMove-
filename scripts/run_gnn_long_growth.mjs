import {spawn} from 'node:child_process';
import {mkdirSync, openSync, closeSync, readFileSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {TURN_VERSION} from './lib/gnn-local-extension.mjs';
import assert from 'node:assert/strict';
const selection = process.argv.find(value => value.startsWith('--kits='))?.slice(7);
const tasks = selection ? selection.split(',').map(Number) : Array.from({length: 12}, (_, i) => i + 1);
assert(tasks.length && new Set(tasks).size === tasks.length && tasks.every(number => Number.isInteger(number) && number >= 1 && number <= 12));
mkdirSync('output/gnn-long-training/v1', {recursive: true});
async function worker() {
    for (;;) {
        const number = tasks.shift();
        if (!number) return;
        const prefix = 'kit-' + String(number).padStart(2, '0');
        const resultFile = resolve('output/gnn-long-training/v1', prefix, 'results.json');
        if (existsSync(resultFile)) {
            const previous = JSON.parse(readFileSync(resultFile));
            if (previous.completed && previous.version === TURN_VERSION) continue;
        }
        const log = openSync(resolve('output/gnn-long-training/v1', prefix + '.log'), 'a');
        const child = spawn(process.execPath, ['scripts/grow_gnn_training_data.mjs', '--kit=' + number],
            {windowsHide: true, stdio: ['ignore', log, log]});
        let code;
        try {code = await new Promise((done, fail) => {child.once('error', fail); child.once('close', done);});}
        finally {closeSync(log);}
        if (code !== 0) throw Error(prefix + ' exited ' + code);
        console.log(JSON.stringify({kit: number, completed: true}));
    }
}
await Promise.all([worker(), worker()]);
