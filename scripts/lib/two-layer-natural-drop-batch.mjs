import assert from 'node:assert/strict';
import {Worker} from 'node:worker_threads';

export async function simulateDropBatch(entries, clocks, engineHash, title, onResult) {
    if (!entries.length) return;
    const workers = Array.from({length: Math.min(entries.length, 6)}, () =>
        new Worker(new URL('./two-layer-natural-drop-physics-worker.mjs', import.meta.url)));
    let cursor = 0, done = 0, passed = 0;
    try {
        await Promise.all(workers.map(worker => new Promise((resolveWorker, rejectWorker) => {
            const next = () => {
                const entry = entries[cursor++];
                if (!entry) { resolveWorker(); return; }
                worker.once('message', answer => {
                    if (answer.error) { rejectWorker(Error(answer.error)); return; }
                    try {
                        assert.equal(answer.results.length, clocks.length);
                        onResult(entry, answer.results);
                        done++;
                        if (answer.results.every(result => result.passed)) passed++;
                        if (done % 12 === 0 || done === entries.length) {
                            console.log(title + ' ' + done + '/' + entries.length + '；通过 ' + passed);
                        }
                        next();
                    } catch (error) { rejectWorker(error); }
                });
                worker.postMessage({candidate: entry.candidate, clocks, engineHash});
            };
            worker.on('error', rejectWorker);
            next();
        })));
    } finally {
        await Promise.all(workers.map(worker => worker.terminate()));
    }
}
