import assert from 'node:assert/strict';
import {parentPort} from 'node:worker_threads';
import {measureNaturalDrop} from '../../algorithms/track_gnn/scripts/lib/two-layer-natural-drop-physics.mjs';
import {clockEngine} from './single-layer-clock-check.mjs';

async function measure({candidate, clocks, engineHash}) {
    const results = [];
    for (const frequency of clocks) {
        const {canonical, originalSHA256} = await clockEngine(frequency);
        assert.equal(originalSHA256, engineHash);
        results.push({frequency, ...await measureNaturalDrop(candidate, canonical)});
    }
    return results;
}

parentPort.on('message', async job => {
    try {
        parentPort.postMessage({results: await measure(job)});
    } catch (error) {
        parentPort.postMessage({error: error.message});
    }
});
