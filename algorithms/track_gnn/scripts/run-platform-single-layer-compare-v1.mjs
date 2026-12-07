import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { loadWebRound } from './lib/platform-web-v3.mjs';
import { MODEL_ID, singleLayerPhysicalRow, singleLayerComparison } from './lib/platform-single-layer-v1.mjs';
import { PROJECT_ROOT as root } from './lib/platform-simulation.mjs';
import { installExactQueryCache } from './lib/rendered-exact-query-cache-v1.mjs';
import { simulatePose3dCandidate } from './lib/rendered-pose3d-live-physics-v1.mjs';
import { clockCheck, qualifyClocks } from './lib/single-layer-clock-check.mjs';

let text = '';
for await (const chunk of process.stdin) text += chunk;
const { searchId } = JSON.parse(text);
const round = loadWebRound(searchId);
assert.equal(round.modelId, MODEL_ID);
assert(round.entries.length <= 6);
installExactQueryCache();
const id = randomUUID();
const directory = resolve(root, 'output/platform-web/v16/comparisons', searchId, id);
mkdirSync(directory, { recursive: true });
const rows = [], records = new Map();
for (const entry of round.entries) {
    let result;
    try {
        result = await simulatePose3dCandidate(entry);
        assert.equal(result.record.environmentHash, round.environmentHash);
        if (result.label.status === 'success') {
            const probes = [];
            for (const frequency of [1920, 7680]) probes.push(await clockCheck(entry, frequency));
            result.qualification = qualifyClocks(result, probes);
            result.probes = probes;
        }
        records.set(entry.candidateId, result.record);
    } catch (error) {
        result = { error: error.stack, label: { status: 'execution-error',
            reason: error.message, timeRegressionMask: false, successfulEffectiveMotionTime_s: null } };
    }
    writeFileSync(resolve(directory, entry.candidateId + '.json.gz'), gzipSync(JSON.stringify(result)));
    rows.push(singleLayerPhysicalRow(entry, result));
}
const comparison = singleLayerComparison(round, id, rows, records);
writeFileSync(resolve(directory, 'comparison.json'), JSON.stringify(comparison, null, 2));
process.stdout.write(JSON.stringify(comparison));
