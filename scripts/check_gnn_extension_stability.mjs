import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';

const directory = resolve('output/gnn-local-extension/v1');
const results = JSON.parse(readFileSync(resolve(directory, 'results.json')));
const frequencies = [1920, 3840, 7680], relativeSpreadLimit = .05;
mkdirSync(resolve(directory, 'step-checks'), {recursive: true});
installExactQueryCache();
const rows = [], selected = [];
const passed = results.rows.filter(row => row.label.status === 'success');
for (const count of [...new Set(passed.map(row => row.functionalEntities))].sort((a, b) => a - b)) {
    const candidates = passed.filter(row => row.functionalEntities === count).sort((a, b) =>
        b.label.successfulEffectiveMotionTime_s - a.label.successfulEffectiveMotionTime_s || a.candidateId.localeCompare(b.candidateId));
    for (const candidate of candidates) {
        const original = JSON.parse(gunzipSync(readFileSync(resolve(directory, 'records', candidate.candidateId + '.json.gz'))));
        const measurements = [];
        for (const frequency of frequencies) {
            const file = resolve(directory, 'step-checks', candidate.candidateId + '-' + frequency + '.json.gz');
            let value;
            if (existsSync(file)) value = JSON.parse(gunzipSync(readFileSync(file)));
            else {
                value = await checkExtensionAtFrequency(original.entry, frequency);
                writeFileSync(file, gzipSync(JSON.stringify(value)), {flag: 'wx'});
            }
            assert.equal(value.originalSHA256, results.physicsSHA256);
            if (frequency === 3840) assert.equal(value.record.stepSHA256, original.record.stepSHA256);
            measurements.push({frequency, label: value.label, quality: value.quality});
        }
        const allPassed = measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const relativeSpread = allPassed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
        const stable = allPassed && relativeSpread <= relativeSpreadLimit;
        const row = {candidateId: candidate.candidateId, functionalEntities: count,
            timeAt3840_s: candidate.label.successfulEffectiveMotionTime_s,
            allPassed, relativeSpread, stable, measurements};
        rows.push(row);
        if (stable) selected.push(row);
        writeFileSync(resolve(directory, 'stability.json'), JSON.stringify({frequencies, relativeSpreadLimit,
            qualification: 'Three solver frequencies with fixed material settings and native mesh order. Selected by development experiments.',
            sixSettingQualified: false, rows, selected}, null, 2) + '\n');
        console.log(JSON.stringify({count, candidateId: candidate.candidateId, times, relativeSpread, stable}));
        if (stable) break;
    }
}
