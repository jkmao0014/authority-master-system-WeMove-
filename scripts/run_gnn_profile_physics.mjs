import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {simulateProfileCandidate} from './lib/gnn-profile-physics.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const entryFile = resolve(process.argv[2]), directory = resolve(process.argv[3]);
const entry = JSON.parse(readFileSync(entryFile));
assert.deepEqual(entry.static.scheme.ball, {radius_m: .008, initial_speed_mps: .85, friction: 1, restitution: .05});
const physicsSHA256 = sha(readFileSync('packages/marble-physics/simulate.mjs'));
const staticSHA256 = sha(stable(entry.static)), key = sha(staticSHA256 + physicsSHA256);
mkdirSync(resolve(directory, 'records'), {recursive: true});
mkdirSync(resolve(directory, 'results'), {recursive: true});
const measurements = [];
for (const frequency of [3840, 1920, 7680]) {
    const file = resolve(directory, 'records', key + '-' + frequency + '.json.gz');
    let value;
    if (existsSync(file)) value = JSON.parse(gunzipSync(readFileSync(file)));
    else {
        value = await simulateProfileCandidate(entry, frequency);
        const temporary = file + '.' + process.pid + '.tmp';
        writeFileSync(temporary, gzipSync(JSON.stringify(value))); renameSync(temporary, file);
    }
    assert.equal(value.originalSHA256, physicsSHA256);
    assert.equal(sha(stable({geometryFamily: entry.static.geometryFamily, plan: value.record.plan,
        scheme: value.record.scheme})), staticSHA256);
    measurements.push({frequency, label: value.label, quality: value.quality, productionParity: value.productionParity,
        file, sha256: sha(readFileSync(file))});
    if (value.label.status !== 'success') break;
}
const allPassed = measurements.length === 3 && measurements.every(row => row.label.status === 'success');
const times = measurements.map(row => row.label.successfulEffectiveMotionTime_s);
const spread = allPassed ? (Math.max(...times) - Math.min(...times))
    / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
const result = {candidateId: entry.candidateId, staticSHA256, physicsSHA256, entryFile,
    label: measurements[0].label, measurements, allPassed, spread, stable: allPassed && spread <= .05};
const file = resolve(directory, 'results', entry.candidateId + '.json');
const temporary = file + '.' + process.pid + '.tmp';
writeFileSync(temporary, JSON.stringify(result, null, 2) + '\n'); renameSync(temporary, file);
console.log(JSON.stringify({candidateId: entry.candidateId, status: result.label.status, stable: result.stable,
    time: result.label.successfulEffectiveMotionTime_s, spread}));
