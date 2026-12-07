import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {gzipSync, gunzipSync} from 'node:zlib';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {contactBoreObservation} from '../algorithms/track_gnn/scripts/lib/rendered-contacted-bore-observer-v2.mjs';
import {physicalMetrics} from '../algorithms/track_gnn/scripts/lib/rendered-contact-calibration-v3.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-two-layer-reference/contact');
mkdirSync(resolve(directory, 'records'), {recursive: true});
const engineDirectory = resolve('algorithms/track_gnn/assets/vendor/wemove-numerics/v1');
const original = readFileSync(resolve(engineDirectory, 'marble-sim.mjs'), 'utf8');
const source = JSON.parse(gunzipSync(readFileSync('output/gnn-multilevel-reuse/v3/diagnostic-prefix/default.json.gz')));
const {plan, scheme} = source.entry.static;
const profiles = [
    {id: 'precision-16', iterations: 16, allowedError: .000005, contactFrequency: 300, prediction: .002},
    {id: 'precision-24', iterations: 24, allowedError: .000001, contactFrequency: 300, prediction: .002},
    {id: 'contact-150', iterations: 16, allowedError: .000005, contactFrequency: 150, prediction: .0002},
    {id: 'contact-100', iterations: 16, allowedError: .000005, contactFrequency: 100, prediction: .0001},
    {id: 'contact-60', iterations: 24, allowedError: .000001, contactFrequency: 60, prediction: .0001}
];
const write = (file, value) => writeFileSync(resolve(directory, file), JSON.stringify(value, null, 2) + '\n');
const protocol = {kind: 'offline-numerical-contact-control', candidateId: source.entry.candidateId,
    physicsSHA256: sha(original), scriptSHA256: sha(readFileSync(new URL(import.meta.url))), profiles,
    ball: scheme.ball, gravity: [0, 0, -9.81], frequencies: [1920, 3840, 7680],
    maximumRelativeTimeSpread: .05, activeDeploymentChanged: false, trainingEligible: false};
write('protocol.json', protocol);
const catalog = renderedCatalog(), checked = catalog.WTrack.check(scheme);
const endpoints = {start: catalog.WTrack.endpoint(scheme, scheme.start),
    finish: catalog.WTrack.endpoint(scheme, scheme.finish), route: checked.route, connected: checked.connected};
const vector = value => [value.x, value.y, value.z];

async function run(profile, frequency) {
    const file = resolve(directory, 'records', profile.id + '-' + frequency + '.json.gz');
    if (existsSync(file)) return JSON.parse(gunzipSync(readFileSync(file)));
    let code = original;
    const once = (before, after) => {
        assert.equal(code.split(before).length, 2, before);
        code = code.replace(before, after);
    };
    const profileText = code.match(/export const PHYSICS_PROFILE = Object\.freeze\((\{[^\n]+\})\);/)[1];
    const engineProfile = {...JSON.parse(profileText), id: 'offline-contact-' + profile.id,
        time_step_s: 1 / frequency, solver_substeps: frequency / 240, solver_frequency_hz: frequency,
        solver_iterations: profile.iterations, allowed_linear_error_m: profile.allowedError,
        contact_frequency: profile.contactFrequency, prediction_distance_m: profile.prediction};
    once(profileText, JSON.stringify(engineProfile));
    once('world.integrationParameters.numSolverIterations = 8;',
        'world.integrationParameters.numSolverIterations = ' + profile.iterations + ';');
    once('world.integrationParameters.normalizedAllowedLinearError = 0.00005;',
        'world.integrationParameters.normalizedAllowedLinearError = ' + profile.allowedError + ';');
    once("import * as RAPIER from './rapier.mjs';",
        'import * as RAPIER from ' + JSON.stringify(pathToFileURL(resolve(engineDirectory, 'rapier.mjs')).href) + ';');
    once('progress = () => {}, observe = () => {}) {',
        'progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body}); } elapsed = (step + 1) / 240;');
    const engine = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
    const trace = [], solverTrace = [];
    let parameters;
    const simulation = await engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, sample => {
        if (sample.parameters) parameters = sample.parameters;
        const {parameters: ignored, ...frame} = sample;
        trace.push(frame);
        if (frame.t === 0) solverTrace.push({t: 0, p: frame.p, v: frame.v, w: frame.w});
    }, ({step, substep, body}) => solverTrace.push({t: (step * (frequency / 240) + substep + 1) / frequency,
        p: vector(body.translation()), v: vector(body.linvel()), w: vector(body.angvel())}));
    assert.deepEqual(parameters.gravity, [0, 0, -9.81]);
    assert.equal(parameters.dt, Math.fround(1 / frequency));
    assert.equal(parameters.iterations, profile.iterations);
    assert.equal(parameters.allowedError, Math.fround(profile.allowedError));
    assert.equal(parameters.predictionDistance, Math.fround(profile.prediction));
    assert.deepEqual(simulation.ball, protocol.ball);
    const observation = contactBoreObservation(plan, trace, solverTrace, simulation, frequency);
    const record = {plan, scheme, simulation, parameters, trace, solverTrace, observation, trainingEligible: false};
    const quality = physicalMetrics({...record, trace: solverTrace});
    const status = observation.status === 'success' && !goodQuality(quality) ? 'numerically-uncertain' : observation.status;
    const value = {profile, frequency, originalSHA256: sha(original), codeSHA256: sha(code), record, quality,
        label: {status, reason: status === 'numerically-uncertain' ? 'raw-mesh-or-energy-quality-check' : observation.reason,
            successfulEffectiveMotionTime_s: status === 'success' ? observation.movingReleaseToCapture_s : null}};
    writeFileSync(file, gzipSync(JSON.stringify(value)));
    return value;
}

const rows = [];
for (const profile of profiles) {
    const measurements = [];
    for (const frequency of [3840, 1920, 7680]) {
        const measured = await run(profile, frequency);
        assert.equal(measured.originalSHA256, protocol.physicsSHA256);
        measurements.push({frequency, label: measured.label, quality: measured.quality,
            termination: measured.record.simulation.termination});
        console.log(JSON.stringify({profile: profile.id, frequency, label: measured.label}));
        if (measured.label.status !== 'success') break;
    }
    const allPassed = measurements.length === 3 && measurements.every(value => value.label.status === 'success');
    const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
    const spread = allPassed ? (Math.max(...times) - Math.min(...times))
        / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
    rows.push({profile, measurements, passed: allPassed && spread <= .05, spread});
    write('report.json', {completed: false, protocol, rows});
}
assert.equal(sha(readFileSync(resolve(engineDirectory, 'marble-sim.mjs'))), protocol.physicsSHA256);
write('report.json', {completed: true, protocol, rows});
