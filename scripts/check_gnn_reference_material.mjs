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

const directory = resolve('output/gnn-two-layer-reference/material');
mkdirSync(resolve(directory, 'records'), {recursive: true});
const sourceFile = 'output/gnn-multilevel-reuse/v3/diagnostic-prefix/default.json.gz';
const parent = JSON.parse(gunzipSync(readFileSync(sourceFile))).entry;
const {plan} = parent.static;
const engineDirectory = resolve('algorithms/track_gnn/assets/vendor/wemove-numerics/v1');
const original = readFileSync(resolve(engineDirectory, 'marble-sim.mjs'), 'utf8');
const profiles = [
    {id: 'speed-095', speed: .95, friction: .2, restitution: .05},
    {id: 'speed-100', speed: 1, friction: .2, restitution: .05},
    {id: 'lower-friction', speed: .85, friction: .1, restitution: .05},
    {id: 'low-friction', speed: .85, friction: .05, restitution: .05},
    {id: 'zero-rebound', speed: .85, friction: .2, restitution: 0},
    {id: 'zero-rebound-grip', speed: .85, friction: .4, restitution: 0},
    {id: 'speed-100-zero-rebound', speed: 1, friction: .2, restitution: 0},
    {id: 'grip-060', speed: .85, friction: .6, restitution: .05},
    {id: 'grip-100', speed: .85, friction: 1, restitution: .05},
    {id: 'speed-100-grip-060', speed: 1, friction: .6, restitution: .1},
    {id: 'speed-100-grip-080', speed: 1, friction: .8, restitution: .1},
    {id: 'speed-100-grip-100', speed: 1, friction: 1, restitution: .1},
    {id: 'speed-100-grip-040-rebound-020', speed: 1, friction: .4, restitution: .2},
    {id: 'speed-100-grip-060-rebound-020', speed: 1, friction: .6, restitution: .2}
];
const write = (file, value) => writeFileSync(resolve(directory, file), JSON.stringify(value, null, 2) + '\n');
const protocol = {kind: 'offline-ball-parameter-controls', candidateId: parent.candidateId,
    sourceFile, sourceSHA256: sha(readFileSync(sourceFile)), scriptSHA256: sha(readFileSync(new URL(import.meta.url))),
    physicsSHA256: sha(original), profiles, gravity: [0, 0, -9.81], frequencies: [1920, 3840, 7680],
    maximumRelativeTimeSpread: .05, activeDeploymentChanged: false, trainingEligible: false};
write('protocol.json', protocol);
const catalog = renderedCatalog(), engines = new Map();
const vector = value => [value.x, value.y, value.z];
async function engineAt(frequency) {
    if (engines.has(frequency)) return engines.get(frequency);
    let code = original;
    const once = (before, after) => {
        assert.equal(code.split(before).length, 2, before); code = code.replace(before, after);
    };
    const text = code.match(/export const PHYSICS_PROFILE = Object\.freeze\((\{[^\n]+\})\);/)[1];
    once(text, JSON.stringify({...JSON.parse(text), time_step_s: 1 / frequency,
        solver_substeps: frequency / 240, solver_frequency_hz: frequency}));
    once("import * as RAPIER from './rapier.mjs';", 'import * as RAPIER from '
        + JSON.stringify(pathToFileURL(resolve(engineDirectory, 'rapier.mjs')).href) + ';');
    once('progress = () => {}, observe = () => {}) {',
        'progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body}); } elapsed = (step + 1) / 240;');
    const value = {engine: await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64')), codeSHA256: sha(code)};
    engines.set(frequency, value); return value;
}

async function measure(profile, frequency) {
    const file = resolve(directory, 'records', profile.id + '-' + frequency + '.json.gz');
    if (existsSync(file)) return JSON.parse(gunzipSync(readFileSync(file)));
    const scheme = structuredClone(parent.static.scheme);
    scheme.ball = {radius_m: .008, initial_speed_mps: profile.speed,
        friction: profile.friction, restitution: profile.restitution};
    const checked = catalog.WTrack.check(scheme);
    const endpoints = {start: catalog.WTrack.endpoint(scheme, scheme.start),
        finish: catalog.WTrack.endpoint(scheme, scheme.finish), route: checked.route, connected: checked.connected};
    const {engine, codeSHA256} = await engineAt(frequency), trace = [], solverTrace = [];
    let parameters;
    const simulation = await engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, sample => {
        if (sample.parameters) parameters = sample.parameters;
        const {parameters: ignored, ...frame} = sample; trace.push(frame);
        if (frame.t === 0) solverTrace.push({t: 0, p: frame.p, v: frame.v, w: frame.w});
    }, ({step, substep, body}) => solverTrace.push({t: (step * (frequency / 240) + substep + 1) / frequency,
        p: vector(body.translation()), v: vector(body.linvel()), w: vector(body.angvel())}));
    assert.deepEqual(parameters.gravity, [0, 0, -9.81]);
    assert.equal(parameters.iterations, 8);
    assert.equal(parameters.allowedError, Math.fround(.00005));
    assert.equal(parameters.predictionDistance, Math.fround(.002));
    assert.deepEqual(simulation.ball, scheme.ball);
    const observation = contactBoreObservation(plan, trace, solverTrace, simulation, frequency);
    const record = {plan, scheme, simulation, parameters, observation, trace, solverTrace, trainingEligible: false};
    const quality = physicalMetrics({...record, trace: solverTrace});
    const status = observation.status === 'success' && !goodQuality(quality) ? 'numerically-uncertain' : observation.status;
    let productionParity = null;
    if (frequency === 3840) {
        const canonical = await import(pathToFileURL(resolve(engineDirectory, 'marble-sim.mjs')).href);
        const expected = [];
        const result = await canonical.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, sample => {
            const {parameters: ignored, ...frame} = sample; expected.push(frame);
        });
        assert.equal(sha(JSON.stringify(trace)), sha(JSON.stringify(expected)));
        assert.equal(sha(JSON.stringify(simulation)), sha(JSON.stringify(result)));
        productionParity = {passed: true, exactTraceAndSimulation: true};
    }
    const value = {profile, frequency, originalSHA256: sha(original), codeSHA256, record, quality, productionParity,
        label: {status, reason: status === 'numerically-uncertain' ? 'raw-mesh-or-energy-quality-check' : observation.reason,
            successfulEffectiveMotionTime_s: status === 'success' ? observation.movingReleaseToCapture_s : null}};
    writeFileSync(file, gzipSync(JSON.stringify(value))); return value;
}

const rows = [];
for (const profile of profiles) {
    const measurements = [];
    for (const frequency of [3840, 1920, 7680]) {
        const value = await measure(profile, frequency);
        assert.equal(value.originalSHA256, protocol.physicsSHA256);
        assert.deepEqual(value.profile, profile);
        measurements.push({frequency, label: value.label, quality: value.quality, productionParity: value.productionParity});
        console.log(JSON.stringify({profile, frequency, label: value.label}));
        if (value.label.status !== 'success') break;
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
