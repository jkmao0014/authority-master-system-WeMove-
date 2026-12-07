import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {contactBoreObservation} from '../../algorithms/track_gnn/scripts/lib/rendered-contacted-bore-observer-v2.mjs';
import {physicalMetrics} from '../../algorithms/track_gnn/scripts/lib/rendered-contact-calibration-v3.mjs';
import {goodQuality} from '../../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {PROJECT_ROOT, sha} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const engines = new Map();
async function engineAtFrequency(frequency) {
    assert([1920, 3840, 7680].includes(frequency));
    if (engines.has(frequency)) return engines.get(frequency);
    const directory = resolve(PROJECT_ROOT, 'assets/vendor/wemove-numerics/v1');
    const original = readFileSync(resolve(directory, 'marble-sim.mjs'), 'utf8');
    const profileText = original.match(/export const PHYSICS_PROFILE = Object\.freeze\((\{[^\n]+\})\);/)[1];
    const originalProfile = JSON.parse(profileText);
    const profile = {...originalProfile, time_step_s: 1 / frequency,
        solver_substeps: frequency / 240, solver_frequency_hz: frequency};
    let code = original;
    function once(before, after) {
        assert.equal(code.split(before).length, 2, before);
        code = code.replace(before, after);
    }
    once(profileText, JSON.stringify(profile));
    once("import * as RAPIER from './rapier.mjs';",
        'import * as RAPIER from ' + JSON.stringify(pathToFileURL(resolve(directory, 'rapier.mjs')).href) + ';');
    once('progress = () => {}, observe = () => {}) {',
        'progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body}); } elapsed = (step + 1) / 240;');
    const value = {engine: await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64')),
        frequency, originalSHA256: sha(original), variantSHA256: sha(code), profile};
    engines.set(frequency, value);
    return value;
}

export async function checkExtensionAtFrequency(entry, frequency) {
    const variant = await engineAtFrequency(frequency), catalog = renderedCatalog();
    const {scheme, plan} = entry.static, check = catalog.WTrack.check(scheme);
    const endpoints = {start: catalog.WTrack.endpoint(scheme, scheme.start),
        finish: catalog.WTrack.endpoint(scheme, scheme.finish), route: check.route, connected: check.connected};
    const trace = [], solverTrace = [], digest = createHash('sha256');
    let parameters;
    const simulation = await variant.engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, sample => {
        if (sample.parameters) parameters = sample.parameters;
        const {parameters: ignored, ...frame} = sample;
        trace.push(frame);
        digest.update(JSON.stringify(frame) + '\n');
        if (frame.t === 0) solverTrace.push({t: 0, p: frame.p, v: frame.v, w: frame.w});
    }, ({step, substep, body}) => {
        const vector = value => [value.x, value.y, value.z];
        solverTrace.push({t: (step * variant.profile.solver_substeps + substep + 1) / frequency,
            p: vector(body.translation()), v: vector(body.linvel()), w: vector(body.angvel())});
    });
    assert.deepEqual(parameters.gravity, [0, 0, -9.81]);
    assert.equal(parameters.dt, Math.fround(1 / frequency));
    assert.equal(parameters.iterations, 8);
    assert.equal(parameters.predictionDistance, Math.fround(.002));
    assert.deepEqual(scheme.ball, {radius_m: .008, initial_speed_mps: .85, friction: .2, restitution: .05});
    const observation = contactBoreObservation(plan, trace, solverTrace, simulation, frequency);
    const record = {plan, scheme, trace, solverTrace, simulation, parameters, observation,
        stepSHA256: digest.digest('hex'), trainingEligible: false};
    const quality = physicalMetrics({...record, trace: solverTrace});
    const status = observation.status === 'success' && !goodQuality(quality) ? 'numerically-uncertain' : observation.status;
    return {candidateId: entry.candidateId, frequency, originalSHA256: variant.originalSHA256,
        variantSHA256: variant.variantSHA256, record, quality, label: {status,
            reason: status === 'numerically-uncertain' ? 'raw-mesh-or-energy-quality-check' : observation.reason,
            successfulEffectiveMotionTime_s: status === 'success' ? observation.movingReleaseToCapture_s : null}};
}
