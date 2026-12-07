import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {diagnosticProductionEngine} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {unifiedNumericsEngine} from '../../algorithms/track_gnn/scripts/lib/rendered-unified-numerics-v1.mjs';
import {contactBoreObservation} from '../../algorithms/track_gnn/scripts/lib/rendered-contacted-bore-observer-v2.mjs';
import {physicalMetrics} from '../../algorithms/track_gnn/scripts/lib/rendered-contact-calibration-v3.mjs';
import {goodQuality} from '../../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {sha, PROJECT_ROOT} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const engines = new Map();
async function atFrequency(frequency) {
    assert([1920, 3840, 7680].includes(frequency));
    if (engines.has(frequency)) return engines.get(frequency);
    if (frequency === 3840) {
        const value = await diagnosticProductionEngine(); engines.set(frequency, value); return value;
    }
    const directory = resolve(PROJECT_ROOT, 'assets/vendor/wemove-numerics/v1');
    const original = readFileSync(resolve(directory, 'marble-sim.mjs'), 'utf8');
    let code = original;
    const once = (before, after) => {assert.equal(code.split(before).length, 2, before); code = code.replace(before, after);};
    const text = code.match(/export const PHYSICS_PROFILE = Object\.freeze\((\{[^\n]+\})\);/)[1];
    once(text, JSON.stringify({...JSON.parse(text), time_step_s: 1 / frequency,
        solver_substeps: frequency / 240, solver_frequency_hz: frequency}));
    once("import * as RAPIER from './rapier.mjs';", 'import * as RAPIER from '
        + JSON.stringify(pathToFileURL(resolve(directory, 'rapier.mjs')).href) + ';');
    once('progress = () => {}, observe = () => {}) {', 'progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body}); } elapsed = (step + 1) / 240;');
    const value = {engine: await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64')),
        originalSHA256: sha(original), instrumentedSHA256: sha(code)};
    engines.set(frequency, value); return value;
}

export async function simulateProfileCandidate(entry, frequency = 3840) {
    const variant = await atFrequency(frequency), {plan, scheme} = entry.static;
    const catalog = renderedCatalog(), check = catalog.WTrack.check(scheme), meshes = nativeProbeMeshes(scheme);
    const endpoints = {start: catalog.WTrack.endpoint(scheme, scheme.start),
        finish: catalog.WTrack.endpoint(scheme, scheme.finish), route: check.route, connected: check.connected};
    const trace = [], solverTrace = [], vector = value => [value.x, value.y, value.z];
    let parameters;
    const simulation = await variant.engine.simulate(scheme, meshes, endpoints, () => {}, sample => {
        if (sample.parameters) parameters = sample.parameters;
        const {parameters: ignored, ...frame} = sample; trace.push(frame);
        if (frame.t === 0) solverTrace.push({t: 0, p: frame.p, v: frame.v, w: frame.w});
    }, ({step, substep, body}) => solverTrace.push({t: (step * (frequency / 240) + substep + 1) / frequency,
        p: vector(body.translation()), v: vector(body.linvel()), w: vector(body.angvel())}));
    assert.deepEqual(parameters.gravity, [0, 0, -9.81]);
    assert.equal(parameters.dt, Math.fround(1 / frequency));
    assert.equal(parameters.iterations, 8);
    assert.equal(parameters.allowedError, Math.fround(.00005));
    assert.equal(parameters.predictionDistance, Math.fround(.002));
    assert.deepEqual(simulation.ball, scheme.ball);
    const observation = contactBoreObservation(plan, trace, solverTrace, simulation, frequency);
    const record = {plan, scheme, trace, solverTrace, simulation, parameters, observation,
        stepSHA256: sha(trace.map(frame => JSON.stringify(frame) + '\n').join('')), trainingEligible: false};
    const quality = physicalMetrics({...record, trace: solverTrace});
    const status = observation.status === 'success' && !goodQuality(quality) ? 'numerically-uncertain' : observation.status;
    let productionParity = null;
    if (frequency === 3840) {
        const canonical = await unifiedNumericsEngine(), expected = [];
        const result = await canonical.simulate(scheme, meshes, endpoints, () => {}, sample => {
            const {parameters: ignored, ...frame} = sample; expected.push(frame);
        });
        assert.equal(sha(JSON.stringify(expected)), sha(JSON.stringify(trace)));
        assert.equal(sha(JSON.stringify(result)), sha(JSON.stringify(simulation)));
        productionParity = {passed: true, exactTraceAndSimulation: true};
    }
    return {candidateId: entry.candidateId, frequency, originalSHA256: variant.originalSHA256,
        instrumentedSHA256: variant.instrumentedSHA256, record, quality, productionParity,
        label: {status, reason: status === 'numerically-uncertain' ? 'raw-mesh-or-energy-quality-check' : observation.reason,
            successfulEffectiveMotionTime_s: status === 'success' ? observation.movingReleaseToCapture_s : null}};
}
