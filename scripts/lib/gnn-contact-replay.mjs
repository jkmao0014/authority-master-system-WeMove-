import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {contactBoreObservation} from '../../algorithms/track_gnn/scripts/lib/rendered-contacted-bore-observer-v2.mjs';
import {worldPort} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha, PROJECT_ROOT} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const engines = new Map();
const vector = value => [value.x, value.y, value.z];
async function engineAt(frequency, restSeconds = .5) {
    assert([1920, 3840, 7680].includes(frequency));
    assert([.5, 5].includes(restSeconds));
    const key = frequency + ':' + restSeconds;
    if (engines.has(key)) return engines.get(key);
    const directory = resolve(PROJECT_ROOT, 'assets/vendor/wemove-numerics/v1');
    const original = readFileSync(resolve(directory, 'marble-sim.mjs'), 'utf8');
    let code = original;
    const once = (before, after) => {assert.equal(code.split(before).length, 2, before); code = code.replace(before, after);};
    const text = code.match(/export const PHYSICS_PROFILE = Object\.freeze\((\{[^\n]+\})\);/)[1];
    once(text, JSON.stringify({...JSON.parse(text), time_step_s: 1 / frequency,
        solver_substeps: frequency / 240, solver_frequency_hz: frequency}));
    if (restSeconds !== .5) once('rest_s:0.50', 'rest_s:' + restSeconds);
    once("import * as RAPIER from './rapier.mjs';", 'import * as RAPIER from '
        + JSON.stringify(pathToFileURL(resolve(directory, 'rapier.mjs')).href) + ';');
    once('progress = () => {}, observe = () => {}) {', 'progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body,world,sphere,ids}); } elapsed = (step + 1) / 240;');
    const value = {engine: await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64')),
        originalSHA256: sha(original), diagnosticSHA256: sha(code)};
    engines.set(key, value); return value;
}

function manifoldsAt(state, plan) {
    const rows = [];
    state.world.contactPairsWith(state.sphere, other => state.world.contactPair(state.sphere, other, (manifold, flipped) => {
        const impulses = Array.from({length: manifold.numContacts()}, (_, index) => manifold.contactImpulse(index));
        assert(impulses.every(Number.isFinite));
        if (!manifold.numSolverContacts() && !impulses.some(value => value > 0)) return;
        const id = state.ids.get(other.handle);
        rows.push({id, model: plan.entities.find(body => body.id === id)?.model ?? id,
            triangle: flipped ? manifold.subshape1() : manifold.subshape2(),
            normalFromSurface: vector(manifold.normal()).map(value => flipped ? value : -value),
            normalImpulse_Ns: impulses.reduce((sum, value) => sum + value, 0),
            solverContacts: Array.from({length: manifold.numSolverContacts()}, (_, index) => ({
                point_m: vector(manifold.solverContactPoint(index)), distance_m: manifold.solverContactDist(index),
                friction: manifold.solverContactFriction(index), restitution: manifold.solverContactRestitution(index)
            }))});
    }));
    return rows;
}

export async function replayTailContacts(entry, frequency, expected, {control = null} = {}) {
    const restSeconds = control?.kind === 'extend-rest-observation' ? control.rest_s : .5;
    const variant = await engineAt(frequency, restSeconds), {plan, scheme} = entry.static;
    const tailVisit = plan.visits.at(-2), tail = plan.entities.find(body => body.id === tailVisit.id);
    const oldVisit = expected.observation.visits.find(visit => visit.id === tail.id);
    assert(oldVisit?.entry);
    const entryTime = oldVisit.entry.time_s, outlet = worldPort(tail, tailVisit.output);
    const end = expected.solverTrace.at(-1).p;
    const catalog = renderedCatalog(), check = catalog.WTrack.check(scheme);
    const endpoints = {start: catalog.WTrack.endpoint(scheme, scheme.start),
        finish: catalog.WTrack.endpoint(scheme, scheme.finish), route: check.route, connected: check.connected};
    const trace = [], solverTrace = [], contact = [];
    let parameters, applied = null, mass_kg;
    const simulation = await variant.engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, sample => {
        if (sample.parameters) parameters = sample.parameters;
        const {parameters: ignored, ...frame} = sample; trace.push(frame);
        if (frame.t === 0) solverTrace.push({t: 0, p: frame.p, v: frame.v, w: frame.w});
    }, state => {
        const t = (state.step * (frequency / 240) + state.substep + 1) / frequency;
        const frame = {t, p: vector(state.body.translation()), v: vector(state.body.linvel()), w: vector(state.body.angvel())};
        solverTrace.push(frame); mass_kg ??= state.body.mass();
        if (control && !applied && t >= control.time_s) {
            if (['remove-downstream-MK-collider', 'disable-downstream-MK-collision'].includes(control.kind)) {
                const handle = [...state.ids].find(([, id]) => id === 'finish')?.[0];
                assert(handle !== undefined);
                const collider = state.world.getCollider(handle);
                if (control.kind === 'remove-downstream-MK-collider') state.world.removeCollider(collider, true);
                else collider.setCollisionGroups(0);
            } else if (control.kind === 'zero-tail-pair-friction') {
                const handle = [...state.ids].find(([, id]) => id === tail.id)?.[0];
                assert(handle !== undefined);
                state.world.getCollider(handle).setFriction(0); state.sphere.setFriction(0);
            } else if (control.kind !== 'extend-rest-observation') assert.fail('Unknown control ' + control.kind);
            applied = {kind: control.kind, time_s: t, frame, diagnosticOnly: true};
        }
        if (t < entryTime - .01) return;
        const axial_mm = frame.p.reduce((sum, value, axis) => sum
            + (value * 1000 - outlet.position_mm[axis]) * outlet.normal[axis], 0);
        const nearStop = Math.hypot(...frame.p.map((value, axis) => value - end[axis])) < .004;
        const nearCenter = Math.hypot(frame.p[0] * 1000 - tail.center_mm[0], frame.p[1] * 1000 - tail.center_mm[1]) < 8;
        if (t <= entryTime + .3 || Math.abs(axial_mm) < 4 || nearStop || nearCenter)
            contact.push({...frame, manifolds: manifoldsAt(state, plan)});
    });
    const normalize = value => sha(JSON.stringify(value));
    let parity;
    if (!control) {
        assert.equal(normalize(trace), normalize(expected.trace));
        assert.equal(normalize(solverTrace), normalize(expected.solverTrace));
        assert.equal(normalize(simulation), normalize(expected.simulation));
        assert.equal(normalize(parameters), normalize(expected.parameters));
        parity = {passed: true, exactObservationAndSolverTrace: true};
    } else {
        assert(applied);
        const prefix = solverTrace.filter(frame => frame.t <= applied.time_s);
        assert.equal(normalize(prefix), normalize(expected.solverTrace.slice(0, prefix.length)));
        const limit = Math.min(solverTrace.length, expected.solverTrace.length);
        let firstDifference = null;
        for (let index = prefix.length; index < limit; index++) if (normalize(solverTrace[index]) !== normalize(expected.solverTrace[index])) {
            firstDifference = {time_s: solverTrace[index].t, baseline: expected.solverTrace[index], control: solverTrace[index]}; break;
        }
        parity = {prefixMatchedThrough_s: applied.time_s, prefixFrames: prefix.length, firstDifference};
    }
    assert.deepEqual(parameters.gravity, [0, 0, -9.81]);
    assert.equal(parameters.iterations, 8);
    assert.deepEqual(scheme.ball, {radius_m: .008, initial_speed_mps: .85, friction: 1, restitution: .05});
    const observation = contactBoreObservation(plan, trace, solverTrace, simulation, frequency);
    return {candidateId: entry.candidateId, frequency, originalSHA256: variant.originalSHA256,
        diagnosticSHA256: variant.diagnosticSHA256, record: {plan, scheme, parameters, trace, solverTrace,
            simulation, observation, contact, mass_kg}, parity, applied,
        diagnosticOnly: true, trainingEligible: false,
        limitation: 'Manifold impulses omit some CCD internal impulses. Tangential work is not individually decomposed.'};
}
