// Development observer for platform dynamics. Does not change any rigid body.
// Reuses the original contact-envelope and directional exit-gate semantics.
import { crossedChannelExit } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { closedReuseEnvelope } from '../../assets/vendor/motion-design/ClosedPhysicalReuseSearch.js';
import { mkWorldToLocal, basinBoundaryClearance } from '../../assets/vendor/motion-design/MkBasinCapture.js';

import {validateRenderedBasin} from './rendered-catalog-v1.mjs';
export const VERSION = 'rendered-per-step-ordered-basin-development-v1';
const need = (ok, why) => { if (!ok) throw Error('platform-observer: ' + why); };
const inside = (p, r) => r && p.x >= r.minX && p.x <= r.maxX && p.y >= r.minY && p.y <= r.maxY && p.z >= r.minZ && p.z <= r.maxZ;

export function createObserver(s, ball) {
    validateRenderedBasin(s.basinEvidence);
    need(s.physics.cellSize === 48 && s.visits.length >= 2, 'unsupported-static');
    need(ball.radius_m > 0 && ball.radius_m <= .009, 'invalid-ball-radius');
    const entities = new Map(s.entities.map(e => [e.instanceId, e]));
    const known = new Set(entities.keys());
    const physics = { ...s.physics, radiusCells: ball.radius_m / .048, timeStep: 1 / 240 };
    const nodes = s.visits.slice(0, -1).map((v, i) => {
        need(v.index === i && v.output && entities.has(v.instanceId) && Number.isInteger(v.outputDir), 'invalid-visit');
        return { ...v, placement: entities.get(v.instanceId), mode: { outputDir: v.outputDir } };
    });
    const end = s.visits.at(-1);
    need(end.terminal && end.modelName === 'MK.glb' && entities.has(end.instanceId), 'missing-MK');
    const transitions = s.transitions;
    need(transitions.length === nodes.length && transitions.every((t, i) => t.fromIndex === i && t.toIndex === i + 1), 'invalid-transitions');
    const visits = nodes.map((n, i) => ({ index: i, instanceId: n.instanceId, physicalChannelId: n.physicalChannelId, contactStep: null, exitStep: null }));
    const flights = transitions.map((t, i) => t.requireAirborneThenReceiverContact ? { fromIndex: i, toIndex: i + 1, releasedStep: null, airborneStep: null, landedStep: null, regionViolations: 0 } : null);
    const futureContacts = nodes.map(() => false);
    let index = 0, previous = null, steps = 0, capture = null, failure = null, firstBasinContact = null;
    let effectiveTime_s = 0;
    const exit = (a, b, n) => crossedChannelExit(a, b, n, physics);
    function basin(p) {
        const local = mkWorldToLocal(p, entities.get(end.instanceId));
        const floorGapCells = (local.y - s.basinEvidence.floorLocalY) / 48 - physics.radiusCells;
        const clearanceCells = basinBoundaryClearance(local, s.basinEvidence) / 48;
        const contact = p.contacts.includes(end.instanceId);
        const qualified = contact && Math.hypot(local.x, local.z) / 48 <= s.basinRule.captureRadiusCells
            && Math.abs(floorGapCells) <= s.basinRule.captureHeightToleranceCells
            && Math.abs(floorGapCells) <= s.basinRule.floorContactToleranceCells
            && clearanceCells >= physics.radiusCells - s.basinRule.floorContactToleranceCells;
        return { qualified, floorGapCells, clearanceCells, local };
    }
    function observe(raw) {
        need(raw.p?.length === 3 && raw.v?.length === 3 && [...raw.p, ...raw.v, raw.t].every(Number.isFinite), 'nonfinite-sample');
        const p = { time: raw.t, x: raw.p[0] / .048, y: raw.p[2] / .048, z: -raw.p[1] / .048,
            contacts: [...raw.contacts], speed: Math.hypot(...raw.v) / .048, ground: raw.ground };
        need(p.contacts.every(id => known.has(id)) && new Set(p.contacts).size === p.contacts.length, 'unknown-contact');
        need(Math.abs(raw.t - steps / 240) < 1e-9, 'nonconsecutive-step');
        const step = steps++;
        if (!previous) { previous = p; return; }
        if (capture || failure) { previous = p; return; }
        const pending = index > 0 ? flights[index - 1] : null;
        const waitingFlight = pending && pending.landedStep === null;
        const current = nodes[index];
        const scoped = waitingFlight ? inside(p, transitions[index - 1].flightRegion)
            : current ? closedReuseEnvelope(p, current, physics) : inside(p, transitions.at(-1).flightRegion);
        if (scoped && p.speed > physics.speedThreshold) effectiveTime_s += p.time - previous.time;
        // A future block contact alone is not wrong order. Require its directional exit.
        for (let j = index + 1; j < nodes.length; j++) {
            if (p.contacts.includes(nodes[j].instanceId) && closedReuseEnvelope(p, nodes[j], physics)) futureContacts[j] = true;
            if (futureContacts[j] && exit(previous, p, nodes[j])) {
                failure = { kind: 'future-channel-exit-before-current', index: j, step, time: p.time }; break;
            }
        }
        if (failure) { previous = p; return; }
        if (waitingFlight) {
            if (!p.contacts.length && !p.ground && pending.airborneStep === null) pending.airborneStep = step;
            if (!inside(p, transitions[index - 1].flightRegion)) pending.regionViolations++;
            const target = current || { ...end, placement: entities.get(end.instanceId) };
            if (pending.airborneStep !== null && p.contacts.includes(target.instanceId) && (!current || closedReuseEnvelope(p, target, physics))) {
                pending.landedStep = step;
                if (current) visits[index].contactStep = step;
            }
        }
        if (current && (!pending || pending.landedStep !== null)) {
            const visit = visits[index];
            if (visit.contactStep === null && p.contacts.includes(current.instanceId) && closedReuseEnvelope(p, current, physics)) visit.contactStep = step;
            if (visit.contactStep !== null && exit(previous, p, current)) {
                visit.exitStep = step;
                const flight = flights[index];
                if (flight) {
                    flight.releasedStep = step;
                    if (!p.contacts.length && !p.ground) flight.airborneStep = step;
                }
                index++;
            }
        }
        if (p.contacts.includes(end.instanceId)) {
            const b = basin(p);
            if (b.qualified) {
                firstBasinContact ??= { step, time: p.time, position_m: [...raw.p], observation: b };
                const transfersComplete = flights.every(f => !f || f.releasedStep !== null && f.airborneStep !== null && f.landedStep !== null && f.regionViolations === 0);
                if (index === nodes.length && transfersComplete) capture = { step, time: p.time, position_m: [...raw.p], observation: b };
                else failure = { kind: 'basin-contact-before-ordered-completion', step, time: p.time, nextVisit: index };
            }
        }
        previous = p;
    }
    function summarize(simulation) {
        need(steps > 1 && Math.abs((steps - 1) / 240 - simulation.elapsed_s) < 1e-9, 'incomplete-observation');
        return { observerVersion: VERSION, steps: steps - 1, captureObserved: capture !== null, capture, firstBasinContact,
            completedExits: visits.filter(v => v.exitStep !== null).length, expectedExits: nodes.length, visits, flights, failure,
            effectiveTime_s, nextUncompletedVisit: visits.find(v => v.exitStep === null) ?? null,
            horizon: { platformStop: simulation.termination.cause, elapsed_s: simulation.elapsed_s,
                tailMayCensorCapture: !capture && simulation.termination.cause === 'goal_passed' },
            radius_m: ball.radius_m, gateTolerances: { horizontalCells: physics.gateHorizontalTolerance, heightCells: physics.gateHeightTolerance },
            developmentOnly: true, trainingEligible: false };
    }
    return { observe, summarize };
}
