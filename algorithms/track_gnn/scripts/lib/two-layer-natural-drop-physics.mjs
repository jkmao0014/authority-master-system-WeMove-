import assert from 'node:assert/strict';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';

const ball = {radius_m: 0.008, initial_speed_mps: 0.85, friction: 0.2, restitution: 0.05};

export async function measureNaturalDrop(candidate, engine) {
    const {WTrack} = renderedCatalog();
    const {scheme, flight, order} = candidate;
    const flights = candidate.flights ?? [flight];
    assert(flights.length && flights.every(item=>item?.from && item?.to));
    const check = WTrack.check(scheme);
    const endpoints = {
        start: WTrack.endpoint(scheme, scheme.start),
        finish: WTrack.endpoint(scheme, scheme.finish),
        route: check.route,
        connected: check.connected,
    };
    assert.deepEqual(scheme.ball, ball);
    const contacts = new Map();
    const simulation = await engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, frame => {
        for (const id of frame.contacts) if (!contacts.has(id)) contacts.set(id, frame.t);
    });
    assert.deepEqual(simulation.gravity_mps2, [0, 0, -9.81]);
    const time_s = simulation.goal_reached_at_s;
    const groundTime = simulation.first_ground_contact?.t ?? Infinity;
    const observedOrder = [...contacts].filter(([, t]) => t <= (time_s ?? groundTime)).map(([id]) => id);
    const observedDrops = flights.map(drop => simulation.transitions.find(event => event.kind === 'free_flight'
        && event.from_instance === drop.from && event.to_instance === drop.to && event.drop_m >= 0.024
        && event.end_s <= (time_s ?? groundTime)) ?? null);
    const dropsInOrder = observedDrops.every((drop,i) => drop && (!i || observedDrops[i-1].end_s <= drop.start_s));
    const reached = simulation.reached && simulation.goal_event?.kind === 'mesh-basin-floor-contact'
        && simulation.goal_event.instance_id === scheme.finish.instance_id;
    const groundBeforeGoal = groundTime !== Infinity && (time_s === null || groundTime <= time_s);
    const mismatch = order.findIndex((id, index) => id !== observedOrder[index]);
    const covered = mismatch === -1 ? order.length : mismatch;
    const ordered = covered === order.length && observedOrder.length === order.length;
    return {passed: Boolean(reached && dropsInOrder && ordered && !groundBeforeGoal),
        reached, time_s, groundBeforeGoal, ordered, covered, observedOrder,
        observedDrop: observedDrops[0], observedDrops, termination: simulation.termination.cause};
}
