import assert from 'node:assert/strict';
import {alignedModes} from './rendered-forward-pose3d-v3.mjs';
import {multiLevelModes} from './rendered-multilevel-reuse-v1.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {
    applyR, I, planScheme, pointWorld, quaternion, worldPort,
} from './rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {sha, stable} from './platform-simulation.mjs';

const CELL_MM = 48;
const GROUND_CENTER_MM = 24;
const RADIUS_MM = 8;
const GRAVITY_MM_S2 = 9810;
const near = (a, b) => Math.hypot(...a.map((x, axis) => x - b[axis])) < 0.02;
const nearHeight = (height, expected) => Math.abs(height - expected) < 0.02;

const part = (id, model, center_mm, r = I) => ({
    id, model, center_mm, r, quaternion_xyzw: quaternion(r),
});

export function fitsStock(entities, inventory) {
    const remaining = {...inventory};
    for (const {model} of entities) {
        if (!(remaining[model] > 0)) return false;
        remaining[model]--;
    }
    return entities.length <= 16;
}

const inBounds = ([x, y], {cols, rows}) =>
    x >= 24 && x <= cols * CELL_MM - 24 && y <= -24 && y >= 24 - rows * CELL_MM;

let flatModes;
export function topGrooveModes() {
    flatModes ??= multiLevelModes().filter(mode =>
        mode.inormal[2] === 0 && mode.onormal[2] === 0 &&
        mode.localPoints.every(point => nearHeight(applyR(mode.r, point)[2], 24)));
    return flatModes;
}

function visitFor(entity, mode) {
    return {id: entity.id, input: mode.input, output: mode.output, witness: mode.localPoints, kind: mode.kind};
}

// A straight upper feed supplies a repeatable launch for testing the new action.
export function upperFeed(inventory, area) {
    const start = part('start', '2', [360, -312, 72]);
    const startMode = topGrooveModes().find(mode => mode.model === '2' &&
        near(mode.inormal, [1, 0, 0]) && near(mode.onormal, [-1, 0, 0]) && stable(mode.r) === stable(I));
    const state = {entities: [start], visits: [visitFor(start, startMode)], inventory};
    const launch = alignedModes(state, topGrooveModes()).find(proposal =>
        proposal.entity.model === '12' && proposal.visit.input === 'x-:1' && proposal.visit.output === 'x+:2');
    if (!launch) return null;
    const leftSupport = part('launch-support', '3', [launch.entity.center_mm[0], start.center_mm[1], 24],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]]);
    const rightSupport = part('start-support', '1', [start.center_mm[0], start.center_mm[1], 24]);
    const entities = [rightSupport, start, leftSupport, launch.entity];
    if (!fitsStock(entities, inventory) || !entities.every(entity => inBounds(entity.center_mm, area)) ||
        !bearing(start, 'bottom').passed || !bearing(leftSupport, 'top').passed) return null;
    return {...state, entities, visits: [...state.visits, launch.visit]};
}

function landingDistances(drop, maximumEntrySpeed) {
    // Sample an envelope rather than prescribe a launch velocity to Rapier.
    const distances = [];
    for (const speedFraction of [0.25, 0.4, 0.6, 0.8, 1]) {
        for (const downwardSpeed of [0, 200, 400]) {
            const flightTime = (Math.sqrt(downwardSpeed ** 2 + 2 * GRAVITY_MM_S2 * drop) - downwardSpeed)
                / GRAVITY_MM_S2;
            distances.push(speedFraction * maximumEntrySpeed * flightTime);
        }
    }
    return distances;
}

function landingFitsGroove(points, landing, normal) {
    const [entrance, next] = points;
    const distanceAlong = (next[0] - entrance[0]) * normal[0] + (next[1] - entrance[1]) * normal[1];
    const landingAlong = (landing[0] - entrance[0]) * normal[0] + (landing[1] - entrance[1]) * normal[1];
    const lateral = Math.abs((landing[0] - entrance[0]) * normal[1] - (landing[1] - entrance[1]) * normal[0]);
    return landingAlong >= 4 && landingAlong <= distanceAlong - 4 && lateral <= 4;
}

function landingFitsArc(points, landing, normal) {
    const delta = landing.map((value, axis) => value - points[0][axis]);
    if (delta[0] * normal[0] + delta[1] * normal[1] < 4) return false;
    // A quarter arc is sampled in many short segments. Test the centreline
    // over the inlet half of the bend instead of treating segment one as a channel.
    for (let index = 1; index < points.length; index++) {
        const a = points[index - 1], b = points[index];
        const dx = b[0] - a[0], dy = b[1] - a[1];
        const length = Math.hypot(dx, dy);
        if ((dx * normal[0] + dy * normal[1]) / length < 0.5) continue;
        const t = Math.max(0, Math.min(1, ((landing[0] - a[0]) * dx + (landing[1] - a[1]) * dy) / length ** 2));
        if (Math.hypot(landing[0] - a[0] - t * dx, landing[1] - a[1] - t * dy) <= RADIUS_MM) return true;
    }
    return false;
}

export function naturalDropActions(state, area, {entrySpeedMps = 0.85, receiverKind} = {}) {
    const last = state.visits.at(-1);
    const source = state.entities.find(entity => entity.id === last?.id);
    if (!source || !last.output || !nearHeight(source.center_mm[2], 72)) return [];
    const exit = worldPort(source, last.output);
    if (exit.normal[2] !== 0 || !nearHeight(exit.position_mm[2], 96)) return [];

    const nextUpper = source.center_mm.map((value, axis) => value + exit.normal[axis] * CELL_MM);
    if (state.entities.some(entity => near(entity.center_mm, nextUpper))) return [];
    const expectedDrop = exit.position_mm[2] - (CELL_MM + RADIUS_MM);
    const distances = landingDistances(expectedDrop, entrySpeedMps * 1000);
    const modes = topGrooveModes().filter(mode => (!receiverKind || mode.kind === receiverKind)
        && near(mode.inormal, exit.normal.map(value => -value)));
    const actions = [];
    for (let offset = 1; (offset - 1) * CELL_MM < Math.max(...distances); offset++) {
        const center = nextUpper.map((value, axis) => axis === 2 ? GROUND_CENTER_MM
            : value + (offset - 1) * exit.normal[axis] * CELL_MM);
        if (!inBounds(center, area)) continue;
        const existing = state.entities.find(entity => near(entity.center_mm, center));
        const roof = [center[0], center[1], 72];
        if (state.entities.some(entity => near(entity.center_mm, roof))) continue;
        for (const mode of modes) {
            if (existing && (existing.model !== mode.model || stable(existing.r) !== stable(mode.r))) continue;
            const receiver = existing ?? part('catch-' + sha(stable([center, mode.model, mode.r])).slice(0, 14),
                mode.model, center, mode.r);
            const entities = existing ? state.entities : [...state.entities, receiver];
            if (!fitsStock(entities, state.inventory)) continue;
            const points = mode.localPoints.map(point => pointWorld(receiver, point));
            const fitsLanding = mode.kind === 'quarter-arc' ? landingFitsArc : landingFitsGroove;
            const matchingDistances = distances.filter(distance => fitsLanding(points,
                exit.position_mm.map((value, axis) => value + exit.normal[axis] * distance), exit.normal));
            if (!matchingDistances.length) continue;
            const visit = visitFor(receiver, mode);
            actions.push({
                state: {...state, entities, visits: [...state.visits, visit]},
                flight: {kind: 'natural-drop', from: source.id, to: receiver.id, exitPort: last.output,
                    receiverInput: visit.input, receiverOutput: visit.output, receiverModel: receiver.model,
                    sourceHeight_mm: exit.position_mm[2], receiverCenter_mm: center,
                    landingDistances_mm: matchingDistances},
            });
        }
    }
    return actions;
}

export function groundSuccessors(state, area) {
    return alignedModes(state, topGrooveModes()).filter(({entity, alreadyPlaced}) =>
        nearHeight(entity.center_mm[2], GROUND_CENTER_MM) && inBounds(entity.center_mm, area)
        && (!alreadyPlaced || !state.visits.some(visit => visit.id === entity.id)))
        .map(({entity, alreadyPlaced, visit}) => ({
            ...state, entities: alreadyPlaced ? state.entities : [...state.entities, entity],
            visits: [...state.visits, visit],
        }));
}

export function closeRoute(state, area, kit, flight) {
    const last = state.visits.at(-1);
    const exit = worldPort(state.entities.find(entity => entity.id === last.id), last.output);
    const mk = renderedCatalog().modelMap.get('rendered/MK');
    const input = mk.ports.find(port => near(port.normal, exit.normal.map(value => -value)));
    if (!input) return null;
    const center = exit.position_mm.map((value, axis) => value - input.position_m[axis] * 1000);
    if (!nearHeight(center[2], GROUND_CENTER_MM) || !inBounds(center, area) ||
        state.entities.some(entity => near(entity.center_mm, center))) return null;
    const entities = [...state.entities, part('finish', 'MK', center)];
    if (!fitsStock(entities, state.inventory)) return null;
    const visits = [...state.visits, {id: 'finish', input: input.id}];
    const id = 'natural-drop-' + sha(stable(entities.map(entity => [entity.model, entity.center_mm, entity.r]))).slice(0, 20);
    const scheme = planScheme({id, title: '二层自然落差 · ' + flight.receiverModel + '号接收', entities, visits});
    scheme.description = '上层离轨后自然落向下层，再沿轨道进入MK。实际落点和通过状态由平台仿真验证。';
    scheme.kit = kit;
    const {WTrack} = renderedCatalog();
    const layout = WTrack.validate(scheme);
    assert.equal(layout.finish.instance_id, 'finish');
    return {scheme: layout, flight, order: visits.map(visit => visit.id), plan: {entities, visits}};
}

export function completeNaturalDrop(action, area, kit, {extraLowerBlocks = 1} = {}) {
    const complete = [];
    const search = (state, remaining) => {
        const candidate = closeRoute(state, area, kit, action.flight);
        if (candidate) complete.push(candidate);
        if (remaining === 0) return;
        for (const child of groundSuccessors(state, area)) search(child, remaining - 1);
    };
    search(action.state, extraLowerBlocks);
    return complete;
}

export function supportVariants(inventory) {
    const chosen = new Map();
    for (const mode of topGrooveModes()) {
        if (!inventory[mode.model] || chosen.has(mode.model)) continue;
        if (bearing(mode, 'top').passed && bearing(mode, 'bottom').passed) chosen.set(mode.model, mode.r);
    }
    const rotation90 = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
    const standardThree = {model: '3', r: rotation90};
    if (bearing(standardThree, 'top').passed && bearing(standardThree, 'bottom').passed) chosen.set('3', rotation90);
    chosen.set('1', I);
    return ['1', '3', '10', '4', '11', '9', '12', '2', '6', '5', '7', '8']
        .filter(model => chosen.has(model) && inventory[model]).map(model => ({model, r: chosen.get(model)}));
}

export function withSupports(upper, variants) {
    const entities = [...upper.entities];
    for (const [index, block] of upper.entities.entries()) {
        const available = variants.find(({model}) =>
            entities.filter(entity => entity.model === model).length < upper.inventory[model]);
        if (!available) return null;
        entities.push({...available, id: 'support-' + index,
            center_mm: [block.center_mm[0], block.center_mm[1], 24], quaternion_xyzw: quaternion(available.r)});
    }
    return fitsStock(entities, upper.inventory) ? {...upper, entities} : null;
}
