import {webForwardModes as originalModes} from './rendered-pose3d-web-search-v1.mjs';
import {splitForwardModes} from './rendered-straight-channel-splits-v1.mjs';
import {createGravityPolicy, inspectGravityMode, inspectGravityChannel, pointOnArc, POLICY} from './rendered-gravity-channel-policy-v1.mjs';
import {modelQuery, worldPort, pointWorld, transpose, applyR, certifyLayoutPath} from './rendered-two-layer-plans-v1.mjs';
import {sha, stable} from './platform-simulation.mjs';
import {PHYSICS_PROFILE} from '../../assets/vendor/wemove-numerics/v1/marble-sim.mjs';

export const VERSION = 'assembled-downward-groove-floor-check-v1';
const maximumFloorDistance_mm = POLICY.radius_mm + PHYSICS_PROFILE.prediction_distance_m * 1000;
export function mayUseAsSupportedGroove(result) {
    return result.classification === 'horizontal-open-groove' && result.openings.length > 0
        && result.openings.every(opening => opening.worldNormal[2] >= POLICY.openingUpMinimum
            || opening.worldNormal[2] <= -POLICY.openingUpMinimum)
        && result.openings.some(opening => opening.worldNormal[2] <= -POLICY.openingUpMinimum);
}

let modes;
export function supportedGrooveModes() {
    if (!modes) modes = [...new Map([...originalModes(), ...splitForwardModes()].map(mode => [mode.id, mode])).values()]
        .filter(mode => {const result = inspectGravityMode(mode); return result.allowed
            || mayUseAsSupportedGroove(result) && mode.inormal[2] === 0 && mode.onormal[2] === 0;});
    return modes;
}

export function inspectAssembledChannel(entities, entity, visit) {
    const original = inspectGravityChannel(entity, visit);
    if (original.allowed) return original;
    if (!mayUseAsSupportedGroove(original)) return original;
    if (worldPort(entity, visit.input).normal[2] !== 0 || worldPort(entity, visit.output).normal[2] !== 0)
        return {allowed: false, reason: 'supported-groove-requires-side-to-side-passage'};
    const path = visit.witness.map(point => pointWorld(entity, point));
    const clearance = certifyLayoutPath(entities, path, {step: .2});
    if (!clearance.passed) return {allowed: false, reason: 'assembled-groove-clearance',
        continuousLowerBound_mm: clearance.continuousLowerBound_mm};
    const floors = [];
    for (const fraction of [.1, .25, .5, .75, .9]) {
        const world = pointWorld(entity, pointOnArc(visit.witness, fraction));
        let nearest = Infinity, provider = null;
        for (const other of entities.filter(body => body.id !== entity.id)) {
            const inverse = transpose(other.r);
            const origin = applyR(inverse, world.map((value, index) => value - other.center_mm[index]));
            const direction = applyR(inverse, [0, 0, -1]);
            const distance = modelQuery(other.model).query.hits(origin, direction).find(value => value > .00001);
            if (distance < nearest) {nearest = distance; provider = other.id;}
        }
        floors.push({fraction, distance_mm: Number.isFinite(nearest) ? nearest : null, provider});
    }
    const allowed = floors.every(floor => floor.provider
        && floor.distance_mm <= maximumFloorDistance_mm);
    return {allowed, reason: allowed ? 'original-mesh-neighbour-provides-groove-floor' : 'unsupported-downward-groove',
        classification: 'assembled-supported-groove', floors,
        continuousLowerBound_mm: clearance.continuousLowerBound_mm,
        maximumFloorDistance_mm,
        qualification: 'Five sampled floor rays and original continuous sphere-clearance check. Dynamic validation required.'};
}

export function createSupportedGroovePolicy() {
    const original = createGravityPolicy(), cache = new Map();
    const contextStats = {checks: 0, acceptedSupportedGrooves: 0, rejectedSupportedGrooves: 0};
    function channel(entities, entity, visit) {
        const local = inspectGravityChannel(entity, visit);
        if (local.allowed || !mayUseAsSupportedGroove(local)) return local;
        const key = sha(stable([entities.map(body => [body.id, body.model, body.center_mm, body.r]),
            entity.id, visit.input, visit.output, visit.witness]));
        if (cache.has(key)) return cache.get(key);
        contextStats.checks++;
        const result = inspectAssembledChannel(entities, entity, visit);
        if (result.allowed) contextStats.acceptedSupportedGrooves++;
        else contextStats.rejectedSupportedGrooves++;
        if (cache.size >= 5000) cache.clear();
        cache.set(key, result); return result;
    }
    function plan(value) {
        const channels = [], joints = [];
        for (const visit of value.visits.filter(visit => visit.output)) {
            const entity = value.entities.find(body => body.id === visit.id), result = channel(value.entities, entity, visit);
            channels.push({id: entity.id, ...result});
            if (!result.allowed) return {passed: false, reason: result.reason, channels, joints};
        }
        for (let index = 1; index < value.visits.length; index++) {
            const result = original.joint(value.entities, value.visits[index - 1], value.visits[index]);
            joints.push(result);
            if (!result.passed) return {passed: false, reason: result.reason, channels, joints};
        }
        return {passed: true, policy: VERSION, channels, joints};
    }
    return {...original, version: VERSION, channel, plan, contextStats};
}
