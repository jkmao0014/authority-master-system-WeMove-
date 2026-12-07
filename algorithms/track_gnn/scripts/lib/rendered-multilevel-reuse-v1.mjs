import assert from 'node:assert/strict';
import {supportedGrooveModes, inspectAssembledChannel} from './rendered-supported-groove-policy-v1.mjs';
import {inspectGravityMode} from './rendered-gravity-channel-policy-v1.mjs';
import {alignedModes, appendForwardVariants} from './rendered-forward-pose3d-v4.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {worldPort, quaternion} from './rendered-two-layer-plans-v1.mjs';
import {validatePose3dInput, finishWebCandidate} from './rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from './rendered-pose3d-search-v2.mjs';
import {sha, stable} from './platform-simulation.mjs';

export const VERSION = 'multilevel-functional-bearing-channel-reuse-v1';
export const SETTINGS = Object.freeze({rootsPerLayer: 4, rootModeAttempts: 24,
    rootBearingVariants: 8, rootSupportPops: 128, bearingVariants: 6, supportPops: 96, closurePops: 24});
const tolerance = .00002;
const poseKey = entity => entity.model + stable(entity.r);
const statisticsCache = new WeakMap();

export function passageUsage(plan) {
    if (statisticsCache.has(plan)) return statisticsCache.get(plan);
    const bodies = new Map(plan.entities.map(entity => [entity.id, entity])), visits = new Map();
    let descent = 0;
    for (const [index, visit] of plan.visits.entries()) {
        const entity = bodies.get(visit.id), input = worldPort(entity, visit.input);
        const output = visit.output ? worldPort(entity, visit.output) : input;
        if (!visits.has(entity.id)) visits.set(entity.id, []);
        visits.get(entity.id).push({index, input: visit.input, output: visit.output,
            meanHeight_mm: (input.position_mm[2] + output.position_mm[2]) / 2});
        descent += Math.max(0, input.position_mm[2] - output.position_mm[2]);
    }
    const reused = [...visits].filter(([, passages]) => passages.length > 1);
    const upperThenLower = reused.filter(([, passages]) => passages.some((passage, index) =>
        passages.slice(index + 1).some(later => later.meanHeight_mm < passage.meanHeight_mm - tolerance)));
    const bearingBodies = plan.entities.filter(lower => plan.entities.some(upper =>
        Math.abs(upper.center_mm[0] - lower.center_mm[0]) < tolerance
        && Math.abs(upper.center_mm[1] - lower.center_mm[1]) < tolerance
        && Math.abs(upper.center_mm[2] - lower.center_mm[2] - 48) < tolerance));
    const result = {physicalBodies: bodies.size, visitedBodies: visits.size, passageVisits: plan.visits.length,
        repeatedPassageVisits: plan.visits.length - visits.size, reusedBodies: reused.length,
        upperThenLowerBodies: upperThenLower.length, descent_mm: descent,
        routeLayers: new Set([...visits.keys()].map(id => bodies.get(id).center_mm[2])).size,
        functionalBearingBodies: bearingBodies.filter(entity => entity.model !== '1').length,
        traversedBearingBodies: bearingBodies.filter(entity => visits.has(entity.id)).length,
        reused: reused.map(([id, passages]) => ({id, model: bodies.get(id).model, passages}))};
    statisticsCache.set(plan, result);
    return result;
}

export const multiLevelModes = supportedGrooveModes;

function diverseOrder(modes, seed) {
    const buckets = new Map();
    for (const mode of [...modes].sort((a, b) => sha(seed + a.id).localeCompare(sha(seed + b.id)))) {
        if (!buckets.has(mode.model)) buckets.set(mode.model, []);
        buckets.get(mode.model).push(mode);
    }
    const groups = [...buckets.values()], result = [];
    for (let index = 0; groups.some(group => group[index]); index++)
        for (const group of groups) if (group[index]) result.push(group[index]);
    return result;
}

export function multiLevelRoots(raw, layers, modes = multiLevelModes()) {
    const input = validatePose3dInput(raw), empty = {inventory: input.nativeInventory, entities: [], visits: []};
    const center = [48 * Math.floor(input.cols / 2) + 24, -48 * Math.floor(input.rows / 2) - 24, 48 * layers - 24];
    const byPose = new Map();
    for (const mode of modes) {
        const key = poseKey(mode);
        if (!byPose.has(key)) byPose.set(key, []);
        byPose.get(key).push(mode);
    }
    const lowerChannels = mode => (byPose.get(poseKey(mode)) ?? []).filter(other =>
        (other.ip[2] + other.op[2]) / 2 < (mode.ip[2] + mode.op[2]) / 2 - tolerance).length;
    const family = mode => lowerChannels(mode) && Math.abs(mode.ip[2] - mode.op[2]) < tolerance
        && mode.inormal[2] === 0 && mode.onormal[2] === 0 ? 'upper-with-lower-channel'
        : mode.onormal[2] === -1 ? 'vertical-exit' : mode.op[2] < mode.ip[2] - tolerance ? 'descending' : 'other';
    const eligible = modes.filter(mode => input.nativeInventory[mode.model]
        && (input.startModel === 'auto' || mode.model + '.glb' === input.startModel)
        && center[2] + mode.op[2] >= 48 - tolerance && inspectGravityMode(mode).allowed
        && (layers === 1 || bearing({model: mode.model, r: mode.r}, 'bottom').passed));
    const names = ['upper-with-lower-channel', 'descending', 'vertical-exit', 'other'];
    const groups = names.map(name => diverseOrder(eligible.filter(mode => family(mode) === name), input.seed + ':' + name));
    const ordered = [];
    for (let index = 0; groups.some(group => group[index]); index++)
        for (const group of groups) if (group[index]) ordered.push(group[index]);
    const roots = [], attempts = [], seen = new Set();
    for (const mode of ordered.slice(0, SETTINGS.rootModeAttempts)) {
        const entity = {id: 'start', model: mode.model, center_mm: center, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
        const visit = {id: entity.id, input: mode.input, output: mode.output, kind: mode.kind,
            provenance: mode.provenance, witness: mode.localPoints};
        const proposal = {modeId: mode.id, entity, visit, alreadyPlaced: false};
        const variants = appendForwardVariants(empty, proposal, modes,
            {maximumVariants: SETTINGS.rootBearingVariants, maximumSupportPops: SETTINGS.rootSupportPops});
        const lowerGrooves = (byPose.get(poseKey(mode)) ?? []).filter(lower => !inspectGravityMode(lower).allowed
            && (lower.ip[2] + lower.op[2]) / 2 < (mode.ip[2] + mode.op[2]) / 2 - tolerance);
        if (layers > 1 && lowerGrooves.length) {
            let bearingVariants = 0;
            for (const [key, options] of byPose) {
                if (bearingVariants >= SETTINGS.rootBearingVariants) break;
                const pose = options[0];
                if (!input.nativeInventory[pose.model] || pose.model === 'MK'
                    || pose.model === mode.model && input.nativeInventory[pose.model] < 2) continue;
                if (!bearing(pose, 'top').passed || !bearing(pose, 'bottom').passed) continue;
                const carrier = {id: 'initial-bearing-' + sha(key).slice(0, 12), model: pose.model,
                    center_mm: [center[0], center[1], center[2] - 48], r: pose.r, quaternion_xyzw: quaternion(pose.r)};
                if (!lowerGrooves.some(lower => inspectAssembledChannel([entity, carrier], entity,
                    {input: lower.input, output: lower.output, witness: lower.localPoints}).allowed)) continue;
                const built = appendForwardVariants({...empty, entities: [carrier]}, proposal, modes,
                    {maximumVariants: 1, maximumSupportPops: SETTINGS.rootSupportPops});
                variants.push(...built); bearingVariants += built.length;
            }
        }
        attempts.push({modeId: mode.id, model: mode.model, family: family(mode), variants: variants.length});
        for (const variant of variants) {
            const key = nativeKey(variant.state);
            if (seen.has(key)) continue;
            seen.add(key);
            const supportChannels = variant.state.entities.filter(body => body.id !== 'start' && body.model !== '1' && body.model !== 'MK')
                .reduce((sum, body) => sum + (byPose.get(poseKey(body))?.length ?? 0), 0);
            const coveredLowerChannels = (byPose.get(poseKey(mode)) ?? []).filter(lower =>
                !inspectGravityMode(lower).allowed && (lower.ip[2] + lower.op[2]) / 2 < (mode.ip[2] + mode.op[2]) / 2 - tolerance)
                .filter(lower => inspectAssembledChannel(variant.state.entities, entity,
                    {input: lower.input, output: lower.output, witness: lower.localPoints}).allowed).length;
            roots.push({key, modeId: mode.id, state: variant.state,
                evidence: {...variant.evidence, source: 'current inventory, original channels and original bearing checks',
                    family: family(mode), lowerChannels: lowerChannels(mode), supportChannels, coveredLowerChannels,
                    functionalBearingBodies: passageUsage(variant.state).functionalBearingBodies}});
        }
    }
    const rank = (a, b) => b.evidence.coveredLowerChannels - a.evidence.coveredLowerChannels
        || b.evidence.supportChannels - a.evidence.supportChannels
        || b.evidence.lowerChannels - a.evidence.lowerChannels || a.key.localeCompare(b.key);
    const chosen = [], usedModels = new Set();
    // Three upper-channel starts and one descending start share the finite root portfolio.
    for (const name of ['upper-with-lower-channel', 'upper-with-lower-channel', 'upper-with-lower-channel', 'descending']) {
        const bucket = roots.filter(root => root.evidence.family === name && !chosen.includes(root)).sort(rank);
        const next = bucket.find(root => !usedModels.has(root.state.entities.find(body => body.id === 'start').model)) ?? bucket[0];
        if (next) {chosen.push(next); usedModels.add(next.state.entities.find(body => body.id === 'start').model);}
    }
    for (const root of [...roots].sort(rank)) {
        if (chosen.length >= SETTINGS.rootsPerLayer) break;
        if (!chosen.includes(root)) chosen.push(root);
    }
    return {layers, roots: chosen, attempts, availableRootModes: eligible.length,
        rootLimit: SETTINGS.rootsPerLayer, modeAttemptLimit: SETTINGS.rootModeAttempts, exhaustive: false,
        source: 'empty scene, functional bearing portfolios and original separate-height channels'};
}

function actionLane(node) {
    if (['reuse-visited-entity', 'visit-preplaced-entity'].includes(node.action?.kind)) return 'reuse';
    const last = node.state.visits.at(-1), body = node.state.entities.find(entity => entity.id === last.id);
    const input = worldPort(body, last.input), output = worldPort(body, last.output);
    return output.position_mm[2] < input.position_mm[2] - tolerance ? 'descent' : 'placement';
}

export function createReuseFrontier(beam) {
    assert(Number.isInteger(beam) && beam > 0);
    let pops = 0;
    const expandedByLane = {};
    const sort = (a, b) => b.priority - a.priority || a.key.localeCompare(b.key);
    return {
        retain(nodes) {
            const groups = new Map();
            for (const node of nodes) {
                const usage = passageUsage(node.state);
                const key = [usage.visitedBodies, usage.routeLayers, Boolean(usage.reusedBodies),
                    Boolean(usage.upperThenLowerBodies), actionLane(node)].join(':');
                if (!groups.has(key)) groups.set(key, []);
                groups.get(key).push(node);
            }
            return [...groups.keys()].sort().flatMap(key => groups.get(key).sort(sort).slice(0, beam));
        },
        take(nodes) {
            const lane = ['reuse', 'descent', 'score'][pops++ % 3];
            const candidates = lane === 'score' ? nodes : nodes.filter(node => actionLane(node) === lane);
            const selected = [...(candidates.length ? candidates : nodes)].sort(sort)[0];
            expandedByLane[actionLane(selected)] = (expandedByLane[actionLane(selected)] ?? 0) + 1;
            return nodes.splice(nodes.indexOf(selected), 1)[0];
        },
        summary(nodes) {
            return {version: VERSION, expandedByLane: {...expandedByLane}, retained: nodes.length,
                maximumRetainedFunctionalCount: Math.max(0, ...nodes.map(node => passageUsage(node.state).visitedBodies)),
                deepestPriority: Math.max(-1e300, ...nodes.map(node => node.priority))};
        }
    };
}

export function finishWithReuse(start, kit, area, policy) {
    const queue = [start], seen = new Set(), modes = multiLevelModes();
    let pops = 0, best = null, bestRank = null;
    while (queue.length && pops < SETTINGS.closurePops) {
        const state = queue.shift(), key = stable(state.visits.map(visit => [visit.id, visit.input, visit.output]));
        if (seen.has(key)) continue;
        seen.add(key); pops++;
        const candidate = finishWebCandidate(state, kit, area, policy);
        if (candidate) {
            const usage = passageUsage(candidate.plan), rank = [Boolean(usage.upperThenLowerBodies) ? 1 : 0,
                usage.routeLayers, usage.visitedBodies, usage.repeatedPassageVisits];
            const better = !bestRank || rank.some((value, index) => value > bestRank[index]
                && rank.slice(0, index).every((previous, offset) => previous === bestRank[offset]));
            if (better) {best = candidate; bestRank = rank;}
        }
        if (state.visits.length >= 63) continue;
        for (const proposal of alignedModes(state, modes).filter(proposal => proposal.alreadyPlaced)) {
            const next = {...state, visits: [...state.visits, proposal.visit]};
            if (policy.joint(next.entities, state.visits.at(-1), proposal.visit).passed
                && policy.channel(next.entities, proposal.entity, proposal.visit).allowed) queue.push(next);
        }
    }
    return {candidate: best, pops};
}

export async function advanceReuseFrontiers(sessions, budget, progress = () => {}) {
    assert(Number.isInteger(budget) && budget >= 0);
    const expandedByLayer = {}, cursor = new Map();
    const layers = [...new Set(sessions.map(row => row.seed.layers))].sort((a, b) => a - b);
    let expanded = 0;
    async function advance(row, amount, phase) {
        const before = row.session.expanded();
        await row.session.advance(Math.min(amount, budget - expanded));
        const used = row.session.expanded() - before;
        expanded += used;
        expandedByLayer[row.seed.layers] = (expandedByLayer[row.seed.layers] ?? 0) + used;
        progress({phase, layers: row.seed.layers, root: row.seed.index, used, expanded});
    }
    for (const row of sessions) {
        if (expanded >= budget) break;
        await advance(row, 1, 'reuse-root-warmup');
    }
    while (expanded < budget && sessions.some(row => row.session.hasFrontier())) {
        for (const layer of layers) {
            if (expanded >= budget) break;
            const roots = sessions.filter(row => row.seed.layers === layer);
            const offset = cursor.get(layer) ?? 0;
            const ordered = roots.slice(offset).concat(roots.slice(0, offset));
            const next = ordered.find(row => row.session.hasFrontier());
            if (!next) continue;
            cursor.set(layer, (roots.indexOf(next) + 1) % roots.length);
            await advance(next, 4, 'reuse-layer-root-round');
        }
    }
    return {expanded, expandedByLayer, remaining: budget - expanded};
}
