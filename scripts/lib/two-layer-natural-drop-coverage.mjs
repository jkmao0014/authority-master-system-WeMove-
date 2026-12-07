import {alignedModes} from '../../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {bearing} from '../../algorithms/track_gnn/scripts/lib/rendered-reverse-descent-v3.mjs';
import {worldPort} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha, stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {randomSource} from './single-layer-long-sampler.mjs';
import {closeRoute, fitsStock, groundSuccessors, naturalDropActions, supportVariants, topGrooveModes, withSupports} from './two-layer-natural-drop.mjs';

const standard = kind => ['straight', 'quarter-arc'].includes(kind);
const entityFor = (state, visit) => state.entities.find(entity => entity.id === visit.id);
const station = [360, -312, 72];
const boardContains = ([x, y], {cols, rows}) => x >= 24 && y <= -24 && x < 48 * cols && y > -48 * rows;
const rotationId = part => stable(part.r);

export function roundRobin(items, key) {
    const buckets = new Map();
    for (const item of items) {
        const id = key(item);
        if (!buckets.has(id)) buckets.set(id, []);
        buckets.get(id).push(item);
    }
    const result = [];
    const groups = [...buckets.values()];
    const depth = Math.max(0, ...groups.map(group => group.length));
    for (let index = 0; index < depth; index++) {
        for (const group of groups) if (group[index]) result.push(group[index]);
    }
    return result;
}



function contactTurn(state, visit) {
    const entity = entityFor(state, visit);
    const incoming = worldPort(entity, visit.input).normal.map(x => -x);
    const outgoing = worldPort(entity, visit.output).normal;
    const cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0];
    return cross > 0 ? 'L' : cross < 0 ? 'R' : 'S';
}

export function dropStructure(state, flight) {
    const fromIndex = state.visits.findIndex(visit => visit.id === flight.from);
    const upper = state.visits.slice(0, fromIndex + 1).map(visit => ({
        model: entityFor(state, visit).model,
        turn: contactTurn(state, visit),
    }));
    const source = state.entities.find(entity => entity.id === flight.from);
    const gapCells = Math.round(Math.hypot(...source.center_mm.slice(0, 2)
        .map((value, axis) => flight.receiverCenter_mm[axis] - value)) / 48);
    const receiver = state.visits[fromIndex + 1];
    const catchTurn = contactTurn(state, receiver);
    const head = upper.map(block => block.model + block.turn).join('-');
    return {head, upper, launch: upper.at(-1).model, start: upper[0].model, receiver: flight.receiverModel,
        gapCells, catchTurn, family: [head, 'gap' + gapCells, flight.receiverModel + catchTurn].join('/')};
}

export function alternateUpperFeeds(inventory, area, {additionalUpperCounts = []} = {}) {
    const modes = topGrooveModes().filter(mode => standard(mode.kind));
    const supports = supportVariants(inventory);
    const roots = [];
    const seen = new Set();
    const seeds = modes.filter(mode => mode.inormal[0] === 1 && inventory[mode.model] &&
        bearing(mode, 'bottom').passed);
    function append(state) {
        return alignedModes(state, modes).filter(proposal => !proposal.alreadyPlaced &&
            proposal.entity.center_mm[2] === 72 && boardContains(proposal.entity.center_mm, area))
            .map(({entity, visit}) => ({...state, entities: [...state.entities, entity], visits: [...state.visits, visit]}));
    }
    const portfolio = [];
    const oneBlock = [];
    for (const mode of seeds) {
        const start = {id: 'start', model: mode.model, r: mode.r, center_mm: station, quaternion_xyzw: mode.quaternion_xyzw};
        const visit = {id: start.id, input: mode.input, output: mode.output, kind: mode.kind, witness: mode.localPoints};
        const first = {entities: [start], visits: [visit], inventory};
        oneBlock.push(first);
        portfolio.push(...append(first));
    }
    const poseKey = state => stable(state.entities.map(entity => [entity.model, entity.center_mm, rotationId(entity)]));
    const seedThird = roundRobin(portfolio, state =>
        state.entities.map(entity => entity.model).join('-')).slice(0, 100);
    const threeBlock = seedThird.flatMap(append);
    portfolio.push(...threeBlock);
    if (additionalUpperCounts.includes(1)) portfolio.push(...oneBlock);
    if (additionalUpperCounts.includes(4)) {
        const fourthSeeds = roundRobin(threeBlock, state => state.entities.map(entity => entity.model).join('-')).slice(0, 140);
        portfolio.push(...fourthSeeds.flatMap(append));
    }
    for (const upper of portfolio) {
        const supported = withSupports(upper, supports);
        if (!supported) continue;
        const key = poseKey(supported);
        if (!seen.has(key)) roots.push(supported);
        seen.add(key);
    }
    return roots;
}

export function lowerSuccessors(state, area) {
    return groundSuccessors(state, area).filter(child => standard(child.visits.at(-1).kind));
}

export function shortDropSeeds(feeds, area, kit, limit, phase, {
    salt = '', feedLimit = Infinity, receiverKind, includeFixedHead = false,
    upperCount = phase === 'three-upper' ? 3 : 2, gap = phase === 'longer-gap' ? 2 : 1,
} = {}) {
    const matching = feeds.filter(feed => feed.visits.length === upperCount);
    const selectedFeeds = feedLimit >= matching.length ? matching : roundRobin(matching
        .map(feed => ({feed, rank: sha(salt + stable(feed.entities))}))
        .sort((a, b) => a.rank.localeCompare(b.rank)).map(item => item.feed),
    feed => entityFor(feed, feed.visits.at(-1)).model).slice(0, feedLimit);
    const groups = new Map();
    let actions = 0;
    for (const feed of selectedFeeds) for (const action of naturalDropActions(feed, area, {receiverKind})) {
        actions++;
        const structure = dropStructure(action.state, action.flight);
        if ((!includeFixedHead && structure.head === '2S-12S') || !standard(action.state.visits.at(-1).kind)) continue;
        if (structure.gapCells !== gap) continue;
        const bucket = groups.get(structure.family) ?? [];
        if (bucket.length >= 3) continue;
        bucket.push({...action, structure});
        groups.set(structure.family, bucket);
    }
    const options = [...groups.values()].flat().sort((a, b) => {
        const weight = ({structure}) => (['12', '11'].includes(structure.launch) ? 1 : 0) + (structure.catchTurn === 'S' ? 2 : 0)
            + (upperCount === 4 ? structure.upper.filter(block => block.turn === 'S').length : 0);
        return weight(b) - weight(a) ||
            sha(salt + 'coverage-short:' + a.flight.from + a.flight.to).localeCompare(sha(salt + 'coverage-short:' + b.flight.from + b.flight.to));
    });
    const byFamily = roundRobin(options, item => item.structure.family);
    const byHead = roundRobin(byFamily, item => item.structure.head);
    const byLaunch = roundRobin(byHead, item => item.structure.launch);
    const spread = receiverKind === 'quarter-arc'
        ? roundRobin(byLaunch, item => item.structure.receiver + item.structure.catchTurn) : byLaunch;
    const candidates = [];
    const used = new Map();
    const ids = new Set();
    for (const action of spread) {
        const {structure, flight} = action;
        const exits = used.get(structure.family) ?? new Set();
        if (exits.size >= 2) continue;
        const successors = lowerSuccessors(action.state, area);
        successors.sort((a, b) => {
            const weight = state => state.visits.at(-1).kind === 'quarter-arc' ? 0 : 1;
            return weight(a) - weight(b) || sha(a.visits.at(-1).id).localeCompare(sha(b.visits.at(-1).id));
        });
        for (const state of successors) {
            const exit = contactTurn(state, state.visits.at(-1));
            if (exits.has(exit)) continue;
            const candidate = closeRoute(state, area, kit, flight);
            if (!candidate || ids.has(candidate.scheme.scheme_id)) continue;
            ids.add(candidate.scheme.scheme_id);
            exits.add(exit);
            used.set(structure.family, exits);
            candidates.push({state, candidate, structure, flight, states: [state]});
            break;
        }
        if (candidates.length >= limit) break;
    }
    return {candidates, coverage: {upperFeeds: selectedFeeds.length, geometricallyProposed: actions,
        candidateFamilies: groups.size, phase, upperCount, gapCells: gap}};
}

const shapes = new Map();
export function continueDrop(seed, target, area, kit, nonce, seen, nodeLimit = 320) {
    const random = randomSource(nonce);
    let remaining = nodeLimit;
    function search(state, states) {
        if (remaining-- <= 0 || state.entities.length + 1 > target) return null;
        if (state.entities.length + 1 === target) {
            const turns = state.visits.slice(seed.structure.upper.length).map(visit => contactTurn(state, visit)).join('');
            const shape = seed.structure.family + '/' + turns;
            const quota = kit.id + '/' + shape;
            if ((shapes.get(quota) ?? 0) >= 2) return null;
            const candidate = closeRoute(state, area, kit, seed.flight);
            if (!candidate || seen.has(candidate.scheme.scheme_id)) return null;
            shapes.set(quota, (shapes.get(quota) ?? 0) + 1);
            return {candidate, state, states, flight: seed.flight, structure: seed.structure, shape};
        }
        const options = lowerSuccessors(state, area);
        const models = options.map(child => entityFor(child, child.visits.at(-1)).model);
        const ordered = options.map((child, index) => ({child, priority:
            -Math.log(Math.max(Number.MIN_VALUE, random())) * models.filter(model => model === models[index]).length}));
        ordered.sort((a, b) => a.priority - b.priority);
        for (const {child} of ordered) {
            if (remaining <= 0) break;
            const found = search(child, [...states, child]);
            if (found) return found;
        }
        return null;
    }
    return search(seed.state, seed.states);
}
