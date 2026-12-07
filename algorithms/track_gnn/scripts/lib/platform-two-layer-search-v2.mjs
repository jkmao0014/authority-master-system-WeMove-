import {alignedModes} from './rendered-forward-pose3d-v3.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {decisionInput, stateKey} from './rendered-pose3d-search-v1.mjs';
import {sha, stable} from './platform-simulation.mjs';
import {closeRoute, fitsStock, groundSuccessors, naturalDropActions, supportVariants,
    topGrooveModes, withSupports} from './two-layer-natural-drop.mjs';
import {CANDIDATE_LIMIT, searchKit} from './platform-two-layer-v2.mjs';

const standardMode = kind => kind === 'straight' || kind === 'quarter-arc';
const inBounds = ([x, y], {cols, rows}) => x >= 24 && x <= cols * 48 - 24 && y <= -24 && y >= 24 - rows * 48;

function grouped(items, key) {
    const groups = new Map();
    for (const item of items) {
        const id = key(item);
        if (!groups.has(id)) groups.set(id, []);
        groups.get(id).push(item);
    }
    return [...groups.values()];
}

function interleave(groups, maximum = Infinity) {
    const rows = [];
    const height = Math.max(0, ...groups.map(group => group.length));
    for (let index = 0; index < height; index++) {
        for (const group of groups) {
            if (rows.length === maximum) return rows;
            if (group[index]) rows.push(group[index]);
        }
    }
    return rows;
}

function openingStates(input, modes, supports) {
    const {cols, rows, nativeInventory: inventory, startModel, seed} = input;
    const center = [Math.floor(cols / 2) * 48 + 24, -Math.floor(rows / 2) * 48 - 24, 72];
    const modesBySeed = modes.filter(mode => mode.inormal[0] === 1
        && (startModel === 'auto' || startModel === mode.model + '.glb')
        && bearing(mode, 'bottom').passed)
        .map(mode => ({mode, order: sha(stable([seed, mode.id]))})).sort((a, b) => a.order.localeCompare(b.order));
    const openings = new Map();
    for (const {mode} of modesBySeed) {
        const start = {id: 'start', model: mode.model, center_mm: center, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
        const visit = {id: start.id, input: mode.input, output: mode.output, kind: mode.kind, witness: mode.localPoints};
        const state = withSupports({entities: [start], visits: [visit], inventory}, supports);
        if (state) openings.set(stateKey(state), {state, flight: null, upperCount: 1});
    }
    return interleave(grouped([...openings.values()], row => row.state.entities[0].model));
}

function upperExtensions(state, area, modes, supports) {
    return alignedModes(state, modes).filter(({entity, alreadyPlaced}) => !alreadyPlaced &&
        entity.center_mm[2] === 72 && inBounds(entity.center_mm, area) && bearing(entity, 'bottom').passed)
        .flatMap(({entity, visit}) => {
            const available = supports.filter(support => fitsStock([...state.entities, entity, support], state.inventory));
            const single = withSupports({entities: [entity], visits: [visit], inventory: state.inventory}, available);
            if (!single) return [];
            const support = {...single.entities[1], id: entity.id + '-bearing'};
            return [{...state, entities: [...state.entities, entity, support], visits: [...state.visits, visit]}];
        });
}

function nextStates(row, area, modes, supports) {
    const {state, flight, upperCount} = row;
    if (flight) {
        return groundSuccessors(state, area).filter(child => standardMode(child.visits.at(-1).kind)
            && child.entities.length < 16 && fitsStock(child.entities, state.inventory))
            .map(child => ({state: child, flight, upperCount, receiverKind: row.receiverKind}));
    }
    const drops = ['straight', 'quarter-arc'].flatMap(receiverKind =>
        naturalDropActions(state, area, {receiverKind}).filter(child => child.state.entities.length < 16)
            .map(child => ({...child, upperCount, receiverKind})));
    if (upperCount === 4) return drops;
    return [...drops, ...upperExtensions(state, area, modes, supports)
        .filter(child => child.entities.length < 15).map(child => ({state: child, flight: null, upperCount: upperCount + 1}))];
}

function actionInput(before, after) {
    const existing = new Set(before.entities.map(entity => entity.id));
    const newEntities = after.entities.filter(entity => !existing.has(entity.id));
    return {kind: 'action', input: decisionInput(before, {
        kind: newEntities.length ? 'place-with-bearing-prerequisites' : 'visit-preplaced-entity',
        newEntities, visit: after.visits.at(-1),
    })};
}

function descendingScore(a, b) {
    return b.prediction.score - a.prediction.score || a.key.localeCompare(b.key);
}

function finalists(rows) {
    const sorted = [...rows].sort(descendingScore);
    const distinct = new Map();
    const add = row => {if (row && distinct.size < CANDIDATE_LIMIT) distinct.set(row.key, row);};
    sorted.slice(0, 3).forEach(add);
    add([...sorted].sort((a, b) => b.candidate.plan.visits.length - a.candidate.plan.visits.length || descendingScore(a, b))[0]);
    for (const group of grouped(sorted, row => row.upperCount + ':' + row.receiverKind)) add(group[0]);
    sorted.forEach(add);
    return [...distinct.values()];
}

export async function searchTwoLayer(input, score, progress = () => {}, screen) {
    const modes = topGrooveModes().filter(mode => standardMode(mode.kind));
    const supports = supportVariants(input.nativeInventory);
    const roots = openingStates(input, modes, supports);
    const kit = searchKit(input.nativeInventory);
    const complete = new Map();
    const diagnostics = {budget: input.budget, beamWidth: input.beamWidth, roots: roots.length,
        expanded: 0, scoredActions: 0, completeLayouts: 0, candidateLimit: CANDIDATE_LIMIT};
    let front = roots;
    let depth = 0;
    while (front.length && diagnostics.expanded < input.budget) {
        // Keep expansion capacity for extensions after a completed short route first appears.
        const perDepth = Math.max(4, Math.floor(input.budget / 10));
        const batch = front.slice(0, Math.min(depth === 0 ? perDepth * 2 : perDepth, input.budget - diagnostics.expanded));
        diagnostics.expanded += batch.length;
        const children = new Map();
        for (const row of batch) {
            if (row.flight) {
                const candidate = closeRoute(row.state, input, kit, row.flight);
                if (candidate) {
                    const route = staticRoute(candidate, input.nativeInventory);
                    const key = sha(stable(route));
                    complete.set(key, {key, candidate, route, upperCount: row.upperCount, receiverKind: row.receiverKind});
                }
            }
            for (const child of nextStates(row, input, modes, supports)) {
                const key = stateKey(child.state);
                if (!children.has(key)) children.set(key, {...child, key, action: actionInput(row.state, child.state)});
            }
        }
        const items = [...children.values()];
        const scores = await score(items.map(row => row.action));
        diagnostics.scoredActions += scores.length;
        const ranked = items.map((row, index) => ({...row, prediction: scores[index]})).sort(descendingScore);
        const groups = grouped(ranked, row => row.flight ? row.upperCount + ':' + row.receiverKind : 'upper');
        front = interleave(screen ? await screen(groups, input.beamWidth) : groups.map(group => group.slice(0, input.beamWidth)));
        progress({phase: 'two-layer-search', depth, expanded: diagnostics.expanded,
            scoredActions: diagnostics.scoredActions, completeLayouts: complete.size});
        depth++;
    }
    const rows = [...complete.values()];
    diagnostics.completeLayouts = rows.length;
    const scores = await score(rows.map(row => ({kind: 'route', input: row.route})));
    return {diagnostics, entries: finalists(rows.map((row, index) => ({...row, prediction: scores[index]})))};
}
