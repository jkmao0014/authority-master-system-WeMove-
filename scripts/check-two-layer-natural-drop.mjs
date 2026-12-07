import assert from 'node:assert/strict';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {alignedModes} from '../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {I} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {clockEngine} from './lib/single-layer-clock-check.mjs';
import {completeNaturalDrop, naturalDropActions, topGrooveModes, upperFeed} from './lib/two-layer-natural-drop.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const load = path => JSON.parse(readFileSync(resolve(root, path), 'utf8'));
const directory = resolve(root, 'output/two-layer-natural-drop/v1');
const save = (name, data) => writeFileSync(resolve(directory, name + '.json'), JSON.stringify(data, null, 2) + '\n');
const {WTrack} = renderedCatalog();
const area = {cols: 12, rows: 12};
const clocks = [1920, 3840, 7680];
const engineHash = sha(readFileSync(resolve(root, 'apps/web/public/vendor/marble-sim.mjs')));
const ball = {radius_m: 0.008, initial_speed_mps: 0.85, friction: 0.2, restitution: 0.05};
const simulations = new Map();

async function simulate(candidate, frequency) {
    const {scheme, flight, order} = candidate;
    const {canonical, originalSHA256} = await clockEngine(frequency);
    assert.equal(originalSHA256, engineHash);
    assert.deepEqual(scheme.ball, ball);
    const key = stable([scheme.instances, scheme.definitions, scheme.start, scheme.finish, flight.from, flight.to, order, frequency]);
    if (simulations.has(key)) return simulations.get(key);
    const scene = WTrack.check(scheme);
    const endpoints = {
        start: WTrack.endpoint(scheme, scheme.start),
        finish: WTrack.endpoint(scheme, scheme.finish),
        route: scene.route,
        connected: scene.connected,
    };
    const firstContact = new Map();
    const simulation = await canonical.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, frame => {
        for (const id of frame.contacts) if (!firstContact.has(id)) firstContact.set(id, frame.t);
    });
    assert.deepEqual(simulation.gravity_mps2, [0, 0, -9.81]);
    const time_s = simulation.goal_reached_at_s;
    const observedOrder = [...firstContact].filter(([, t]) => time_s === null || t <= time_s).map(([id]) => id);
    const observedDrop = simulation.transitions.find(event => event.kind === 'free_flight' &&
        event.from_instance === flight.from && event.to_instance === flight.to && event.drop_m >= 0.024 &&
        (time_s === null || event.end_s <= time_s));
    const groundBeforeGoal = Boolean(simulation.first_ground_contact &&
        (time_s === null || simulation.first_ground_contact.t <= time_s));
    const reached = simulation.reached && simulation.goal_event?.kind === 'mesh-basin-floor-contact' &&
        simulation.goal_event.instance_id === scheme.finish.instance_id;
    const ordered = stable(observedOrder) === stable(order);
    const result = {frequency, passed: Boolean(reached && observedDrop && ordered && !groundBeforeGoal),
        reached, time_s, groundBeforeGoal, ordered, observedOrder, observedDrop: observedDrop ?? null,
        termination: simulation.termination.cause};
    simulations.set(key, result);
    return result;
}

async function evaluate(candidate) {
    const results = [];
    for (const clock of clocks) results.push(await simulate(candidate, clock));
    const allClocksPassed = results.every(result => result.passed);
    const times = results.map(result => result.time_s);
    const relativeSpread = allClocksPassed ?
        (Math.max(...times) - Math.min(...times)) / (times.reduce((sum, time) => sum + time, 0) / times.length) : null;
    return {allClocksPassed, relativeSpread, withinFivePercent: relativeSpread !== null && relativeSpread <= 0.05,
        results};
}

const modelOf = (scheme, id) => scheme.definitions[scheme.instances.find(instance => instance.id === id).definition_ref].model_id.split('/').at(-1);

function distinctCandidates(items) {
    return [...new Map(items.map(item => [stable([item.scheme.scheme_id, item.order]), item])).values()];
}

function firstPer(items, group) {
    const seen = new Set();
    return items.filter(item => {
        const key = group(item);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
    });
}

async function checkKit(item, reference) {
    const code = String(item.number).padStart(2, '0');
    const kitFile = load('output/block-kits/2026-11-04/random-' + code + '-rendered.json');
    const kit = WTrack.freezeKit({id: item.kitId, name: kitFile.name, version: item.kitVersion, data: kitFile.data, status: 'active'});
    const inventory = Object.fromEntries(kit.data.items.map(entry =>
        [entry.definition.model_id.split('/').at(-1), entry.quantity]));
    assert.deepEqual(inventory, Object.fromEntries(Object.entries(item.input.inventory)
        .map(([key, quantity]) => [key.replace('.glb', ''), quantity])));
    const feed = upperFeed(inventory, area);
    assert(feed);

    const proposed = naturalDropActions(feed, area);
    const receiverModels = [...new Set(proposed.map(action => action.flight.receiverModel))].sort((a, b) => Number(a) - Number(b));
    assert(!naturalDropActions({...feed, inventory: {...inventory, '4': 0}}, area)
        .some(action => action.flight.receiverModel === '4'));
    assert.equal(receiverModels.includes('12'), inventory['12'] > 1);

    const aligned = alignedModes(feed, topGrooveModes());
    const handReceiver = reference.scheme.instances.find(instance => instance.id === reference.flight.to);
    const handStart = reference.scheme.instances.find(instance => instance.id === reference.scheme.start.instance_id);
    const feedStart = feed.entities.find(entity => entity.id === feed.visits[0].id);
    const translatedCenter = handReceiver.position_m.map((value, axis) =>
        Math.round((value - handStart.position_m[axis]) * 1000) + feedStart.center_mm[axis]);
    const matchesHandReceiver = action => action.flight.receiverModel === '4' &&
        stable(action.flight.receiverCenter_mm) === stable(translatedCenter) &&
        stable(action.state.entities.find(entity => entity.id === action.flight.to).r) === stable(I);
    assert(!aligned.some(action => action.entity.model === '4' &&
        stable(action.entity.center_mm) === stable(translatedCenter)));
    assert(proposed.some(matchesHandReceiver));
    const blockedUpper = [translatedCenter[0], translatedCenter[1], 72];
    assert.equal(naturalDropActions({...feed, entities: [...feed.entities, {center_mm: blockedUpper}]}, area).length, 0);

    const terminalOptions = {extraLowerBlocks: 0};
    const direct = distinctCandidates(proposed.flatMap(action => completeNaturalDrop(action, area, kit, terminalOptions)));
    const directPasses = [];
    const directRows = [];
    for (const candidate of direct) {
        const result = await simulate(candidate, 3840);
        directRows.push({schemeId: candidate.scheme.scheme_id, receiver: candidate.flight.receiverModel, ...result});
        if (result.passed) directPasses.push(candidate);
    }
    console.log('套装 ' + code + '：直接接终点 ' + directPasses.length + '/' + direct.length);

    function actionFor(candidate) {
        return proposed.find(action => action.flight === candidate.flight);
    }
    const representatives = firstPer(directPasses, candidate => candidate.flight.receiverModel);
    const handPass = directPasses.find(candidate => matchesHandReceiver(actionFor(candidate)));
    assert(handPass);
    const seeds = distinctCandidates([handPass, ...representatives]);
    const extended = distinctCandidates(seeds.flatMap(candidate => {
        const options = completeNaturalDrop(actionFor(candidate), area, kit)
            .filter(option => option.order.length === candidate.order.length + 1);
        // Cover several exit turns of the same lower block before reducing the portfolio.
        const turns = options.filter(option => modelOf(option.scheme, option.order.at(-2)) === '5');
        const alternatives = firstPer(options, option => modelOf(option.scheme, option.order.at(-2)));
        return [...turns, ...alternatives.filter(option => {
            const model = modelOf(option.scheme, option.order.at(-2));
            return model === candidate.flight.receiverModel || model === '9';
        })];
    }));
    const extendedPasses = [];
    const extendedRows = [];
    for (const candidate of extended) {
        const result = await simulate(candidate, 3840);
        extendedRows.push({schemeId: candidate.scheme.scheme_id, receiver: candidate.flight.receiverModel, ...result});
        if (result.passed) extendedPasses.push(candidate);
    }
    console.log('套装 ' + code + '：接收后继续一块 ' + extendedPasses.length + '/' + extended.length);

    const finalists = distinctCandidates([handPass, ...representatives, ...extendedPasses]);
    const validation = [];
    for (const candidate of finalists) {
        const measured = await evaluate(candidate);
        const filename = 'kit-' + code + '-' + candidate.scheme.scheme_id;
        if (measured.allClocksPassed) save(filename, candidate.scheme);
        validation.push({filename: measured.allClocksPassed ? filename + '.json' : null,
            flight: candidate.flight, used: candidate.scheme.instances.length,
            route: candidate.order.map(id => modelOf(candidate.scheme, id)), ...measured});
    }
    return {kit: code, inventory, alignedReproducesHandDrop: false, newActionReproducesHandDrop: true,
        proposedActions: proposed.length, receiverModels, directRows, extendedRows, validation};
}

mkdirSync(directory, {recursive: true});
const source = load('output/gnn-user-route-audit/v2/source-scheme.json');
const handSimulation = load('output/gnn-user-route-audit/v2/simulation-0.85.json');
const handFlight = handSimulation.transitions.find(event => event.kind === 'free_flight' &&
    modelOf(source, event.from_instance) === '12' && event.to_instance && event.to_instance !== 'ground' &&
    modelOf(source, event.to_instance) === '4');
assert(handFlight);
const reference = {scheme: source, flight: {from: handFlight.from_instance, to: handFlight.to_instance},
    order: handSimulation.visited_instances};
const referenceResult = await evaluate(reference);
assert(referenceResult.allClocksPassed);
console.log('手搭回归：三个步长都完整通过');

const kits = load('output/gnn-cache/v1/api-cases.json').filter(item => [1, 4, 8].includes(item.number));
assert.equal(kits.length, 3);
const report = {version: 1, scope: 'Offline proposal from a fixed upper feed followed by regular lower port joins',
    environment: {engineHash, ball, gravity_mps2: [0, 0, -9.81], clocks},
    reference: referenceResult, kits: []};
for (const kit of kits) {
    report.kits.push(await checkKit(kit, reference));
    report.uniqueSimulations = simulations.size;
    save('report', report);
}
assert(report.kits.every(kit =>
    kit.validation.some(result => result.allClocksPassed && result.flight.receiverModel === '4') &&
    kit.validation.some(result => result.allClocksPassed && result.flight.receiverModel !== '4')));
console.log('结果已写入 ' + directory);



