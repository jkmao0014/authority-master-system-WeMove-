import assert from 'node:assert/strict';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {gzipSync} from 'node:zlib';
import {simulateDropBatch} from './lib/two-layer-natural-drop-batch.mjs';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {randomSource} from './lib/single-layer-long-sampler.mjs';
import {
    closeRoute, groundSuccessors, naturalDropActions, upperFeed,
} from './lib/two-layer-natural-drop.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const load = file => JSON.parse(readFileSync(resolve(root, file), 'utf8'));
const variant = process.argv.slice(2).find(arg => !arg.startsWith('--')) ?? 'v1';
const archiveOnly = process.argv.includes('--archive');
assert(/^v[0-9]+$/.test(variant));
const directory = resolve(root, 'output/two-layer-natural-drop-long', variant);
const write = (name, value) => writeFileSync(resolve(directory, name + '.json'), JSON.stringify(value, null, 2) + '\n');
const {WTrack} = renderedCatalog();
const area = {cols: 12, rows: 12};
const defaultClock = 3840;
const extraClocks = [1920, 7680];
const engineHash = sha(readFileSync(resolve(root, 'apps/web/public/vendor/marble-sim.mjs')));
const saved = archiveOnly ? load(resolve(directory, 'report.json')) : null;
if (saved) {assert.equal(saved.stage, 'finished');assert.equal(saved.engineHash, engineHash);}
const known = new Map((saved?.defaultResults ?? []).map(row => [row.id, row]));
const previous = load('output/two-layer-natural-drop/v1/report.json');
const hand = load('output/gnn-user-route-audit/v2/source-scheme.json');
const kit = WTrack.validateKitSnapshot(hand.kit);
const inventory = previous.kits.find(item => item.kit === '01').inventory;
assert.deepEqual(inventory,
    Object.fromEntries(kit.data.items.map(item => [item.definition.model_id.split('/').at(-1), item.quantity])));
const baseline = previous.kits.find(item => item.kit === '01').validation.filter(item => item.allClocksPassed);
const priorSchemes = new Set(baseline.map(item => load('output/two-layer-natural-drop/v1/' + item.filename).scheme_id));

const modelOf = (scheme, id) => {
    const instance = scheme.instances.find(entity => entity.id === id);
    return scheme.definitions[instance.definition_ref].model_id.split('/').at(-1);
};
const bodyCounts = scheme => Object.fromEntries(Object.keys(inventory).map(model => [
    model, scheme.instances.filter(entity => scheme.definitions[entity.definition_ref].model_id === 'rendered/' + model).length,
]));

const feed = upperFeed(inventory, area);
assert(feed);
const roots = [];
for (const action of naturalDropActions(feed, area)) {
    for (const state of groundSuccessors(action.state, area)) {
        const prior = closeRoute(state, area, kit, action.flight);
        if (prior && priorSchemes.has(prior.scheme.scheme_id)) roots.push({state, flight: action.flight});
    }
}
assert.equal(new Set(roots.map(seed => seed.state.entities.map(entity => entity.id).join(','))).size, 6);

const candidatePool = new Map();
const abstractShapes = new Map();
const generation = [];
const defaultRows = new Map();
const checked = new Map();
const makeKey = (state, flight) => stable([flight.receiverModel, state.visits.slice(2).map(visit =>
    state.entities.find(entity => entity.id === visit.id).center_mm)]);
const successors = state => groundSuccessors(state, area).filter(child =>
    ['straight', 'quarter-arc'].includes(child.visits.at(-1).kind));

function findCompletion(seed, target, nonce, nodeLimit, phase) {
    const random = randomSource(nonce);
    let budget = nodeLimit;
    function visit(state, lineage) {
        if (budget-- <= 0) return null;
        if (state.entities.length + 1 >= target) {
            const distinctShape = makeKey(state, seed.flight);
            if ((abstractShapes.get(distinctShape) ?? 0) >= 3) return null;
            const candidate = closeRoute(state, area, kit, seed.flight);
            if (!candidate || candidatePool.has(candidate.scheme.scheme_id)) return null;
            assert.equal(candidate.scheme.instances.length, target);
            assert(WTrack.simulationReady(candidate.scheme).ready);
            abstractShapes.set(distinctShape, (abstractShapes.get(distinctShape) ?? 0) + 1);
            candidate.scheme.name = '随机01 · 二层自动延长 · ' + target + '块';
            const entry = {candidate, states: lineage, flight: seed.flight, phase};
            candidatePool.set(candidate.scheme.scheme_id, entry);
            return entry;
        }

        const next = successors(state);
        const copies = new Map();
        for (const child of next) {
            const part = child.entities.find(entity => entity.id === child.visits.at(-1).id);
            copies.set(part.model, (copies.get(part.model) ?? 0) + 1);
        }
        const ordered = next.map(child => {
            const part = child.entities.find(entity => entity.id === child.visits.at(-1).id);
            return {child, rank: -Math.log(Math.max(Number.MIN_VALUE, random())) * copies.get(part.model)};
        }).sort((a, b) => a.rank - b.rank);
        for (const {child} of ordered) {
            if (budget <= 0) break;
            const entry = visit(child, [...lineage, child]);
            if (entry) return entry;
        }
        return null;
    }
    return visit(seed.state, seed.states ?? [seed.state]);
}

function generate(seeds, target, wanted, phase, seedOffset) {
    const picks = [];
    let attempts = 0;
    while (picks.length < wanted && attempts < wanted * 6) {
        const seed = seeds[attempts % seeds.length];
        const candidate = findCompletion(seed, target, seedOffset + attempts * 197, 300, phase);
        if (candidate) picks.push(candidate);
        attempts++;
    }
    generation.push({phase, target, wanted, attempts, candidates: picks.length});
    return picks;
}

async function measureDefault(entries, title) {
    if (!archiveOnly) {await simulateDropBatch(entries, [defaultClock], engineHash, title, collectDefault);return;}
    for (const entry of entries) {
        const id = entry.candidate.scheme.scheme_id, row = known.get(id);
        assert(row && row.count === entry.candidate.scheme.instances.length && row.phase === entry.phase, 'Saved fixed-opening observation missing: ' + id);
        defaultRows.set(id, row);
    }
}

const countFor = row => row.count;
function collectDefault(entry, [result]) {
    const {candidate} = entry;
    const id = candidate.scheme.scheme_id;
    defaultRows.set(id, {id, count: candidate.scheme.instances.length, phase: entry.phase,
        models: candidate.order.map(id => modelOf(candidate.scheme, id)),
        receiver: candidate.flight.receiverModel, ...result});
}

function compareQuality(a, b) {
    return Number(b.passed) - Number(a.passed) || b.covered - a.covered || b.count - a.count
        || (b.time_s ?? 0) - (a.time_s ?? 0) || a.id.localeCompare(b.id);
}

function keepPrefix(row, target) {
    const entry = candidatePool.get(row.id);
    const limit = Math.min(row.covered, target - 3, row.count - 3);
    const reached = entry.states.filter(state => state.visits.length <= limit).at(-1);
    if (!reached || reached.visits.length < 5) return null;
    return {state: reached, flight: entry.flight,
        states: entry.states.filter(state => state.visits.length <= reached.visits.length)};
}

function selectedForClocks(rows) {
    const chosen = new Map();
    const passes = rows.filter(row => row.passed);
    const longest = Math.max(...passes.map(countFor));
    for (const count of [...new Set(passes.map(countFor))]) {
        const group = passes.filter(row => row.count === count);
        const fastest = [...group].sort((a, b) => b.time_s - a.time_s);
        const different = new Map();
        for (const row of fastest) if (!different.has(row.receiver)) different.set(row.receiver, row);
        for (const row of [...new Set([...fastest.slice(0, 6), ...different.values()])].slice(0, count >= longest - 1 ? 11 : 5)) {
            chosen.set(row.id, candidatePool.get(row.id));
        }
    }
    return [...chosen.values()];
}

function collectClocks(entry, probes) {
    const {candidate} = entry;
    const row = defaultRows.get(candidate.scheme.scheme_id);
    const results = [probes[0], row, probes[1]];
    const allPassed = results.every(result => result.passed);
    const times = results.map(result => result.time_s);
    const spread = allPassed ?
        (Math.max(...times) - Math.min(...times)) / (times.reduce((sum, time) => sum + time, 0) / times.length) : null;
    checked.set(row.id, {id: row.id, count: row.count, models: row.models, allPassed, spread,
        timingQualified: spread !== null && spread <= 0.05,
        clocks: results, usage: bodyCounts(candidate.scheme)});
}

function snapshot(stage) {
    if (archiveOnly) return;
    write('report', {stage, engineHash, inventory, generation,
        scope: 'Bounded continuation of previously validated fixed upper launch and lower catch. No reference tail or GNN is used.',
        priorShort: {totalBlocks: 7, uniquePassed: baseline.length},
        handReference: {totalBlocks: 14, clocks: previous.reference.results,
            timingSpread: previous.reference.relativeSpread},
        defaultResults: [...defaultRows.values()].sort((a, b) => a.id.localeCompare(b.id)),
        clockChecked: [...checked.values()].sort((a, b) => a.id.localeCompare(b.id))});
}

mkdirSync(directory, {recursive: true});
const seedOffset = variant === 'v1' ? 20261120 : 20261121;
const initial = [10, 12, 14, 15, 16].flatMap(target => generate(roots, target, 18, 'inventory-search', seedOffset + target * 1531));
snapshot('generated');
console.log('固定开局的延长候选 ' + initial.length);
await measureDefault(initial, '默认仿真｜首批');
snapshot('first-batch');

const sorted = [...defaultRows.values()].sort(compareQuality);
const feedback = [14, 15, 16].flatMap(target => {
    const starts = new Map();
    for (const row of sorted) {
        const seed = keepPrefix(row, target);
        if (!seed) continue;
        const key = makeKey(seed.state, seed.flight);
        if (!starts.has(key)) starts.set(key, seed);
        if (starts.size >= 10) break;
    }
    const seeds = [...starts.values(), ...roots];
    return generate(seeds, target, 14, 'extend-observed-prefix', seedOffset + target * 1933);
});
await measureDefault(feedback, '默认仿真｜根据接触记录续搭');
snapshot('default-finished');
const rows = [...defaultRows.values()].sort(compareQuality);
const shortlist = selectedForClocks(rows);
if (archiveOnly) {
    for (const row of saved.clockChecked) checked.set(row.id, row);
    assert(shortlist.every(entry => checked.has(entry.candidate.scheme.scheme_id)));
} else await simulateDropBatch(shortlist, extraClocks, engineHash, '额外步长复核', collectClocks);
const samples = rows.map(observation => {
    const {id, phase, count} = observation;
    const {candidate, states, flight} = candidatePool.get(id);
    return {id, phase, count, observation, kit: '01', engineHash, scheme: candidate.scheme, order: candidate.order, flight,
        visits: [...states.at(-1).visits, {id: candidate.scheme.finish.instance_id, input: candidate.scheme.finish.port_id}]};
});
if (archiveOnly) assert.equal(samples.length, saved.defaultResults.length);
writeFileSync(resolve(directory, 'samples.jsonl.gz'), gzipSync(samples.map(row => JSON.stringify(row)).join('\n') + '\n'));
snapshot('finished');

const accepted = [...checked.values()].filter(row => row.allPassed);
const nominal = rows.filter(row => row.passed);
function exportChoice(label, row) {
    if (!row) return;
    const scheme = candidatePool.get(row.id).candidate.scheme;
    assert(WTrack.simulationReady(scheme).ready);
    if (!archiveOnly) write(label, scheme);
    console.log(label + ' ' + row.id + ' ' + row.count + '块');
}
exportChoice('longest-three-clocks', [...accepted].sort((a, b) => b.count - a.count || a.spread - b.spread)[0]);
exportChoice('fastest-three-clocks', [...accepted].sort((a, b) => b.clocks[1].time_s - a.clocks[1].time_s)[0]);
exportChoice('longest-default', [...nominal].sort((a, b) => b.count - a.count || b.time_s - a.time_s)[0]);
exportChoice('fastest-default', [...nominal].sort((a, b) => b.time_s - a.time_s)[0]);
console.log('结果已写入 ' + directory);
