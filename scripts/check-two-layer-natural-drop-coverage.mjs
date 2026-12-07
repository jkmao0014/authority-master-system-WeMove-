import assert from 'node:assert/strict';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {gzipSync} from 'node:zlib';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {simulateDropBatch} from './lib/two-layer-natural-drop-batch.mjs';
import {alternateUpperFeeds, continueDrop, roundRobin, shortDropSeeds} from './lib/two-layer-natural-drop-coverage.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const load = file => JSON.parse(readFileSync(resolve(root, file), 'utf8'));
const run = process.argv[2] ?? 'v1';
assert(/^v[0-9]+$/.test(run));
const directory = resolve(root, 'output/two-layer-natural-drop-coverage', run);
const write = (name, data) => writeFileSync(resolve(directory, name + '.json'), JSON.stringify(data, null, 2) + '\n');
const {WTrack} = renderedCatalog();
const area = {cols: 12, rows: 12};
const engineHash = sha(readFileSync(resolve(root, 'apps/web/public/vendor/marble-sim.mjs')));
const previous = load('output/two-layer-natural-drop-long/v1/report.json');
assert.equal(engineHash, previous.engineHash);
const kit = WTrack.validateKitSnapshot(load('output/gnn-user-route-audit/v2/source-scheme.json').kit);
const inventory = Object.fromEntries(kit.data.items.map(item => [item.definition.model_id.split('/').at(-1), item.quantity]));
assert.deepEqual(inventory, previous.inventory);

const entries = new Map();
const measured = new Map();
const clockChecked = new Map();
const search = [];
const seed = run === 'v1' ? 20261122 : 20261123;
const defaultClock = 3840;

const archiveOnly = process.argv.includes('--archive');
const saved = process.argv.includes('--resume') || archiveOnly ? load(resolve(directory, 'report.json')) : null;
if (archiveOnly) assert.equal(saved.stage, 'finished');
if (saved) {
    assert.equal(saved.engineHash, engineHash);
    assert.equal(saved.kit.sha256, kit.sha256);
    assert(saved.scope.startsWith('Random 01, two or three upper blocks'));
}
const knownDefaults = new Map((saved?.defaultResults ?? []).map(row => [row.id, row]));
const knownClocks = new Map((saved?.clockChecked ?? []).map(row => [row.id, row]));

async function measureDefault(batch, title) {
    const pending = batch.filter(entry => {
        const id = entry.candidate.scheme.scheme_id;
        const cached = knownDefaults.get(id);
        if (!cached || cached.phase !== entry.phase || cached.structure.family !== entry.structure.family
            || cached.count !== entry.candidate.scheme.instances.length) return true;
        measured.set(id, cached);
        return false;
    });
    if (archiveOnly) assert.equal(pending.length, 0, 'Saved coverage observation missing');
    await simulateDropBatch(pending, [defaultClock], engineHash, title, record);
}

function register(entry, phase) {
    const scheme = entry.candidate.scheme;
    if (entries.has(scheme.scheme_id)) return false;
    assert(WTrack.simulationReady(scheme).ready);
    assert.equal(scheme.kit.sha256, kit.sha256);
    assert.equal(new Set(scheme.instances.map(instance => instance.position_m.join(','))).size, scheme.instances.length);
    assert.deepEqual([...new Set(scheme.instances.map(instance => instance.position_m[2]))].sort(), [0.024, 0.072]);
    scheme.name = '随机01 · 扩展二层结构 · ' + scheme.instances.length + '块';
    entries.set(scheme.scheme_id, {...entry, phase});
    return true;
}

function record(entry, [observation]) {
    const {candidate, structure, phase, shape} = entry;
    const id = candidate.scheme.scheme_id;
    const models = candidate.order.map(id => {
        const instance = candidate.scheme.instances.find(entity => entity.id === id);
        return candidate.scheme.definitions[instance.definition_ref].model_id.split('/').at(-1);
    });
    measured.set(id, {id, phase, count: candidate.scheme.instances.length, structure, shape, models, ...observation});
}

function advance(seeds, targets, attemptsPerTarget, phase) {
    const added = [];
    for (const target of targets) {
        let found = 0;
        for (let index = 0; index < attemptsPerTarget && seeds.length; index++) {
            const opening = seeds[index % seeds.length];
            const result = continueDrop(opening, target, area, kit,
                seed + target * 397 + index * 239 + (phase === 'feedback' ? 100000 : 0), entries);
            if (!result || !register(result, phase)) continue;
            added.push(entries.get(result.candidate.scheme.scheme_id));
            found++;
        }
        search.push({phase, target, attempts: seeds.length ? attemptsPerTarget : 0, candidates: found});
    }
    return added;
}

const byScore = (a, b) => Number(b.passed) - Number(a.passed) || b.covered - a.covered
    || (b.time_s ?? 0) - (a.time_s ?? 0) || a.id.localeCompare(b.id);
const byId = (a, b) => a.id.localeCompare(b.id);
const openingDiversity = rows => roundRobin(roundRobin(rows, row => row.structure.family), row => row.structure.head);
const shortPassed = () => [...measured.values()].filter(row => row.phase === 'opening' && row.passed).sort(byScore);
const longRows = () => [...measured.values()].filter(row => row.phase !== 'opening').sort(byScore);

function feedbackSeeds() {
    const seen = new Set();
    const selected = [];
    for (const row of openingDiversity(longRows())) {
        const entry = entries.get(row.id);
        // Keep at least one free placement before MK and preserve only observed contacts.
        const upperBound = Math.min(row.covered, 11);
        const state = entry.states.filter(state => state.visits.length <= upperBound).at(-1);
        if (!row.observedDrop || !state || state.visits.length < 5) continue;
        const key = state.entities.map(entity => entity.id).join('/');
        if (seen.has(key)) continue;
        seen.add(key);
        selected.push({...entry, state,
            states: entry.states.filter(entryState => entryState.visits.length <= state.visits.length)});
        if (selected.length >= 14) break;
    }
    return selected;
}

function recordClocks(entry, [coarse, fine]) {
    const row = measured.get(entry.candidate.scheme.scheme_id);
    const clocks = [coarse, row, fine];
    const allPassed = clocks.every(clock => clock.passed);
    const times = clocks.map(clock => clock.time_s);
    const spread = allPassed ?
        (Math.max(...times) - Math.min(...times)) / (times.reduce((sum, time) => sum + time, 0) / times.length) : null;
    clockChecked.set(row.id, {id: row.id, allPassed, spread,
        timingQualified: spread !== null && spread <= .05, clocks});
}

function snapshot(stage, examples = []) {
    if (archiveOnly) return;
    write('report', {stage, engineHash, kit: {name: kit.name, sha256: kit.sha256, inventory},
        scope: 'Random 01, two or three upper blocks, original bearings and stock, one natural drop, planar lower continuation. Bounded search. Rotations and support variants alone do not create new families.',
        oldUpperHead: '2S-12S', phases: search, examples,
        defaultResults: [...measured.values()].sort(byId), clockChecked: [...clockChecked.values()].sort(byId)});
}

mkdirSync(directory, {recursive: true});
const feeds = alternateUpperFeeds(inventory, area);
console.log('已枚举带支撑的不同上层摆法 ' + feeds.length);
const openings = [];
for (const [phase, limit] of [['new-heads', 56], ['three-upper', 24], ['longer-gap', 18]]) {
    const batch = shortDropSeeds(feeds, area, kit, limit, phase);
    search.push({...batch.coverage, candidates: batch.candidates.length});
    for (const entry of batch.candidates) {
        if (register(entry, 'opening')) openings.push(entries.get(entry.candidate.scheme.scheme_id));
    }
    console.log(phase + '：静态候选 ' + batch.candidates.length);
}
assert(openings.length > 0);
snapshot('openings-generated');
await measureDefault(openings, '上层与落点筛查');
snapshot('openings-measured');

const starts = openingDiversity(shortPassed()).map(row => entries.get(row.id));
console.log('可用于延长的已跑通开局 ' + starts.length);
const initial = advance(starts, [12, 13, 14, 15, 16], 18, 'extend');
await measureDefault(initial, '长轨道｜首轮');
snapshot('long-first-pass');

const feedback = advance(feedbackSeeds(), [12, 14, 15, 16], 10, 'feedback');
await measureDefault(feedback, '长轨道｜沿实际通过的前段继续');
snapshot('long-default-finished');

const features = [
    {phase: 'cover-far-landing', match: row => row.structure.gapCells === 2, minimum: 12},
    {phase: 'cover-three-upper', match: row => row.structure.upper.length === 3, minimum: 14},
];
for (const feature of features) {
    if (longRows().some(row => row.passed && row.count >= feature.minimum && feature.match(row))) continue;
    const openings = openingDiversity(shortPassed().filter(feature.match));
    const roots = openings.map(row => entries.get(row.id));
    const targetBatch = advance(roots, [12, 14, 15], 8, feature.phase);
    await measureDefault(targetBatch, '补测｜' + feature.phase);
    snapshot('targeted-coverage');
}

const groupOrder = (a, b) => b.count - a.count || b.time_s - a.time_s || a.id.localeCompare(b.id);
const passed = longRows().filter(row => row.passed).sort(groupOrder);
const finalists = [...new Map([...openingDiversity(passed).slice(0, 18), ...passed.slice(0, 4)]
    .map(row => [row.id, entries.get(row.id)])).values()];
const unchecked = finalists.filter(entry => {
    const id = entry.candidate.scheme.scheme_id;
    if (!knownClocks.has(id)) return true;
    clockChecked.set(id, knownClocks.get(id));
    return false;
});
if (archiveOnly) assert.equal(unchecked.length, 0);
await simulateDropBatch(unchecked, [1920, 7680], engineHash, '跨步长复核', recordClocks);
const confirmed = passed.filter(row => clockChecked.get(row.id)?.allPassed);
const candidates = openingDiversity([...confirmed, ...passed.filter(row => !clockChecked.get(row.id)?.allPassed)]);

const examples = [];
for (const row of candidates.slice(0, 8)) {
    const scheme = entries.get(row.id).candidate.scheme;
    const file = 'case-' + String(examples.length + 1).padStart(2, '0');
    if (!archiveOnly) write(file, scheme);
    examples.push({file: file + '.json', id: row.id, count: row.count, structure: row.structure,
        defaultSeconds: row.time_s, clocks: clockChecked.get(row.id)?.clocks.map(clock => clock.time_s) ?? null,
        allClocks: clockChecked.get(row.id)?.allPassed ?? null,
        timingQualified: clockChecked.get(row.id)?.timingQualified ?? null});
}
const samples = [...measured.values()].map(observation => {
    const {id, phase, count, structure, shape} = observation;
    const {candidate, state, flight} = entries.get(id);
    return {id, phase, count, structure, shape, observation, kit: '01', engineHash,
        scheme: candidate.scheme, order: candidate.order, flight,
        visits: [...state.visits, {id: candidate.scheme.finish.instance_id, input: candidate.scheme.finish.port_id}]};
});
if (saved && archiveOnly) assert.equal(samples.length, saved.defaultResults.length);
writeFileSync(resolve(directory, 'samples.jsonl.gz'), gzipSync(samples.map(row => JSON.stringify(row)).join('\n') + '\n'));
snapshot('finished', examples);
console.log('最终通过结构数 ' + new Set(passed.map(row => row.structure.family)).size + '，结果 ' + directory);
