import assert from 'node:assert/strict';
import {existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {gunzipSync, gzipSync} from 'node:zlib';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {fitsStock} from './lib/two-layer-natural-drop.mjs';
import {archivedDropOpening, customStocks} from './lib/two-layer-custom-inventory.mjs';
import {simulateDropBatch} from './lib/two-layer-natural-drop-batch.mjs';
import {alternateUpperFeeds, continueDrop, roundRobin, shortDropSeeds} from './lib/two-layer-natural-drop-coverage.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const load = path => JSON.parse(readFileSync(resolve(root, path), 'utf8').replace(/^\uFEFF/, ''));
const supplement = process.argv.includes('--supplement');
const inventoryFlag = process.argv.indexOf('--inventory-file');
assert(inventoryFlag === -1 || process.argv[inventoryFlag + 1] && !process.argv[inventoryFlag + 1].startsWith('--'),
    '--inventory-file 需要库存 JSON 路径');
const custom = inventoryFlag !== -1;
assert(!custom || !supplement, '请分别运行自配库存和随机套装补样');
const wideUpper = process.argv.includes('--diverse-upper');
assert(!wideUpper || custom, '--diverse-upper 需要指定库存 JSON');
const customKits = custom ? customStocks(load(resolve(process.argv[inventoryFlag + 1]))) : [];
const defaultOnly = supplement || custom;
const customOutput = resolve(root, 'output/two-layer-custom-stock');
const directory = custom ? resolve(customOutput, (wideUpper ? 'v2-upper-' : 'v1-') + sha(stable(customKits.map(row => row.kit))).slice(0, 12))
    : resolve(root, 'output/two-layer-natural-drop-kits', supplement ? 'v2-supplement' : 'v1');
const materialize = process.argv.includes('--materialize');

const write = (name, value) => writeFileSync(resolve(directory, name + '.json'), JSON.stringify(value, null, 2) + '\n');
const {WTrack} = renderedCatalog();
const area = {cols: 12, rows: 12};
const defaultClock = 3840;
const engineHash = sha(readFileSync(resolve(root, 'apps/web/public/vendor/marble-sim.mjs')));
const historyFile = path => custom && !existsSync(resolve(root, path)) ? null : load(path);
const reference = historyFile('output/two-layer-natural-drop-coverage/v1/report.json');
if (reference) assert.equal(engineHash, reference.engineHash);
const cases = custom ? [] : load('output/gnn-cache/v1/api-cases.json');
if (!custom) assert.equal(cases.length, 12);
const sparseCodes = new Set(['06', '09', '11', '12']);
const priorCoverage = defaultOnly ? historyFile('output/two-layer-natural-drop-kits/v1/report.json') : null;
const fixedOpening = defaultOnly ? historyFile('output/two-layer-natural-drop-long/v1/report.json') : null;
const firstProbe = defaultOnly ? historyFile('output/two-layer-natural-drop/v1/report.json') : null;
const history = new Set(defaultOnly ? [
    ...(reference?.defaultResults ?? []).map(row => row.id),
    ...(priorCoverage?.kits ?? []).flatMap(kit => kit.rows.map(row => row.id)),
    ...(fixedOpening?.defaultResults ?? []).map(row => row.id),
    ...(firstProbe?.kits ?? []).flatMap(kit => [...kit.directRows, ...kit.extendedRows].map(row => row.schemeId)),
] : []);
const archivePath = resolve(root, 'output/two-layer-natural-drop-kits/v2-supplement/samples.jsonl.gz');
const archivedRows = custom && existsSync(archivePath)
    ? gunzipSync(readFileSync(archivePath)).toString('utf8').trim().split('\n').map(JSON.parse) : [];
if (custom) {
    for (const row of archivedRows) history.add(row.id);
    if (existsSync(customOutput)) for (const name of readdirSync(customOutput)) {
        const batch = resolve(customOutput, name);
        const reportPath = resolve(batch, 'report.json');
        if (batch === directory || !existsSync(reportPath)) continue;
        const report = load(reportPath);
        if (report.stage !== 'finished' || report.engineHash !== engineHash) continue;
        for (const kit of report.kits) for (const row of kit.rows) history.add(row.id);
    }
}
const newIds = new Set();
const frozenKits = custom ? customKits : (supplement ? cases : cases.slice(1)).map(row => {
    const code = String(row.number).padStart(2, '0');
    const source = load('output/block-kits/2026-11-04/random-' + code + '-rendered.json');
    const kit = WTrack.freezeKit({id: row.kitId, version: row.kitVersion, name: source.name, data: source.data, status: 'active'});
    const inventory = Object.fromEntries(kit.data.items.map(item => [item.definition.model_id.split('/').at(-1), item.quantity]));
    assert.deepEqual(inventory, Object.fromEntries(Object.entries(row.input.inventory).map(([model, n]) => [model.replace('.glb', ''), n])));
    return {code, kit, inventory};
});
const kits = frozenKits.map(row => ({...row, entries: new Map(), rows: new Map(), search: []}));

const physicalResults = new Map(), clocksChecked = new Map();
const saved = materialize ? load(resolve(directory, 'report.json')) : null;
if (saved) {
    assert.equal(saved.stage, 'finished');
    assert.equal(saved.frequency ?? defaultClock, defaultClock);
    assert.equal(saved.engineHash, engineHash);
    for (const kit of saved.kits) for (const row of kit.rows) {
        assert.equal(row.observation.frequency, defaultClock);
        physicalResults.set(row.key, new Map([[defaultClock, row.observation]]));
    }
    for (const [key, value] of Object.entries(saved.clockChecked ?? {})) {
        const observations = physicalResults.get(key);
        if (observations) for (const row of value.results) observations.set(row.frequency, row);
    }
}
const physicalKey = ({candidate: {scheme, order, flight}}) => sha(stable([scheme.instances, scheme.definitions, scheme.start, scheme.finish, scheme.ball,
    order, flight.from, flight.to]));
const byStrength = (a, b) => Number(b.observation.passed) - Number(a.observation.passed)
    || b.observation.covered - a.observation.covered || b.count - a.count
    || (b.observation.time_s ?? 0) - (a.observation.time_s ?? 0) || a.id.localeCompare(b.id);
const byResults = (a, b) => b.count - a.count || b.observation.time_s - a.observation.time_s || a.id.localeCompare(b.id);
const diversify = rows => roundRobin(roundRobin(rows, item => item.structure.family), item => item.structure.head);
const longPassed = kit => [...kit.rows.values()].filter(row => row.phase !== 'opening' && row.observation.passed).sort(byResults);

function register(kit, entry, phase) {
    const scheme = entry.candidate.scheme;
    if (kit.entries.has(scheme.scheme_id) || defaultOnly && (history.has(scheme.scheme_id) || newIds.has(scheme.scheme_id))) return null;
    assert.equal(scheme.kit.sha256, kit.kit.sha256);
    assert(WTrack.simulationReady(scheme).ready);
    assert.deepEqual([...new Set(scheme.instances.map(instance => instance.position_m[2]))].sort(), [0.024, 0.072]);
    assert.equal(new Set(scheme.instances.map(instance => instance.position_m.join(','))).size, scheme.instances.length);
    const usage = {};
    for (const instance of scheme.instances) {
        const model = scheme.definitions[instance.definition_ref].model_id.split('/').at(-1);
        usage[model] = (usage[model] ?? 0) + 1;
    }
    assert(fitsStock(entry.state.entities, kit.inventory));
    assert(Object.entries(usage).every(([model, quantity]) => quantity <= kit.inventory[model]));
    scheme.name = (custom ? kit.kit.name : '随机' + kit.code) + ' · 二层 · ' + scheme.instances.length + '块';
    const candidate = {...entry, phase, kitCode: kit.code, key: physicalKey(entry), usage};
    kit.entries.set(scheme.scheme_id, candidate);
    newIds.add(scheme.scheme_id);
    return candidate;
}

async function measure(entries, frequencies, title) {
    const pending = new Map();
    for (const entry of entries) {
        if (!frequencies.every(clock => physicalResults.get(entry.key)?.has(clock))) pending.set(entry.key, entry);
    }
    const jobs = [...pending.values()];
    if (materialize) assert.equal(jobs.length, 0, 'A reconstructed layout did not match its saved simulation');
    await simulateDropBatch(jobs, frequencies, engineHash, title, (entry, results) => {
        const cache = physicalResults.get(entry.key) ?? new Map();
        for (const result of results) cache.set(result.frequency, result);
        physicalResults.set(entry.key, cache);
    });
}

async function labelDefault(batch, title) {
    await measure(batch, [defaultClock], title);
    const lookup = new Map(kits.map(kit => [kit.code, kit]));
    for (const entry of batch) {
        const {candidate, phase, structure, kitCode, key, usage, seedOrigin} = entry;
        const id = candidate.scheme.scheme_id;
        const observation = physicalResults.get(key).get(defaultClock);
        lookup.get(kitCode).rows.set(id, {id, key, phase, structure, shape: entry.shape, count: candidate.scheme.instances.length,
            usage, seedOrigin, extraUsed: Object.fromEntries(Object.entries(usage).filter(([, n]) => n > 1)),
            observation});
    }
}

function usableOpenings(kit, include = () => true) {
    const local = [...kit.rows.values()].filter(row => row.phase === 'opening' && row.observation.passed && include(row))
        .sort((a, b) => a.id.localeCompare(b.id)).map(row => kit.entries.get(row.id));
    const used = new Set(local.map(entry => entry.key));
    const external = [];
    for (const donor of kits) {
        if (donor === kit) continue;
        for (const row of donor.rows.values()) {
            if (row.phase !== 'opening' || !row.observation.passed || !include(row) || used.has(row.key)) continue;
            const item = donor.entries.get(row.id);
            const state = {...item.state, inventory: kit.inventory};
            if (!fitsStock(state.entities, kit.inventory)) continue;
            used.add(row.key);
            external.push({...item, state, states: [state], donor: donor.code});
        }
    }
    // Reuse only the tested beginning. Every retained layout gets a new lower continuation.
    const archived = [];
    if (custom) {
        for (const row of archivedRows) {
            if (row.engineHash !== engineHash || !include(row) || used.has(row.key) ||
                !Object.entries(row.usage).every(([model, count]) => count <= kit.inventory[model])) continue;
            const opening = archivedDropOpening(row, kit.inventory);
            if (!opening || !fitsStock(opening.state.entities, kit.inventory)) continue;
            used.add(row.key);
            archived.push(opening);
        }
    }
    return diversify([...local, ...local, ...archived.slice(0, 14), ...external.slice(0, 14)]);
}

function feedbackOpenings(kit, limit) {
    const rows = [...kit.rows.values()].filter(row => row.phase !== 'opening' && row.observation.observedDrop)
        .sort(byStrength);
    const candidates = [];
    const used = new Set();
    for (const row of diversify(rows)) {
        const entry = kit.entries.get(row.id);
        const states = entry.states.filter(state => state.visits.length <= row.observation.covered
            && state.entities.length + 1 < limit);
        const state = states.at(-1);
        if (!state) continue;
        const key = state.entities.map(entity => entity.id).join('/');
        if (used.has(key)) continue;
        used.add(key);
        candidates.push({...entry, state, states});
        if (candidates.length >= 6) break;
    }
    return candidates;
}

function extend(kit, seeds, ports, phase, tries) {
    const seen = defaultOnly ? {has: id => kit.entries.has(id) || history.has(id) || newIds.has(id)} : kit.entries;
    const phaseSalt = defaultOnly ? Number.parseInt(sha(custom ? phase + kit.kit.id : phase).slice(0, 7), 16) : phase === 'extend' ? 0 : 1100000;
    const added = [];
    for (const target of ports) {
        let found = 0;
        for (let index = 0; index < tries && seeds.length; index++) {
            const opening = seeds[(index + target * 5) % seeds.length];
            const salt = phaseSalt + Number(kit.code) * 40459 + target * 97 + index * 953;
            const entry = continueDrop(opening, target, area, kit.kit, 20261123 + salt, seen);
            if (!entry) continue;
            const candidate = register(kit, {...entry, seedOrigin: opening.seedOrigin}, phase);
            if (!candidate) continue;
            added.push(candidate);
            found++;
        }
        kit.search.push({phase, target, attempts: seeds.length ? tries : 0, candidates: found});
    }
    return added;
}

function summarizeClocks(entry) {
    const probes = physicalResults.get(entry.key);
    const results = [1920, 3840, 7680].map(clock => probes.get(clock));
    assert(results.every(Boolean));
    const allPassed = results.every(result => result.passed);
    const times = results.map(result => result.time_s);
    const spread = allPassed ?
        (Math.max(...times) - Math.min(...times)) / (times.reduce((total, time) => total + time, 0) / times.length) : null;
    return {results, allPassed, spread, timingQualified: spread !== null && spread <= .05};
}

function snapshot(stage, examples = []) {
    if (materialize) return;
    write('report', {stage, engineHash, scope: wideUpper
        ? 'Formal-stock supplemental search with one- and four-block upper runs, natural drops and varied receiving channels. Default solver step.'
        : custom ? 'User-supplied 16-block stock mixes. Default platform solver step. Native rendered geometry and original inventory constraints.'
        : supplement ? 'Targeted stock and receiver coverage for kits 01–12. Default platform step, one natural drop, original geometry and stocks. Prior recorded layouts excluded by scheme ID.'
        : 'Rendered random kits 02–12. Two or three upper blocks, single natural drop, planar lower paths, and original platform engine. Finite shape and simulation budgets.',
        frequency: defaultClock,
        reference01: reference ? {defaultLongPassed: reference.defaultResults.filter(row => row.phase !== 'opening' && row.passed).length,
            stableTiming: reference.clockChecked.filter(row => row.timingQualified).length} : null,
        uniqueSimulatedLayouts: physicalResults.size, examples,
        kits: kits.map(({code, kit, inventory, search, rows}) => ({code, name: kit.name, stockId: kit.id, inventory, search,
            rows: [...rows.values()].sort((a, b) => a.id.localeCompare(b.id))})),
        clockChecked: Object.fromEntries(clocksChecked)});
}

mkdirSync(directory, {recursive: true});
const shortBatch = [];
for (const kit of kits) {
    const feeds = alternateUpperFeeds(kit.inventory, area, {additionalUpperCounts: wideUpper ? [1, 4] : []});
    const sparse = sparseCodes.has(kit.code);
    const phases = wideUpper ? [
        ['one-upper', 11, 'straight', 1, 1], ['one-curve', 7, 'quarter-arc', 1, 1], ['one-wide', 5, 'straight', 1, 2],
        ['four-upper', 13, 'straight', 4, 1], ['four-curve', 8, 'quarter-arc', 4, 1], ['four-wide', 5, 'straight', 4, 2],
        ['three-curve', 6, 'quarter-arc', 3, 1], ['three-wide', 4, 'straight', 3, 2],
    ] : custom ? [
        ['new-heads', 10, 'straight'], ['three-upper', 5, 'straight'],
        ['new-heads', 7, 'quarter-arc'], ['three-upper', 3, 'quarter-arc'],
        ['longer-gap', 4, 'straight'],
    ] : supplement ? [
        ['new-heads', sparse ? 14 : 8, 'quarter-arc'],
        ['three-upper', sparse ? 6 : 4, 'quarter-arc'],
        ['longer-gap', 3, 'quarter-arc'],
        ['longer-gap', sparse ? 6 : 4, 'straight'],
        ...(sparse ? [['new-heads', 9, 'straight'], ['three-upper', 5, 'straight']] : []),
    ] : [['new-heads', 13], ['three-upper', 6], ['longer-gap', 4]];
    for (const [phase, count, receiverKind, upperCount, gap] of phases) {
        const salt = custom ? kit.kit.id + ':' + phase + ':' + receiverKind
            : supplement ? 'supplement:' + kit.code + ':' + phase + ':' + receiverKind : 'kit-' + kit.code + ':' + phase;
        const options = {salt, feedLimit: wideUpper ? 180 : defaultOnly ? 140 : 180, receiverKind, includeFixedHead: defaultOnly, upperCount, gap};
        const selected = shortDropSeeds(feeds, area, kit.kit, count, phase, options);
        kit.search.push({...selected.coverage, receiverKind, candidates: selected.candidates.length});
        for (const entry of selected.candidates) {
            const candidate = register(kit, entry, 'opening');
            if (candidate) shortBatch.push(candidate);
        }
    }
    if (custom && !materialize) write('kit-' + kit.code + '-stock', {schema_version: 'block-kit-file@1', name: kit.kit.name, data: kit.kit.data});
    console.log((custom ? kit.kit.name : '随机' + kit.code) + ' 短候选 ' + kit.entries.size);
}
snapshot('openings-generated');
await labelDefault(shortBatch, '短开局筛查');
snapshot('openings-measured');

const directTurn = row => row.structure.catchTurn !== 'S';
const farLanding = row => row.structure.gapCells === 2;
const oneUpper = row => row.structure.upper.length === 1;
const fourUpper = row => row.structure.upper.length === 4;
const initial = kits.flatMap(kit => {
    if (wideUpper) return [
        ...extend(kit, usableOpenings(kit, oneUpper), [12, 13, 14, 15, 16], 'one-upper', 5),
        ...extend(kit, usableOpenings(kit, fourUpper), [12, 13, 14, 15, 16], 'four-upper', 5),
        ...extend(kit, usableOpenings(kit, row => row.structure.upper.length === 3 && (directTurn(row) || farLanding(row))),
            [12, 14, 16], 'three-upper-rare', 3),
    ];
    if (custom) return [
        ...extend(kit, usableOpenings(kit), [12, 13, 14, 15, 16], 'extend', 7),
        ...extend(kit, usableOpenings(kit, directTurn), [12, 14], 'turn', 3),
        ...extend(kit, usableOpenings(kit, farLanding), [12, 14], 'far', 2),
    ];
    if (!supplement) return extend(kit, usableOpenings(kit), [12, 13, 14, 15, 16], 'extend', 6);
    const sparse = sparseCodes.has(kit.code);
    return [
        ...extend(kit, usableOpenings(kit, directTurn), [12, 13, 14, 15, 16], 'turn', sparse ? 6 : 4),
        ...extend(kit, usableOpenings(kit, farLanding), [12, 13, 14, 15, 16], 'far', sparse ? 5 : 3),
        ...(sparse ? extend(kit, usableOpenings(kit), [12, 13, 14, 15, 16], 'extend', 7) : []),
    ];
});
await labelDefault(initial, '12～16块｜多库存首轮');
snapshot('initial-measured');

const repair = [];
for (const kit of kits) {
    const passes = longPassed(kit);
    const bestCount = passes[0]?.count ?? 0;
    const high = bestCount >= 14;
    const plan = custom ? (high ? [15, 16] : [12, 14, 15]) : supplement ? (sparseCodes.has(kit.code) ? [12, 14, 15, 16] : [12, 14]) : high ? [15, 16] : [12, 14, 15];
    for (const target of plan) {
        const local = feedbackOpenings(kit, target);
        const starts = usableOpenings(kit);
        const offset = starts.length ? (target + Number(kit.code)) % starts.length : 0;
        const varied = [...starts.slice(offset), ...starts.slice(0, offset)];
        const preferred = wideUpper ? local.filter(row => oneUpper(row) || fourUpper(row))
            : supplement ? local.filter(row => directTurn(row) || farLanding(row)) : [];
        const seeds = [...preferred, ...local.filter(row => !preferred.includes(row)), ...varied];
        repair.push(...extend(kit, seeds, [target], 'feedback', high ? 3 : 5));
    }
}
await labelDefault(repair, '长路线｜按仿真接触续搭');
snapshot('long-measured');

const clockBatch = [];
for (const kit of kits) {
    const groups = defaultOnly ? [] : diversify(longPassed(kit));
    for (const row of groups.slice(0, 4)) clockBatch.push(kit.entries.get(row.id));
}
await measure(clockBatch, [1920, 7680], '长路线｜跨步长复核');
for (const entry of clockBatch) clocksChecked.set(entry.key, summarizeClocks(entry));

const examples = [];
for (const kit of kits) {
    const passed = longPassed(kit);
    if (!passed.length) continue;
    const confirmed = passed.filter(row => clocksChecked.get(row.key)?.allPassed);
    const stable = confirmed.filter(row => clocksChecked.get(row.key).timingQualified);
    const options = [['longest', passed[0]]];
    if (custom) options.push(['fastest', [...passed].sort((a, b) => b.observation.time_s - a.observation.time_s)[0]]);
    if (defaultOnly) options.push(['turn', passed.find(directTurn)], ['far', passed.find(farLanding)]);
    if (wideUpper) options.push(['one-upper', passed.find(oneUpper)], ['four-upper', passed.find(fourUpper)]);
    if (!defaultOnly) options.push(['three-clocks', confirmed[0]], ['timing', stable[0]]);
    const picks = new Map(options
        .filter(([, row]) => row).map(([kind, row]) => [row.id, {kind, row}]));
    for (const {kind, row} of picks.values()) {
        const entry = kit.entries.get(row.id);
        const filename = 'kit-' + kit.code + '-' + kind;
        if (!materialize) write(filename, entry.candidate.scheme);
        examples.push({kit: kit.code, file: filename + '.json', ...row, clockCheck: clocksChecked.get(row.key) ?? null});
    }
}
if (defaultOnly || materialize) {
    const samples = kits.flatMap(kit => [...kit.rows.values()].map(row => {
        const {state, candidate, flight} = kit.entries.get(row.id);
        assert.equal(physicalKey({candidate}), row.key);
        return {
            ...row, kit: kit.code, engineHash, scheme: candidate.scheme, order: candidate.order, flight,
            visits: [...state.visits, {id: candidate.scheme.finish.instance_id, input: candidate.scheme.finish.port_id}],
        };
    }));
    if (saved) assert.equal(samples.length, saved.kits.reduce((sum, kit) => sum + kit.rows.length, 0));
    const dataset = samples.map(row => JSON.stringify(row)).join('\n') + '\n';
    writeFileSync(resolve(directory, 'samples.jsonl.gz'), gzipSync(dataset));
    console.log('已保存含完整摆法与物理标签的样本 ' + samples.length);
}
snapshot('finished', examples);
console.log('已验证 ' + kits.length + ' 套，完成报告 ' + directory);
