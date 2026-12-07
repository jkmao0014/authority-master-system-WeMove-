import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync, renameSync } from 'node:fs';
import { resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { installBoundedPlanningCache } from './lib/bounded-planning-cache.mjs';
import { nativeKit, finishWebCandidate, candidateStock } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import { multiLevelModes, passageUsage } from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import { createSupportedGroovePolicy } from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import { applyR, quaternion, worldPort } from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import { bearing } from '../algorithms/track_gnn/scripts/lib/rendered-reverse-descent-v3.mjs';
import { nativeKey } from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import { sha, stable } from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = f => JSON.parse(readFileSync(f));
const readRecord = f => JSON.parse(gunzipSync(readFileSync(f)));
const root = resolve('output/kit08-two-layer-continuations/v1');
const foundationFile = resolve(root, 'from-empty-v11/physics-report.json');
const foundation = read(foundationFile), source = read('output/search-rule-comparison/v1/report.json');
const foundationPins = read(resolve(root, 'from-empty-v11/physical-record-manifest.json'));
const input = read(resolve(root, 'protocol.json')).raw;
const inventory = Object.fromEntries(Object.entries(input.inventory).map(([name, n]) => [name.slice(0, -4), n]));
const directory = resolve(root, 'extended-descent');
const kit = nativeKit(input), modes = multiLevelModes(), policy = createSupportedGroovePolicy();
const area = { cols: input.cols, rows: input.rows, maxLayers: 2 };
const yaw = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
];
const budget = { 15: [72, 12], 14: [60, 16], 13: [48, 16], 12: [36, 12], 11: [20, 8] };
const near = (a, b) => Math.hypot(...a.map((x, axis) => x - b[axis])) <= 0.00002;
const move = (a, b) => a.map((x, axis) => x + b[axis]);
const diff = (a, b) => a.map((x, axis) => x - b[axis]);
const snap = x => 24 + 48 * Math.round((x - 24) / 48);
const multiply = (a, b) => a.map(row => b[0].map((_, column) =>
    row.reduce((sum, x, axis) => sum + x * b[axis][column], 0)));
const typeCount = entities => entities.reduce((counts, e) => {
    counts[e.model] = (counts[e.model] ?? 0) + 1;
    return counts;
}, {});
const supported = (a, b) => a.center_mm[2] - b.center_mm[2] === 48 &&
    a.center_mm[0] === b.center_mm[0] && a.center_mm[1] === b.center_mm[1];

assert(foundation.completed && source.completed);
const cores = [];
for (const row of foundation.rows.filter(row => row.qualification?.runs.every(run => run.passed))) {
    assert.equal(sha(readFileSync(row.file)), foundationPins[row.file]);
    const { entry } = readRecord(row.file);
    const { plan } = entry.static;
    for (let trim = 0; trim <= 2; trim++) {
        const visits = plan.visits.slice(trim, -1), ids = new Set(visits.map(v => v.id));
        if (ids.size < 1) continue;
        const byId = new Map(plan.entities.map(e => [e.id, e]));
        if (byId.get(visits[0].id).center_mm[2] !== 72) continue;
        const bodies = plan.entities.filter(e => ids.has(e.id));
        const supports = plan.entities.filter(e => !ids.has(e.id) && e.id !== 'finish'
            && bodies.some(upper => supported(upper, e)));
        const last = visits.at(-1);
        const out = worldPort(byId.get(last.id), last.output);
        if (out.position_mm[2] < 47.99998 || out.position_mm[2] > 48.00002 || out.normal[2] !== 0) continue;
        const rename = id => 'prefix-' + id;
        cores.push({ id: row.candidateId, trim, out, bodies: bodies.map(e => ({ ...e, id: rename(e.id) })),
            visits: visits.map(v => ({ ...v, id: rename(v.id) })),
            supports: supports.map(e => ({ ...e, id: rename(e.id) })) });
    }
}
assert(cores.length);
const tailPool = new Map();
for (const row of source.cases.filter(c => c.kit === 8)) {
    for (const arm of Object.values(row.arms)) for (const candidate of arm.candidates) {
        const job = source.jobs[candidate.jobId];
        if (job.qualification?.passed && candidate.bodies >= 10) tailPool.set(candidate.key, job);
    }
}
assert(tailPool.size);
mkdirSync(directory, { recursive: true });
installBoundedPlanningCache();

function placeOnBoard(entities) {
    const occupied = new Set(entities.map(e => e.center_mm.join(',')));
    if (occupied.size !== entities.length) return null;
    const xs = entities.map(e => e.center_mm[0]), ys = entities.map(e => e.center_mm[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    if (x1 - x0 > area.cols * 48 - 48 || y1 - y0 > area.rows * 48 - 48) return null;
    const shiftX = Math.max(24 - x0, Math.min(0, area.cols * 48 - 24 - x1));
    const shiftY = Math.max(-area.rows * 48 + 24 - y0, Math.min(0, -24 - y1));
    return entities.map(entity => ({ ...entity, center_mm: move(entity.center_mm, [shiftX, shiftY, 0]) }));
}

const replacementModes = modes.filter(mode => mode.inormal[2] === 0 && mode.onormal[2] === 0
    && Math.abs(mode.ip[2] - 24) < 0.00002 && Math.abs(mode.op[2] - 24) < 0.00002);
const buckets = new Map();
let options = 0;
function store(entities, visits, core, tail, cut, replacements) {
    const supportedEntities = placeOnBoard(entities);
    if (!supportedEntities) return;
    const target = new Set([...visits.map(v => v.id), 'finish']).size;
    if (!budget[target]) return;
    const group = [target, core.id, core.trim, tail.id, cut, replacements.length].join(':');
    const list = buckets.get(group) ?? [];
    const rank = sha(stable([supportedEntities.map(e => [e.model, e.r, e.center_mm]), visits.map(v => [v.id, v.input, v.output])]));
    if (list.some(option => option.rank === rank)) return;
    options++;
    list.push({ entities: supportedEntities, visits, core, tail: tail.id, cut, target, replacements, rank });
    list.sort((a, b) => a.rank.localeCompare(b.rank));
    if (list.length > 4) list.pop();
    buckets.set(group, list);
}
function checkAndStore(bodies, visits, core, tail, cut) {
    for (const useOriginal of [true, false]) {
        const supports = core.supports.map((e, index) => useOriginal || index > 0 || e.model === '1' ? e
            : { ...e, model: '1', r: yaw[0], quaternion_xyzw: [0, 0, 0, 1] });
        const entities = [...bodies, ...supports];
        if (entities.length > 16 || !placeOnBoard(entities)) continue;
        const used = typeCount(entities);
        const surplus = Object.entries(used).filter(([model, n]) => n > inventory[model]);
        if (!surplus.length) { store(entities, visits, core, tail, cut, []); continue; }
        if (surplus.length !== 1 || surplus[0][1] - inventory[surplus[0][0]] !== 1) continue;
        const lacking = Object.keys(inventory).filter(model => (used[model] ?? 0) < inventory[model]);
        for (const body of bodies.filter(e => e.id.startsWith('tail-') && e.model === surplus[0][0])) {
            const existing = visits.filter(v => v.id === body.id);
            if (existing.length !== 1 || !existing[0].output) continue;
            const oldVisit = existing[0], ip = worldPort(body, oldVisit.input), op = worldPort(body, oldVisit.output);
            for (const mode of replacementModes) {
                if (!lacking.includes(mode.model) || !near(mode.inormal, ip.normal) || !near(mode.onormal, op.normal)
                    || !near(move(body.center_mm, mode.ip), ip.position_mm) || !near(move(body.center_mm, mode.op), op.position_mm)) continue;
                const replacement = { ...body, model: mode.model, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw };
                const visit = { id: oldVisit.id, input: mode.input, output: mode.output,
                    kind: mode.kind, provenance: mode.provenance, witness: mode.localPoints, closedVertical: false };
                store(entities.map(e => e.id === body.id ? replacement : e),
                    visits.map(v => v.id === body.id ? visit : v), core, tail, cut,
                    [{ from: body.model, to: mode.model }]);
            }
        }
    }
}

for (const core of cores) for (const job of tailPool.values()) {
    const { plan } = job.entry.static;
    const byId = new Map(plan.entities.map(e => [e.id, e]));
    for (let cut = 0; cut < plan.visits.length - 1; cut++) {
        const suffix = plan.visits.slice(cut), first = suffix[0];
        const anchor = worldPort(byId.get(first.id), first.input);
        if (Math.abs(anchor.position_mm[2] - core.out.position_mm[2]) > 0.00002) continue;
        const rot = yaw.find(rotation => near(applyR(rotation, anchor.normal), core.out.normal.map(x => -x)));
        if (!rot) continue;
        const shift = diff(core.out.position_mm, applyR(rot, anchor.position_mm));
        const rename = id => id === 'finish' ? id : 'tail-' + id;
        const entities = [...new Set(suffix.map(v => v.id))].map(id => {
            const body = byId.get(id), r = multiply(rot, body.r);
            const center = move(applyR(rot, body.center_mm), shift), center_mm = center.map(snap);
            assert(near(center, center_mm));
            return { ...body, id: rename(id), r, center_mm, quaternion_xyzw: quaternion(r) };
        });
        // MK must keep its original pose at the last aligned side port. The
        // terminal constructor rebuilds it after we have fitted the board.
        const beforeEnd = entities.filter(e => e.id !== 'finish');
        const target = core.bodies.length + beforeEnd.length + 1;
        if (!budget[target]) continue;
        const virtualEnd = { ...entities.find(e => e.id === 'finish'), r: yaw[0], quaternion_xyzw: [0, 0, 0, 1] };
        const combinedVisits = [...core.visits, ...suffix.slice(0, -1).map(v => ({ ...v, id: rename(v.id) }))];
        checkAndStore([...core.bodies, ...beforeEnd, virtualEnd], combinedVisits, core, job.entry, cut);
    }
}
console.log(JSON.stringify({ phase: 'port-matches', cores: cores.length, tailLayouts: tailPool.size, options, groups: buckets.size }));
const entries = [], counts = {}, seen = new Set();
for (const target of [15, 14, 13, 12, 11]) {
    const [staticCap, physicsCap] = budget[target];
    const groups = [...buckets.values()].filter(list => list[0].target === target)
        .sort((a, b) => a[0].replacements.length - b[0].replacements.length || a[0].rank.localeCompare(b[0].rank));
    const stats = counts[target] = { groups: groups.length, checked: 0, accepted: 0 };
    for (let index = 0; index < 4; index++) {
        for (const group of groups) {
            if (stats.checked >= staticCap || stats.accepted >= physicsCap) break;
            const option = group[index];
            if (!option) continue;
            stats.checked++;
            if (!option.entities.filter(e => e.center_mm[2] === 72).every(upper =>
                option.entities.some(lower => supported(upper, lower) && bearing(lower, 'top').passed)
                && bearing(upper, 'bottom').passed)) continue;
            const candidate = finishWebCandidate({ entities: option.entities,
                visits: option.visits, inventory }, kit, area, policy);
            if (!candidate) continue;
            const stock = candidateStock(candidate), usage = passageUsage(candidate.plan);
            if (stock.functionalEntities !== target || usage.routeLayers !== 2) continue;
            const key = nativeKey(candidate.plan);
            if (seen.has(key)) continue;
            seen.add(key);
            const candidateId = 'kit08-descent-tail-' + key.slice(0, 24);
            entries.push({ candidateId, prediction: stock, reuse: usage,
                coreId: option.core.id, trimmedPrefix: option.core.trim,
                tailId: option.tail, tailCut: option.cut, replacements: option.replacements,
                static: { geometryFamily: 'rendered-pose3d', plan: candidate.plan,
                    scheme: { ...candidate.scheme, scheme_id: candidateId, name: '随机08 · 二层下降段延长',
                        description: '原参数下从能通过的二层下降段接合较长下层轨道，待物理复核。' } } });
            stats.accepted++;
        }
    }
    console.log(JSON.stringify({ phase: 'geometry', target, ...stats }));
}
const file = resolve(directory, 'design.json');
const data = { input, foundationSHA256: sha(readFileSync(foundationFile)), options, counts, entries };
writeFileSync(file + '.tmp', JSON.stringify(data, null, 2) + '\n');
renameSync(file + '.tmp', file);
console.log(JSON.stringify({ phase: 'complete', candidates: entries.length, counts }));
