import assert from 'node:assert/strict';
import { multiLevelModes, passageUsage } from '../../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import { worldPort } from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import { bearing } from '../../algorithms/track_gnn/scripts/lib/rendered-reverse-descent-v3.mjs';
import { createSupportedGroovePolicy } from '../../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import { candidateStock, finishWebCandidate, nativeKit, validatePose3dInput } from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import { nativeKey } from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import { sha, stable } from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

export const LIMITS = { minBodies: 13, maxCut: 3, statesPerSearch: 60000,
    keptPerGroup: 8, checkedPerCount: { 13: 48, 14: 96, 15: 144 }, simulatedPerCount: { 13: 8, 14: 16, 15: 24 } };
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const roundCell = v => 24 + 48 * Math.round((v - 24) / 48);
const cellKey = v => v.join(',');
const negate = v => v.map(x => -x);
const near = (a, b) => Math.hypot(...a.map((value, axis) => value - b[axis])) <= 0.00002;

function countsOf(entities) {
    const counts = {};
    for (const entity of entities) counts[entity.model] = (counts[entity.model] ?? 0) + 1;
    return counts;
}

export function generateTwoLayerContinuations(parents, raw, progress = () => {}) {
    assert.equal(raw.maxLayers, 2);
    const input = validatePose3dInput(raw), inventory = input.nativeInventory;
    const kit = nativeKit(raw), area = { cols: input.cols, rows: input.rows, maxLayers: 2 };
    const policy = createSupportedGroovePolicy();
    const modes = multiLevelModes().filter(mode => mode.ip[2] >= mode.op[2] - 0.00002);
    const modesByExit = new Map(), poseOptions = new Map(), bearingCache = new Map();
    const onBoard = ([x, y, z]) => x >= 24 && x <= input.cols * 48 - 24 && y <= -24
        && y >= -input.rows * 48 + 24 && (z === 24 || z === 72);
    const checkBearing = (entity, face) => {
        const key = stable([entity.model, entity.r, face]);
        if (!bearingCache.has(key)) bearingCache.set(key, bearing(entity, face).passed);
        return bearingCache.get(key);
    };
    for (const mode of modes) {
        const key = cellKey(mode.onormal);
        if (!modesByExit.has(key)) modesByExit.set(key, []);
        modesByExit.get(key).push(mode);
        if (!poseOptions.has(mode.model)) poseOptions.set(mode.model, new Map());
        poseOptions.get(mode.model).set(stable(mode.r), mode);
    }

    function withSupports(entities) {
        const occupied = new Map(entities.map(entity => [cellKey(entity.center_mm), entity]));
        const used = countsOf(entities), supports = [];
        const available = Object.keys(inventory).filter(model => model !== 'MK').sort((a, b) => Number(a) - Number(b));
        for (const upper of entities.filter(entity => entity.center_mm[2] === 72)) {
            if (!checkBearing(upper, 'bottom')) return null;
            const center = [upper.center_mm[0], upper.center_mm[1], 24];
            const existing = occupied.get(cellKey(center));
            if (existing) {
                if (!checkBearing(existing, 'top')) return null;
                continue;
            }
            let added;
            for (const model of available) {
                if ((used[model] ?? 0) >= inventory[model]) continue;
                const options = model === '1' ? [{ r: identity, quaternion_xyzw: [0, 0, 0, 1] }]
                    : [...(poseOptions.get(model)?.values() ?? [])];
                const pose = options.find(option => checkBearing({ model, r: option.r }, 'top'));
                if (!pose) continue;
                added = { id: 'support-' + sha(cellKey(center)).slice(0, 14), model,
                    center_mm: center, r: pose.r, quaternion_xyzw: pose.quaternion_xyzw };
                break;
            }
            if (!added) return null;
            used[added.model] = (used[added.model] ?? 0) + 1;
            supports.push(added);
            occupied.set(cellKey(center), added);
        }
        return supports;
    }

    const buckets = new Map(), scans = [], seenRaw = new Set();
    function keep(parent, suffix, prefix, target, cut) {
        const root = prefix[0];
        if (root.entity.center_mm[2] !== 72 || root.mode.inormal[2] < 0
            || (root.mode.inormal[2] === 0 && root.mode.ip[2] < -0.00002)) return;
        // The source releases inside a side port. Very short first segments may
        // start after the intended turn; reject only obvious backward releases.
        const entities = [...prefix.map(part => part.entity), ...suffix.entities];
        const supports = withSupports(entities);
        if (!supports || entities.length + supports.length > 16) return;
        const visits = [...prefix.map(part => part.visit), ...suffix.visits.slice(0, -1)];
        assert.equal(new Set([...visits.map(visit => visit.id), 'finish']).size, target);
        const distinct = stable([entities.map(e => [e.model, e.center_mm, e.r]), visits.map(v => [v.id, v.input, v.output])]);
        if (seenRaw.has(distinct)) return;
        seenRaw.add(distinct);
        const descents = prefix.filter(part => part.mode.ip[2] - part.mode.op[2] > 0.01);
        const joinFamily = prefix.map(part => part.entity.model + ':' + part.mode.kind
            + ':' + part.mode.inormal[2] + '>' + part.mode.onormal[2]).join('/');
        const family = [parent.candidateId, cut, target, joinFamily, supports.length].join('|');
        const bucket = buckets.get(family) ?? [];
        if (bucket.length >= LIMITS.keptPerGroup) return;
        bucket.push({ parent, target, cut, entities: [...entities, ...supports], visits,
            supportCount: supports.length, family,
            descentModels: descents.map(part => part.entity.model),
            rank: sha(raw.seed + ':' + distinct) });
        buckets.set(family, bucket);
    }

    for (const parent of parents) for (let cut = 0; cut <= LIMITS.maxCut; cut++) {
        const { plan } = parent.static;
        const keptVisits = plan.visits.slice(cut), keptIds = new Set(keptVisits.map(visit => visit.id));
        if (plan.visits.slice(0, cut).some(visit => keptIds.has(visit.id))) continue;
        const suffix = { visits: keptVisits, entities: plan.entities.filter(entity => keptIds.has(entity.id)) };
        const first = suffix.visits[0];
        const anchor = worldPort(suffix.entities.find(entity => entity.id === first.id), first.input);
        for (const target of [15, 14, 13]) {
            const prefixLength = target - keptIds.size;
            if (prefixLength < 1 || prefixLength > LIMITS.maxCut + 1) continue;
            const occupied = new Set(suffix.entities.map(entity => cellKey(entity.center_mm)));
            const counts = countsOf(suffix.entities);
            let states = 0, leaves = 0, limited = false;
            function prepend(port, prefix) {
                if (states >= LIMITS.statesPerSearch) { limited = true; return; }
                states++;
                if (prefix.length === prefixLength) {
                    leaves++;
                    keep(parent, suffix, prefix, target, cut);
                    return;
                }
                for (const mode of modesByExit.get(cellKey(negate(port.normal))) ?? []) {
                    if (limited) break;
                    if (!(inventory[mode.model] > (counts[mode.model] ?? 0)) || mode.model === 'MK') continue;
                    const center = port.position_mm.map((value, axis) => value - mode.op[axis]);
                    const center_mm = center.map(roundCell), key = cellKey(center_mm);
                    if (!near(center, center_mm) || !onBoard(center_mm) || occupied.has(key)) continue;
                    // Every tested continuation must traverse the elevated layer.
                    if (prefix.length === prefixLength - 1 && center_mm[2] !== 72) continue;
                    const entity = { id: 'raised-' + sha(stable([mode.id, center_mm])).slice(0, 16),
                        model: mode.model, center_mm, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw };
                    const visit = { id: entity.id, input: mode.input, output: mode.output, witness: mode.localPoints,
                        kind: mode.kind, provenance: mode.provenance,
                        closedVertical: mode.kind === 'straight' && ['2', '3', '4', '5', '6'].includes(mode.model)
                            && near(mode.ip, [0, 0, 24]) && near(mode.op, [0, 0, -24])
                            && mode.inormal[2] === 1 && mode.onormal[2] === -1 };
                    if (center_mm[2] === 72 && !checkBearing(entity, 'bottom')) continue;
                    occupied.add(key);
                    counts[mode.model] = (counts[mode.model] ?? 0) + 1;
                    prepend(worldPort(entity, visit.input), [{ entity, mode, visit }, ...prefix]);
                    counts[mode.model]--;
                    occupied.delete(key);
                }
            }
            prepend(anchor, []);
            const scan = { parent: parent.candidateId, cut, target, states, leaves, limited };
            scans.push(scan);
            progress({ phase: 'scanned', ...scan });
        }
    }

    const accepted = new Map(), counts = {};
    for (const target of [15, 14, 13]) {
        const groups = [...buckets.values()].filter(values => values[0].target === target);
        const summary = counts[target] = { groups: groups.length,
            portMatched: groups.reduce((sum, values) => sum + values.length, 0), checked: 0, accepted: 0 };
        for (const group of groups) group.sort((a, b) => a.rank.localeCompare(b.rank));
        groups.sort((a, b) => a[0].rank.localeCompare(b[0].rank));
        for (let index = 0; index < LIMITS.keptPerGroup; index++) {
            for (const group of groups) {
                if (summary.checked >= LIMITS.checkedPerCount[target] || summary.accepted >= LIMITS.simulatedPerCount[target]) break;
                const option = group[index];
                if (!option) continue;
                summary.checked++;
                const candidate = finishWebCandidate({ entities: option.entities, visits: option.visits, inventory }, kit, area, policy);
                if (!candidate) continue;
                const stock = candidateStock(candidate), usage = passageUsage(candidate.plan);
                if (stock.actualLayers !== 2 || stock.functionalEntities !== target || usage.routeLayers !== 2) continue;
                const key = nativeKey(candidate.plan);
                if (accepted.has(key)) continue;
                const candidateId = 'kit08-two-layer-' + key.slice(0, 24);
                candidate.scheme = { ...candidate.scheme, scheme_id: candidateId, name: '随机08 · 二层延长候选',
                    description: '在原16块库存内用二层前段接入已验证单层方案的后段，待仿真复核。' };
                accepted.set(key, {
                    candidateId, prediction: stock, reuse: usage,
                    static: { geometryFamily: 'rendered-pose3d', plan: candidate.plan, scheme: candidate.scheme },
                    parentCandidateId: option.parent.candidateId, cut: option.cut,
                    descentModels: option.descentModels, family: option.family,
                });
                summary.accepted++;
            }
        }
        progress({ phase: 'static', target, ...summary });
    }
    return { candidates: [...accepted.values()], scans, counts };
}
