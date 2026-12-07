import assert from 'node:assert/strict';
import {alignedModes, appendForwardVariants} from '../../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {worldPort, applyR, quaternion} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {webForwardModes, nativeKit, candidateStock, finishWebCandidate, validatePose3dInput} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {createGravityPolicy} from '../../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {nativeKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {sha, stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

export const VERSION = 'validated-route-straight-insertion-v1';
export const TURN_VERSION = 'validated-route-yaw-insertion-v3';
const near = (a, b) => Math.hypot(...a.map((value, index) => value - b[index])) < .00002;
const yawRotations = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
];
const multiply = (a, b) => a.map(row => b[0].map((_, column) => row.reduce((sum, value, index) => sum + value * b[index][column], 0)));

export function partitionAtCut(plan, cut) {
    assert(Number.isInteger(cut) && cut > 0 && cut < plan.visits.length);
    const before = new Set(plan.visits.slice(0, cut).map(visit => visit.id));
    const after = new Set(plan.visits.slice(cut).map(visit => visit.id));
    const prerequisites = ids => new Set(plan.entities.filter(entity => ids.has(entity.id)
        || plan.entities.some(active => ids.has(active.id) && active.center_mm[0] === entity.center_mm[0]
            && active.center_mm[1] === entity.center_mm[1] && active.center_mm[2] > entity.center_mm[2])).map(entity => entity.id));
    const prefix = prerequisites(before), suffix = prerequisites(after);
    if ([...prefix].some(id => suffix.has(id))) return null;
    return {prefix: plan.entities.filter(entity => prefix.has(entity.id)),
        suffix: plan.entities.filter(entity => suffix.has(entity.id))};
}

export function extendValidatedRoute(parent, rawInput, {allowTurns = false} = {}) {
    const input = validatePose3dInput(rawInput), kit = nativeKit(rawInput), policy = createGravityPolicy();
    const usedByParent = {};
    for (const entity of parent.static.plan.entities) usedByParent[entity.model] = (usedByParent[entity.model] ?? 0) + 1;
    const modes = webForwardModes().filter(mode => allowTurns
        ? (usedByParent[mode.model] ?? 0) < (input.nativeInventory[mode.model] ?? 0)
        : mode.kind === 'straight');
    const version = allowTurns ? TURN_VERSION : VERSION;
    const plan = parent.static.plan, candidates = new Map();
    const counts = {cuts: 0, sharedBodyCuts: 0, alignedModes: 0, staticRejected: 0, stockRejected: 0, boundaryRejected: 0};
    for (let cut = 1; cut < plan.visits.length; cut++) {
        counts.cuts++;
        const split = partitionAtCut(plan, cut);
        if (!split) {counts.sharedBodyCuts++; continue;}
        const visits = plan.visits.slice(0, cut);
        const state = {inventory: input.nativeInventory, entities: split.prefix, visits};
        const previous = visits.at(-1), outlet = worldPort(state.entities.find(entity => entity.id === previous.id), previous.output);
        for (const proposal of alignedModes(state, modes)) {
            if (proposal.alreadyPlaced) continue;
            const exit = worldPort(proposal.entity, proposal.visit.output);
            const delta = exit.position_mm.map((value, index) => value - outlet.position_mm[index]);
            const yawIndex = yawRotations.findIndex(rotation => near(applyR(rotation, outlet.normal), exit.normal));
            if (allowTurns) {
                if (outlet.normal[2] !== 0 || exit.normal[2] !== 0 || yawIndex < 0) continue;
            } else if (!near(exit.normal, outlet.normal) || !near(delta, outlet.normal.map(value => value * 48))) continue;
            counts.alignedModes++;
            const variants = appendForwardVariants(state, proposal, modes, {maximumVariants: 3, maximumSupportPops: 48});
            for (const variant of variants) {
                const added = variant.state.entities.filter(entity => !state.entities.some(old => old.id === entity.id));
                const remap = new Map(added.map(entity => [entity.id,
                    'insert-' + sha(stable([parent.candidateId, cut, proposal.modeId, entity.id])).slice(0, 18)]));
                const inserted = added.map(entity => ({...entity, id: remap.get(entity.id)}));
                const shifted = split.suffix.map(entity => {
                    if (!allowTurns) return {...entity, center_mm: entity.center_mm.map((value, index) => value + delta[index])};
                    const yaw = yawRotations[yawIndex], r = multiply(yaw, entity.r);
                    const relative = entity.center_mm.map((value, index) => value - outlet.position_mm[index]);
                    return {...entity, r, quaternion_xyzw: quaternion(r),
                        center_mm: applyR(yaw, relative).map((value, index) => value + exit.position_mm[index])};
                });
                const entities = [...split.prefix, ...inserted, ...shifted], used = {};
                for (const entity of entities) used[entity.model] = (used[entity.model] ?? 0) + 1;
                if (entities.length > 16 || Object.entries(used).some(([model, count]) => count > input.nativeInventory[model])) {
                    counts.stockRejected++; continue;
                }
                if (new Set(entities.map(entity => entity.center_mm.join(','))).size !== entities.length
                    || allowTurns && entities.some(entity => entity.center_mm.some(value => Math.abs((value - 24) / 48 - Math.round((value - 24) / 48)) > 1e-7))) {
                    counts.staticRejected++; continue;
                }
                if (entities.some(entity => entity.center_mm[0] < 24 || entity.center_mm[0] > input.cols * 48 - 24
                    || entity.center_mm[1] > -24 || entity.center_mm[1] < -input.rows * 48 + 24
                    || entity.center_mm[2] < 24 || entity.center_mm[2] > input.maxLayers * 48 - 24)) {
                    counts.boundaryRejected++; continue;
                }
                const insertedVisit = {...proposal.visit, id: remap.get(proposal.entity.id)};
                const updatedVisits = [...visits, insertedVisit, ...plan.visits.slice(cut, -1)];
                // Rebuild MK with the existing terminal constructor at the rotated outlet.
                const finishingEntities = allowTurns ? entities.filter(entity => entity.id !== plan.visits.at(-1).id) : entities;
                const candidate = finishWebCandidate({inventory: input.nativeInventory, entities: finishingEntities, visits: updatedVisits}, kit,
                    {cols: input.cols, rows: input.rows, maxLayers: input.maxLayers}, policy);
                if (!candidate) {counts.staticRejected++; continue;}
                const key = nativeKey(candidate.plan), stock = candidateStock(candidate);
                if (candidates.has(key)) continue;
                const candidateId = (allowTurns ? 'local-grow-' : 'local-extend-') + key.slice(0, 24);
                candidate.scheme = {...candidate.scheme, scheme_id: candidateId,
                    name: '局部延长验证 · ' + stock.functionalEntities + '通行块',
                    description: allowTurns ? '插入原始通道积木并绕竖轴旋转后段，支撑计入16块库存。' : '从已验证路线插入原始直通积木并平移后段，支撑计入16块库存。'};
                candidates.set(key, {candidateId, environmentHash: parent.environmentHash,
                    static: {geometryFamily: 'rendered-pose3d', plan: candidate.plan, scheme: candidate.scheme},
                    prediction: {...stock, fromEmptyScene: false},
                    localExtension: {version, parentCandidateId: parent.candidateId,
                        cut, insertedModel: proposal.entity.model, modeId: proposal.modeId, shift_mm: delta,
                        ...(allowTurns ? {suffixYaw_quarterTurns: yawIndex, terminalRebuilt: true} : {}),
                        shiftedEntityIds: shifted.map(entity => entity.id), staticQualified: true, trainingEligible: false}});
            }
        }
    }
    return {version, candidates: [...candidates.values()], counts};
}
