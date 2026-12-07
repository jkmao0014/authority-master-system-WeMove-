import assert from 'node:assert/strict';
import {webForwardModes, nativeKit, validatePose3dInput, finishWebCandidate, candidateStock} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from '../../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy} from '../../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {applyR} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {staticRoute} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {sha, stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

export const VERSION = 'single-layer-surface-randomized-dfs-v2';
const near = (a, b) => Math.abs(a - b) < .02;
export function surfaceModes() {
    return webForwardModes().filter(mode => near(mode.ip[2], 24) && near(mode.op[2], 24)
        && mode.inormal[2] === 0 && mode.onormal[2] === 0
        && mode.localPoints.every(point => near(applyR(mode.r, point)[2], 24)));
}
export function randomSource(seed) {
    let value = seed >>> 0;
    return () => {
        value += 0x6D2B79F5;
        let x = value;
        x = Math.imul(x ^ x >>> 15, x | 1);
        x ^= x + Math.imul(x ^ x >>> 7, x | 61);
        return ((x ^ x >>> 14) >>> 0) / 4294967296;
    };
}
const inArea = (entity, area) => near(entity.center_mm[2], 24)
    && entity.center_mm[0] >= 24 && entity.center_mm[0] <= area.cols * 48 - 24
    && entity.center_mm[1] <= -24 && entity.center_mm[1] >= -area.rows * 48 + 24;
export function surfaceProposals(state, area, modes = surfaceModes()) {
    return alignedModes(state, modes).filter(proposal => inArea(proposal.entity, area));
}
export function pathFamily(plan, inventory) {
    const input = staticRoute({plan}, inventory), bodies = new Map(input.entities.map(entity => [entity.id, entity]));
    const variants = [];
    for (let yaw = 0; yaw < 4; yaw++) {
        const rot = point => {
            let [x, y, z] = point;
            for (let i = 0; i < yaw; i++) [x, y] = [-y, x];
            return [x, y, z].map(value => Math.round(value * 1e4) / 1e4);
        };
        variants.push(stable(input.visits.map((visit, index) => [rot(bodies.get(visit.entityId).center_mm),
            rot(visit.input.position_mm), rot(visit.input.normal), visit.output ? rot(visit.output.position_mm) : null,
            visit.output ? rot(visit.output.normal) : null, plan.visits[index].kind ?? 'terminal'])));
    }
    return sha(variants.sort()[0]);
}
function ordered(proposals, random, state, samplingWeights) {
    const multiplicity = new Map();
    for (const proposal of proposals) {
        const group = proposal.entity.model + ':' + proposal.alreadyPlaced;
        multiplicity.set(group, (multiplicity.get(group) ?? 0) + 1);
    }
    return proposals.map(proposal => {
        const group = proposal.entity.model + ':' + proposal.alreadyPlaced;
        const used = state.entities.filter(entity => entity.model === proposal.entity.model).length;
        const remaining = state.inventory[proposal.entity.model] - used;
        const guide = ['straight', 'quarter-arc'].includes(proposal.visit.kind) ? 1 : .15;
        const phase = state.visits.length < 3 ? 'early' : 'late';
        const evidence = samplingWeights[proposal.entity.model + ':' + proposal.visit.kind + ':' + phase];
        const empiricalWeight = evidence == null ? 1 : Math.max(.01, Math.min(1, evidence));
        const weight = empiricalWeight * guide * (proposal.alreadyPlaced ? .25 : Math.max(1, remaining)) / multiplicity.get(group);
        return {proposal, order: -Math.log(Math.max(Number.MIN_VALUE, random())) / weight};
    }).sort((a, b) => a.order - b.order || a.proposal.modeId.localeCompare(b.proposal.modeId))
        .map(row => row.proposal);
}

export function createSingleLayerSampler(raw, {samplingWeights = {}} = {}) {
    assert(Object.values(samplingWeights).every(weight => Number.isFinite(weight) && weight > 0));
    const rawSingle = {...raw, minimumLayers: 1, maxLayers: 1};
    const input = validatePose3dInput(rawSingle);
    const inventory = input.nativeInventory, area = {cols: input.cols, rows: input.rows, maxLayers: 1};
    const modes = surfaceModes(), policy = createGravityPolicy(), kit = nativeKit(rawSingle);
    const stats = {rootAttempts: 0, rootRejected: 0, walks: 0, appendAttempts: 0, appendRejected: 0,
        acceptedActions: 0, backtracks: 0, finishChecks: 0, completed: 0, noWitness: 0, gnnCalls: 0};
    const empty = {inventory, entities: [], visits: []}, roots = [];
    for (const mode of modes.filter(mode => mode.inormal[0] === 0 && mode.inormal[1] === -1 && inventory[mode.model])) {
        const entity = {id: 'start', model: mode.model, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw,
            center_mm: [48 * Math.floor(input.cols / 2) + 24, -48 * Math.floor(input.rows / 2) - 24, 24]};
        const visit = {id: 'start', input: mode.input, output: mode.output, kind: mode.kind,
            provenance: mode.provenance, witness: mode.localPoints, closedVertical: false};
        stats.rootAttempts++;
        const variants = appendForwardVariants(empty, {modeId: mode.id, entity, visit, alreadyPlaced: false}, modes,
            {maximumVariants: 1, maximumSupportPops: 1});
        if (!variants.length) {stats.rootRejected++; continue;}
        assert.equal(variants[0].state.entities.length, 1);
        roots.push({modeId: mode.id, state: variants[0].state});
    }
    assert(roots.length, 'No legal surface release root');
    function walk({seed, rootIndex, targetBodies = 10, maximumAttempts = 128, maximumVisits = 32}) {
        assert(Number.isInteger(targetBodies) && targetBodies >= 2 && targetBodies <= 15);
        const root = roots[rootIndex % roots.length], random = randomSource(seed), stack = [];
        let attempts = 0;
        stats.walks++;
        const push = state => stack.push({state, choices: null, index: 0, finishTried: false});
        push(root.state);
        while (stack.length && attempts < maximumAttempts) {
            const frame = stack.at(-1), state = frame.state;
            if (!frame.finishTried) {
                frame.finishTried = true;
                if (new Set(state.visits.map(visit => visit.id)).size + 1 >= targetBodies) {
                    stats.finishChecks++;
                    const candidate = finishWebCandidate(state, kit, area, policy);
                    if (candidate) {
                        const counts = candidateStock(candidate);
                        assert(counts.functionalEntities >= targetBodies && counts.totalEntities <= 16 && counts.supportEntities === 0);
                        assert(candidate.plan.entities.every(entity => near(entity.center_mm[2], 24)));
                        candidate.plan.title = '单层表面通道自动采样';
                        candidate.scheme.name = '单层自动采样 · ' + counts.totalEntities + '块 · 无GNN评分';
                        candidate.scheme.description = '按原始通道随机化回溯搜索，单层且库存总量不超过16块，运行结果以物理复核记录为准。';
                        const route = staticRoute(candidate, inventory), identity = physicalKey(route);
                        stats.completed++;
                        return {candidate, counts, physicalKey: identity, familyKey: pathFamily(candidate.plan, inventory),
                            rootModeId: root.modeId, attempts, targetBodies};
                    }
                }
            }
            if (state.visits.length >= maximumVisits) {stack.pop(); stats.backtracks++; continue;}
            frame.choices ??= ordered(surfaceProposals(state, area, modes), random, state, samplingWeights);
            if (frame.index >= frame.choices.length) {stack.pop(); stats.backtracks++; continue;}
            const proposal = frame.choices[frame.index++];
            attempts++; stats.appendAttempts++;
            const child = appendForwardVariants(state, proposal, modes, {maximumVariants: 1, maximumSupportPops: 1})
                .find(child => policy.joint(child.state.entities, state.visits.at(-1), proposal.visit).passed);
            if (!child) {stats.appendRejected++; continue;}
            stats.acceptedActions++;
            push(child.state);
        }
        stats.noWitness++;
        return {candidate: null, attempts, targetBodies, rootModeId: root.modeId};
    }
    return {walk, stats, roots, modes, input, inventory, area, policy,
        scope: 'Original catalog top-plane continuous channels; one 48-mm layer; upright ground MK. All aligned proposals in this space have positive sampling probability. Bounded randomized DFS, not exhaustive enumeration. No GNN, teacher layout, fixed suffix, extra stock or altered physics.'};
}
