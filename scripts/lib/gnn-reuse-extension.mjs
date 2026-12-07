import {multiLevelModes, passageUsage} from '../../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {worldPort, quaternion} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {alignedModes, appendForwardVariants} from '../../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v4.mjs';
import {createSupportedGroovePolicy} from '../../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {nativeKit, finishWebCandidate, candidateStock, validatePose3dInput} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {sha} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

export const VERSION = 'complete-reuse-route-front-and-tail-extension-v1';
const near = (a, b) => Math.hypot(...a.map((value, axis) => value - b[axis])) < .00002;
const inside = (body, input) => body.center_mm[0] >= 24 && body.center_mm[0] <= input.cols * 48 - 24
    && body.center_mm[1] <= -24 && body.center_mm[1] >= -input.rows * 48 + 24
    && body.center_mm[2] >= 24 && body.center_mm[2] <= input.maxLayers * 48 - 24;
const toVisit = (body, mode) => ({id: body.id, input: mode.input, output: mode.output,
    kind: mode.kind, provenance: mode.provenance, witness: mode.localPoints,
    closedVertical: mode.kind === 'straight' && ['2', '3', '4', '5', '6'].includes(body.model)
        && near(mode.ip, [0, 0, 24]) && near(mode.op, [0, 0, -24])
        && mode.inormal[2] === 1 && mode.onormal[2] === -1});

function complete(state, parent, input, kind, addedModel) {
    const {nativeInventory, ...rawInput} = input;
    const candidate = finishWebCandidate({...state, inventory: nativeInventory}, nativeKit(rawInput),
        {cols: input.cols, rows: input.rows, maxLayers: input.maxLayers}, createSupportedGroovePolicy());
    if (!candidate || candidate.plan.entities.some(body => !inside(body, input))) return null;
    const stock = candidateStock(candidate);
    const candidateId = 'reuse-grow-' + nativeKey(candidate.plan).slice(0, 24);
    candidate.scheme = {...candidate.scheme, scheme_id: candidateId,
        name: '上下复用逐段延长 · 待物理复核',
        description: '从已验证基准局部延长，真实承托计入16块库存，方案携带完整物理参数。',
        ball: structuredClone(parent.static.scheme.ball)};
    return {candidateId, static: {geometryFamily: 'rendered-pose3d', plan: candidate.plan, scheme: candidate.scheme},
        prediction: stock, reuse: passageUsage(candidate.plan),
        localExtension: {version: VERSION, parentCandidateId: parent.candidateId, kind, addedModel,
            addedBodies: candidate.plan.entities.filter(body => !parent.static.plan.entities.some(old => old.id === body.id)).length,
            removedBodies: parent.static.plan.entities.filter(body => !candidate.plan.entities.some(next => next.id === body.id)).length,
            bodyCountChange: stock.totalEntities - parent.static.plan.entities.length, fromEmptyGNN: false}};
}

export function extendReuseReference(parent, rawInput) {
    const input = validatePose3dInput(rawInput), plan = parent.static.plan;
    const modes = multiLevelModes(), horizontal = modes.filter(mode => mode.inormal[2] === 0
        && mode.onormal[2] === 0 && mode.localPoints.every(point => Math.abs(
            mode.r[2].reduce((sum, value, axis) => sum + value * point[axis], 0) - mode.ip[2]) < .00002));
    const candidates = new Map(), counts = {tailProposals: 0, frontProposals: 0, staticAccepted: 0};
    const keep = (state, kind, addedModel) => {
        const candidate = complete(state, parent, input, kind, addedModel);
        if (candidate) candidates.set(candidate.candidateId, candidate);
    };
    const tail = {inventory: input.nativeInventory,
        entities: plan.entities.filter(body => body.id !== 'finish'), visits: plan.visits.slice(0, -1)};
    for (const proposal of alignedModes(tail, horizontal)) {
        if (proposal.alreadyPlaced || !inside(proposal.entity, input)) continue;
        counts.tailProposals++;
        for (const child of appendForwardVariants(tail, proposal, modes, {maximumVariants: 2, maximumSupportPops: 48}))
            keep(child.state, 'append-after-reuse', proposal.entity.model);
    }
    const first = plan.visits[0], target = worldPort(plan.entities.find(body => body.id === first.id), first.input);
    for (const mode of horizontal) {
        if (!near(mode.onormal, target.normal.map(value => -value))) continue;
        const proposed = target.position_mm.map((value, axis) => value - mode.op[axis]);
        const center_mm = proposed.map(value => 24 + 48 * Math.round((value - 24) / 48));
        if (!near(proposed, center_mm) || plan.entities.some(body => near(body.center_mm, center_mm))) continue;
        const body = {id: 'prepend-' + sha(mode.id + center_mm.join(',')).slice(0, 18), model: mode.model,
            center_mm, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
        if (!inside(body, input) || body.center_mm[2] > Math.max(...plan.entities.map(body => body.center_mm[2]))) continue;
        counts.frontProposals++;
        const proposal = {entity: body, visit: toVisit(body, mode), modeId: mode.id, alreadyPlaced: false};
        const state = {inventory: input.nativeInventory, entities: plan.entities, visits: []};
        for (const child of appendForwardVariants(state, proposal, modes, {maximumVariants: 2, maximumSupportPops: 48}))
            keep({...child.state, visits: [proposal.visit, ...plan.visits.slice(0, -1)]}, 'prepend-with-real-bearings', body.model);
    }
    counts.staticAccepted = candidates.size;
    return {version: VERSION, candidates: [...candidates.values()], counts};
}

export function thirdLayerCaps(parent, rawInput) {
    const input = validatePose3dInput({...rawInput, maxLayers: 3}), plan = parent.static.plan;
    const previous = plan.visits[1], old = plan.entities.find(body => body.id === previous.id);
    if (old.model !== '11') return [];
    const outlet = worldPort(old, previous.output), modes = multiLevelModes(), candidates = new Map();
    for (const descent of modes.filter(mode => mode.model === '11' && mode.inormal[2] === 1
        && near(mode.op, outlet.position_mm.map((value, axis) => value - old.center_mm[axis]))
        && near(mode.onormal, outlet.normal))) {
        const body = {...old, r: descent.r, quaternion_xyzw: quaternion(descent.r)};
        const target = worldPort(body, descent.input);
        for (const cap of modes.filter(mode => mode.onormal[2] === -1 && mode.kind === 'quarter-arc')) {
            const proposed = target.position_mm.map((value, axis) => value - cap.op[axis]);
            const center_mm = proposed.map(value => 24 + 48 * Math.round((value - 24) / 48));
            if (!near(proposed, center_mm) || center_mm[2] !== 120) continue;
            const upper = {id: 'upper-cap-' + cap.id.slice(0, 16), model: cap.model,
                center_mm, r: cap.r, quaternion_xyzw: cap.quaternion_xyzw};
            if (!inside(upper, input) || plan.entities.some(entity => near(entity.center_mm, center_mm))) continue;
            // The rotated 11 has a closed lower edge. Its downward outlet can
            // enter MK directly while every actual supporting column is retained.
            const needed = new Set([body.id]);
            const available = [...plan.entities.filter(entity => entity.id !== 'finish' && entity.id !== old.id
                && entity.id !== plan.visits[2].id), body];
            const above = [upper, body];
            for (const current of above) for (let z = current.center_mm[2] - 48; z > 24; z -= 48) {
                const lower = available.find(entity => near(entity.center_mm,
                    [current.center_mm[0], current.center_mm[1], z]));
                if (lower) needed.add(lower.id);
            }
            const finish = {id: 'finish', model: 'MK', center_mm: [...outlet.position_mm.slice(0, 2), 24],
                r: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], quaternion_xyzw: [0, 0, 0, 1]};
            const base = {inventory: input.nativeInventory,
                entities: [...available.filter(entity => needed.has(entity.id)), finish], visits: []};
            const proposal = {entity: upper, visit: toVisit(upper, cap), modeId: cap.id, alreadyPlaced: false};
            for (const child of appendForwardVariants(base, proposal, modes, {maximumVariants: 2, maximumSupportPops: 48})) {
                const state = {...child.state, visits: [proposal.visit, toVisit(body, descent)]};
                const candidate = complete(state, parent, input, 'third-layer-original-channel-cap', cap.model);
                if (candidate) candidates.set(candidate.candidateId, candidate);
            }
        }
    }
    const bores = ['2', '3', '4', '5', '6'].map(model => modes.find(mode => mode.model === model
        && mode.kind === 'straight' && mode.inormal[2] === 1 && mode.onormal[2] === -1
        && near(mode.ip, [0, 0, 24]) && near(mode.op, [0, 0, -24]))).filter(Boolean);
    const registerColumn = (cap, middle) => {
        const topBody = {id: 'column-top-' + cap.id.slice(0, 12), model: cap.model,
            center_mm: [312, -312, 120], r: cap.r, quaternion_xyzw: cap.quaternion_xyzw};
        const middleBody = {id: 'column-middle-' + middle.id.slice(0, 12), model: middle.model,
            center_mm: [312, -312, 72], r: middle.r, quaternion_xyzw: middle.quaternion_xyzw};
        const state = {inventory: input.nativeInventory, entities: [topBody, middleBody],
            visits: [toVisit(topBody, cap), toVisit(middleBody, middle)]};
        const candidate = complete(state, parent, input, 'third-layer-registered-column-control', cap.model);
        if (candidate) candidates.set(candidate.candidateId, candidate);
    };
    const topBore = bores.find(mode => mode.model === '2'), bottomBore = bores.find(mode => mode.model === '4');
    if (topBore && bottomBore) registerColumn(topBore, bottomBore);
    const approaches = new Map();
    for (const cap of modes.filter(mode => mode.model === '11' && mode.inormal[2] === 0
        && mode.onormal[2] === -1 && near(mode.op, [0, 0, -24]) && Math.abs(mode.ip[2]) < .00002)) {
        const key = cap.inormal.join(',');
        if (!approaches.has(key)) approaches.set(key, cap);
    }
    for (const cap of approaches.values()) for (const middle of bores) registerColumn(cap, middle);
    return [...candidates.values()];
}
