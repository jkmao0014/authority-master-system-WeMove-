import {worldPort} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {webForwardModes, nativeKit, candidateStock, finishWebCandidate, validatePose3dInput} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';

const near = (a, b) => Math.hypot(...a.map((value, index) => value - b[index])) < .00002;
export function fitsInventory(entry, input) {
    const counts = {};
    for (const body of entry.static.plan.entities) counts[body.model] = (counts[body.model] ?? 0) + 1;
    return entry.static.plan.entities.length <= 16
        && Object.entries(counts).every(([model, count]) => count <= (input.inventory[model + '.glb'] ?? 0));
}

// Physical results transfer only for identical geometry. Replacement candidates require fresh simulation.
export function adaptRouteToKit(parent, rawInput) {
    if (fitsInventory(parent, rawInput)) return [parent];
    const input = validatePose3dInput(rawInput), plan = parent.static.plan, counts = {};
    for (const body of plan.entities) counts[body.model] = (counts[body.model] ?? 0) + 1;
    const excess = Object.keys(counts).filter(model => counts[model] > (input.nativeInventory[model] ?? 0));
    if (excess.length !== 1 || counts[excess[0]] !== input.nativeInventory[excess[0]] + 1) return [];
    const candidates = new Map();
    for (const body of plan.entities.filter(entity => entity.model === excess[0])) {
        const visits = plan.visits.filter(visit => visit.id === body.id);
        if (visits.length !== 1 || !visits[0].output) continue;
        const visit = visits[0], oldInput = worldPort(body, visit.input), oldOutput = worldPort(body, visit.output);
        for (const mode of webForwardModes().filter(mode => mode.kind === 'straight' && (counts[mode.model] ?? 0) < input.nativeInventory[mode.model])) {
            const replacement = {...body, model: mode.model, r: mode.r, quaternion_xyzw: mode.quaternion_xyzw};
            const inlet = worldPort(replacement, mode.input), outlet = worldPort(replacement, mode.output);
            if (!near(oldInput.position_mm, inlet.position_mm) || !near(oldInput.normal, inlet.normal)
                || !near(oldOutput.position_mm, outlet.position_mm) || !near(oldOutput.normal, outlet.normal)) continue;
            const replacementVisit = {...visit, input: mode.input, output: mode.output, kind: mode.kind, witness: mode.localPoints};
            const state = {inventory: input.nativeInventory,
                entities: plan.entities.map(entity => entity.id === body.id ? replacement : entity),
                visits: plan.visits.slice(0, -1).map(value => value.id === body.id ? replacementVisit : value)};
            const result = finishWebCandidate(state, nativeKit(rawInput), {cols: input.cols, rows: input.rows, maxLayers: input.maxLayers});
            if (!result) continue;
            const candidateId = 'kit-adapt-' + nativeKey(result.plan).slice(0, 24);
            if (candidates.has(candidateId)) continue;
            result.scheme = {...result.scheme, scheme_id: candidateId, name: '库存适配 · 局部延长验证'};
            const entry = {candidateId, environmentHash: parent.environmentHash,
                static: {geometryFamily: 'rendered-pose3d', plan: result.plan, scheme: result.scheme},
                prediction: {...candidateStock(result), fromEmptyScene: false},
                localAdaptation: {parentCandidateId: parent.candidateId, replacedEntityId: body.id,
                    previousModel: body.model, replacementModel: mode.model, modeId: mode.id, trainingEligible: false}};
            if (fitsInventory(entry, rawInput)) candidates.set(candidateId, entry);
        }
    }
    return [...candidates.values()];
}
