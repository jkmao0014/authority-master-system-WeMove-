import {sha, stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {applyR} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
const rotations = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
];
const multiply = (a, b) => a.map(row => b[0].map((_, column) => row.reduce((sum, value, index) => sum + value * b[index][column], 0)));
export function trainingStructureKey(plan) {
    const anchor = plan.entities.find(entity => entity.id === plan.visits[0].id).center_mm;
    const signatures = rotations.map(rotation => {
        const byId = new Map(plan.entities.map(entity => [entity.id, {
            model: entity.model,
            center: applyR(rotation, entity.center_mm.map((value, index) => index < 2 ? value - anchor[index] : value)),
            rotation: multiply(rotation, entity.r)
        }]));
        return stable({entities: [...byId.values()].sort((a, b) => stable(a).localeCompare(stable(b))),
            visits: plan.visits.map(visit => ({entity: byId.get(visit.id), input: visit.input, output: visit.output}))});
    });
    return sha(signatures.sort()[0]);
}
