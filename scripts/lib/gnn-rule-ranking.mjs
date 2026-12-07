import assert from 'node:assert/strict';
import {webForwardModes, completionModes} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';

export const RULE_VERSION = 'registered-traversed-channel-length-v1';
const length = points => points.slice(1).reduce((total, point, index) => total
    + Math.hypot(...point.map((value, axis) => value - points[index][axis])), 0);
const key = (model, rotation, input, output) => JSON.stringify([model, rotation, input, output]);
let channelLengths;
function lengths() {
    if (channelLengths) return channelLengths;
    channelLengths = new Map([...webForwardModes(), ...completionModes()].map(mode =>
        [key(mode.model, mode.r, mode.input, mode.output), length(mode.localPoints)]));
    return channelLengths;
}

export function registeredRouteLength(input) {
    const entities = new Map(input.entities.map(entity => [entity.id, entity]));
    return input.visits.reduce((total, visit) => {
        const entity = entities.get(visit.entityId);
        assert(entity, 'Rule route references a missing body');
        if (entity.model === 'MK') {
            const channels = renderedCatalog().proof.models.find(model => model.modelId === 'rendered/MK').channels;
            const channel = channels.find(channel => channel.terminal && channel.inputPortId === visit.input.portId);
            if (channel) return total + length(channel.path.points);
            assert.equal(visit.input.portId, 'z+:1', 'Unknown MK terminal approach');
            return total + 32;
        }
        const value = lengths().get(key(entity.model, entity.rotation, visit.input.portId, visit.output.portId));
        assert(Number.isFinite(value), 'Rule route uses an unregistered channel: '
            + key(entity.model, entity.rotation, visit.input.portId, visit.output.portId));
        return total + value;
    }, 0);
}

export async function ruleScores(items) {
    return items.map(item => {
        const {input} = item;
        const route = item.kind === 'action' ? {
            entities: [...input.state.entities, ...input.action.newEntities],
            visits: [...input.state.visits, input.action.visit]
        } : input;
        assert(item.kind === 'action' || item.kind === 'route');
        const score = registeredRouteLength(route);
        return {score, ruleLength_mm: score, probability: null, movingTime_s: null};
    });
}
