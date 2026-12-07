import {appendForwardVariants as originalAppend, alignedModes} from './rendered-forward-pose3d-v3.mjs';
import {nativeKey} from './rendered-pose3d-search-v2.mjs';

export {alignedModes};
export const VERSION = 'model-diverse-functional-bearing-portfolio-v4';

export function appendForwardVariants(state, proposal, modes, limits = {}) {
    const maximum = limits.maximumVariants ?? 6, results = [], seen = new Set(), covered = new Set();
    const existing = new Set(state.entities.map(entity => entity.id));
    const used = {};
    for (const entity of [...state.entities, ...(proposal.alreadyPlaced ? [] : [proposal.entity])])
        used[entity.model] = (used[entity.model] ?? 0) + 1;
    let available = state;
    for (let round = 0; round < 3; round++) {
        const children = originalAppend(available, proposal, modes, {...limits, maximumVariants: maximum});
        let addedBearing = false;
        for (const child of children) {
            const restored = {...child, state: {...child.state, inventory: state.inventory}};
            const key = nativeKey(restored.state);
            const supporting = child.action.newEntities.filter(entity => entity.id !== proposal.entity.id && !existing.has(entity.id));
            for (const entity of supporting) {covered.add(entity.model); addedBearing = true;}
            if (seen.has(key)) continue;
            seen.add(key);
            results.push({...restored, evidence: {...child.evidence, bearingPortfolioVersion: VERSION}});
        }
        if (!addedBearing || proposal.alreadyPlaced) break;
        // A temporary availability mask asks the original constructor for other
        // bearing models. Every emitted state retains the actual task inventory.
        const inventory = {...state.inventory};
        for (const model of covered) inventory[model] = used[model] ?? 0;
        available = {...state, inventory};
    }
    const groups = new Map();
    for (const child of results) {
        const supporting = child.action.newEntities.filter(entity => entity.id !== proposal.entity.id && !existing.has(entity.id));
        const key = supporting.map(entity => entity.model).sort().join(',');
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(child);
    }
    const buckets = [...groups.values()], selected = [];
    for (let index = 0; selected.length < maximum && buckets.some(bucket => bucket[index]); index++)
        for (const bucket of buckets) if (bucket[index] && selected.length < maximum) selected.push(bucket[index]);
    return selected;
}
