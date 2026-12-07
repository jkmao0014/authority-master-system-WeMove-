import assert from 'node:assert/strict';
import {createFunctionalFrontier, functionalCount} from './rendered-functional-count-frontier-v1.mjs';

export const VERSION = 'all-aligned-modes-depth-bursts-v1';
export const POLICY = Object.freeze({rootWarmup: 1, layerBurst: 4, scoreExplorationInterval: 4});

export function createDepthFrontier(beam) {
    const original = createFunctionalFrontier(beam);
    const expandedByCount = {};
    let expansions = 0;
    return {
        retain: original.retain,
        take(nodes) {
            assert(nodes.length);
            expansions++;
            const exploreScore = expansions % POLICY.scoreExplorationInterval === 0;
            const ordered = [...nodes].sort((a, b) =>
                (exploreScore ? 0 : functionalCount(b.state) - functionalCount(a.state))
                || b.priority - a.priority || a.key.localeCompare(b.key));
            const node = ordered[0], count = functionalCount(node.state);
            expandedByCount[count] = (expandedByCount[count] ?? 0) + 1;
            return nodes.splice(nodes.indexOf(node), 1)[0];
        },
        summary(nodes) {
            const deepest = Math.max(0, ...nodes.map(node => functionalCount(node.state)));
            return {...original.summary(nodes), version: VERSION, expandedByCount: {...expandedByCount},
                deepestPriority: Math.max(-1e300, ...nodes.filter(node => functionalCount(node.state) === deepest)
                    .map(node => node.priority))};
        }
    };
}

export async function advanceCoverageFrontiers(sessions, budget, progress = () => {}) {
    assert(Number.isInteger(budget) && budget >= 0);
    let expanded = 0, warmupExpanded = 0;
    const expandedByLayer = {};
    async function advance(row, allowance, phase) {
        const before = row.session.expanded();
        await row.session.advance(Math.min(allowance, budget - expanded));
        const used = row.session.expanded() - before;
        expanded += used;
        expandedByLayer[row.seed.layers] = (expandedByLayer[row.seed.layers] ?? 0) + used;
        progress({phase, layers: row.seed.layers, root: row.seed.index, used, expanded});
        return used;
    }
    for (const row of sessions) {
        if (expanded >= budget) break;
        warmupExpanded += await advance(row, POLICY.rootWarmup, 'root-warmup');
    }
    const layers = [...new Set(sessions.map(row => row.seed.layers))].sort((a, b) => a - b);
    while (expanded < budget && sessions.some(row => row.session.hasFrontier())) {
        for (const layer of layers) {
            if (expanded >= budget) break;
            const available = sessions.filter(row => row.seed.layers === layer && row.session.hasFrontier());
            available.sort((a, b) => {
                const left = a.session.frontierSummary(), right = b.session.frontierSummary();
                return right.maximumRetainedFunctionalCount - left.maximumRetainedFunctionalCount
                    || right.deepestPriority - left.deepestPriority
                    || a.session.expanded() - b.session.expanded() || a.seed.index - b.seed.index;
            });
            if (available.length) await advance(available[0], POLICY.layerBurst, 'layer-depth-burst');
        }
    }
    return {expanded, warmupExpanded, expandedByLayer, remaining: budget - expanded,
        activeFrontiers: sessions.filter(row => row.session.hasFrontier()).length};
}
