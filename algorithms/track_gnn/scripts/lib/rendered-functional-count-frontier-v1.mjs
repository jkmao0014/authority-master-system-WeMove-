import assert from 'node:assert/strict';

export const VERSION = 'functional-count-frontier-v1';

export function functionalCount(state) {
    return new Set(state.visits.map(visit => visit.id)).size;
}

export function createFunctionalFrontier(beam) {
    assert(Number.isInteger(beam) && beam > 0);
    let previousCount = Infinity;
    const expandedByCount = {};
    function summary(nodes) {
        const retainedByCount = {};
        for (const node of nodes) {
            const count = functionalCount(node.state);
            retainedByCount[count] = (retainedByCount[count] ?? 0) + 1;
        }
        return {version: VERSION, beamPerFunctionalCount: beam, retainedByCount,
            expandedByCount: {...expandedByCount},
            maximumRetainedFunctionalCount: Math.max(0, ...Object.keys(retainedByCount).map(Number))};
    }
    function retain(nodes) {
        const groups = new Map();
        for (const node of nodes) {
            const count = functionalCount(node.state);
            if (!groups.has(count)) groups.set(count, []);
            groups.get(count).push(node);
        }
        return [...groups.entries()].sort(([a], [b]) => b - a).flatMap(([, group]) =>
            group.sort((a, b) => b.priority - a.priority || a.key.localeCompare(b.key)).slice(0, beam));
    }
    function take(nodes) {
        assert(nodes.length);
        const counts = [...new Set(nodes.map(node => functionalCount(node.state)))].sort((a, b) => b - a);
        const count = counts.find(value => value < previousCount) ?? counts[0];
        previousCount = count;
        expandedByCount[count] = (expandedByCount[count] ?? 0) + 1;
        const index = nodes.findIndex(node => functionalCount(node.state) === count);
        return nodes.splice(index, 1)[0];
    }
    return {retain, take, summary};
}

export function selectFunctionalCandidates(candidates, limit, baseline = []) {
    assert(Number.isInteger(limit) && limit >= 0);
    if (!limit || !candidates.length) return [];
    const byScore = [...candidates].sort((a, b) => b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
    const byCount = [...candidates].sort((a, b) => b.functionalEntities - a.functionalEntities
        || b.staticLength_mm - a.staticLength_mm || b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
    assert(baseline.length <= limit);
    const chosen = baseline.length ? [...baseline] : [byScore[0]], keys = new Set(chosen.map(candidate => candidate.key));
    const counts = new Set(chosen.map(candidate => candidate.functionalEntities));
    for (const candidate of byCount) {
        if (chosen.length >= limit) break;
        if (keys.has(candidate.key) || counts.has(candidate.functionalEntities)) continue;
        chosen.push(candidate);
        keys.add(candidate.key);
        counts.add(candidate.functionalEntities);
    }
    for (const candidate of byScore) {
        if (chosen.length >= limit) break;
        if (keys.has(candidate.key)) continue;
        chosen.push(candidate);
        keys.add(candidate.key);
    }
    return chosen;
}

export async function continueLayerFrontiers(sessions, budget) {
    assert(Number.isInteger(budget) && budget >= 0);
    const layers = [...new Set(sessions.map(row => row.seed.layers))].sort((a, b) => a - b);
    let expanded = 0, rounds = 0;
    const expandedByLayer = {};
    while (expanded < budget && sessions.some(row => row.session.hasFrontier())) {
        rounds++;
        for (const layer of layers) {
            if (expanded >= budget) break;
            const available = sessions.filter(row => row.seed.layers === layer && row.session.hasFrontier());
            available.sort((a, b) => b.session.frontierSummary().maximumRetainedFunctionalCount
                - a.session.frontierSummary().maximumRetainedFunctionalCount
                || a.session.expanded() - b.session.expanded() || a.seed.index - b.seed.index);
            const selected = available[0];
            if (!selected) continue;
            const before = selected.session.expanded();
            await selected.session.advance(1);
            const used = selected.session.expanded() - before;
            expanded += used;
            expandedByLayer[layer] = (expandedByLayer[layer] ?? 0) + used;
        }
    }
    return {expanded, rounds, remaining: budget - expanded, expandedByLayer,
        activeFrontiers: sessions.filter(row => row.session.hasFrontier()).length};
}
