import { digest, initialPrefix, expandPrefix, inferencePair, serializePrefixNode } from './IdealPrefixFeasibility.js';
import { buildIdealTrackPath } from './IdealTrackPath.js';

export const COMPLETION_SEARCH_VERSION = '6.3.8-F6-E-frozen-completion-search-v1';
export function completionSearchTasks() {
    const profiles = [
        { name: 'straight-lean', inventory: { '2.glb': 5, '5.glb': 3, '6.glb': 3, 'MK.glb': 1 } },
        { name: 'turn-balanced', inventory: { '2.glb': 3, '5.glb': 5, '6.glb': 5, 'MK.glb': 1 } },
        { name: 'turn-asymmetric', inventory: { '2.glb': 4, '5.glb': 2, '6.glb': 7, 'MK.glb': 1 } }
    ];
    return [[4, 6], [5, 6], [6, 6]].flatMap(([cols, rows]) => profiles.flatMap(profile =>
        [10, 12].flatMap(targetRouteLength => [0, 1].map(startVariant => {
            const inventory = profile.inventory;
            const workspace = { gridCount: cols, gridCols: cols, gridRows: rows, minLayer: 0, maxLayer: 2 };
            const taskFamilyId = digest({ dimensions: [cols, rows].sort(), straight: inventory['2.glb'],
                turns: [inventory['5.glb'], inventory['6.glb']].sort(), target: targetRouteLength });
            const definition = { inventory, workspace, targetRouteLength,
                startCell: { col: startVariant + 1, row: startVariant + 1, layer: 0 },
                startOutputDirection: startVariant };
            return { ...definition, taskId: `f6e-${digest(definition).slice(0, 20)}`, taskFamilyId,
                rootSeed: 20261101, inventoryProfile: profile.name, startVariant,
                split: 'frozen-development-search-evaluation', formalTrainingEligible: false };
        }))));
}

export async function runCompletionSearch(task, { method = 'rule', maxNodes = 300, beamWidth = 4,
    scoreActions, exhaustive = false } = {}) {
    if (!['rule', 'mlp', 'gnn', 'reference'].includes(method) || !Number.isInteger(maxNodes) || maxNodes < 1
        || !Number.isInteger(beamWidth) || beamWidth < 1 || (method === 'reference') !== exhaustive)
        throw new Error('invalid-completion-search-config');
    if (['mlp', 'gnn'].includes(method) && typeof scoreActions !== 'function') throw new Error('missing-completion-scorer');
    const make = sequence => {
        const centerline = buildIdealTrackPath({ functionalSequence: sequence });
        const partial = sequence.at(-1).modelName !== 'MK.glb';
        if (centerline.failures.some(failure => !(partial && failure.reason === 'unique-terminal-mk-required')))
            throw new Error('completion-centerline-unavailable');
        const nodes = sequence.map(serializePrefixNode);
        return { sequence, nodes, length: centerline.totalLengthCells, id: digest({ taskId: task.taskId, nodes }) };
    };
    let frontier = [make(initialPrefix(task))], nodesExpanded = 0, budgetHit = false;
    const completions = new Map(), trace = []; const begin = performance.now();
    while (frontier.length) {
        const children = [];
        for (const parent of exhaustive ? [frontier.pop()] : frontier) {
            const sequences = expandPrefix(task, parent.sequence, () => {
                if (nodesExpanded >= maxNodes) { budgetHit = true; return false; }
                nodesExpanded++; return true;
            });
            for (const sequence of sequences) {
                const child = make(sequence);
                if (sequence.at(-1).modelName === 'MK.glb') {
                    completions.set(child.id, { candidateId: child.id, taskId: task.taskId,
                        nodes: child.nodes, centerlineLengthCells: child.length,
                        geometryStatus: 'geometry-verified', idealPathStatus: 'not-run',
                        rapierStatus: 'not-run', realityStatus: 'not-tested', formalTrainingEligible: false });
                } else children.push({ ...child, inference: inferencePair(task, parent.sequence, sequence) });
            }
            if (budgetHit) break;
        }
        if (budgetHit) break;
        const unique = [...new Map(children.map(child => [child.id, child])).values()];
        if (['gnn', 'mlp'].includes(method) && unique.length) {
            const probabilities = await scoreActions(method, unique.map(child => child.inference));
            if (probabilities.length !== unique.length || probabilities.some(value => !Number.isFinite(value) || value < 0 || value > 1))
                throw new Error('invalid-completion-probabilities');
            unique.forEach((child, index) => { child.probability = probabilities[index]; });
        }
        unique.sort((a, b) => (['gnn', 'mlp'].includes(method) ? b.probability - a.probability : 0)
            || b.length - a.length || a.id.localeCompare(b.id));
        const retained = exhaustive ? unique : unique.slice(0, beamWidth);
        trace.push({ depth: unique[0]?.sequence.length ?? null, generated: unique.length,
            retained: retained.length, nodesExpanded,
            // One pre-specified pair per cut for after-search diagnosis; never fed back to search.
            diagnosticPair: !exhaustive && unique.length > beamWidth ? {
                kept: { nodes: retained[0].nodes, probability: retained[0].probability ?? null },
                pruned: { nodes: unique[beamWidth].nodes, probability: unique[beamWidth].probability ?? null }
            } : null });
        frontier = exhaustive ? frontier.concat(retained.reverse()) : retained;
    }
    return { version: COMPLETION_SEARCH_VERSION, taskId: task.taskId, method, maxNodes, beamWidth,
        nodesExpanded, elapsedMs: performance.now() - begin,
        budgetStatus: budgetHit ? 'search-budget-exceeded' : 'frontier-exhausted',
        exhaustiveEnumerationCompleted: exhaustive && !budgetHit,
        completeCandidates: [...completions.values()].sort((a, b) => b.centerlineLengthCells - a.centerlineLengthCells || a.candidateId.localeCompare(b.candidateId)),
        trace, probabilityHardFiltering: false };
}

export function summarizeCompletionSearch(records, method) {
    const results = records.map(record => record.results.find(value => value.method === method));
    const found = results.filter(result => result.completeCandidates.length);
    const missed = records.filter(record => record.reference.completeCandidates.length
        && !record.results.find(value => value.method === method).completeCandidates.length);
    const gaps = records.flatMap(record => {
        const result = record.results.find(value => value.method === method);
        return record.reference.completeCandidates.length && result.completeCandidates.length
            ? [record.reference.completeCandidates[0].centerlineLengthCells - result.completeCandidates[0].centerlineLengthCells] : [];
    });
    return { tasks: results.length, completeFoundTasks: found.length, completionRate: found.length / results.length,
        completeCandidates: found.reduce((sum, result) => sum + result.completeCandidates.length, 0),
        knownFeasibleMissedTasks: missed.length,
        nodesExpanded: results.reduce((sum, result) => sum + result.nodesExpanded, 0),
        elapsedMs: results.reduce((sum, result) => sum + result.elapsedMs, 0),
        budgetExceededTasks: results.filter(result => result.budgetStatus === 'search-budget-exceeded').length,
        conditionalMeanGapToReferenceObserved: gaps.length ? gaps.reduce((a, b) => a + b, 0) / gaps.length : null,
        gapComparedTasks: gaps.length };
}
