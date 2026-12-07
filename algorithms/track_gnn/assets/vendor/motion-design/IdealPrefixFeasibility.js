import { createHash } from 'node:crypto';
import { listFreeDurationVerifiedModes, createFreeDurationPlacement,
    buildFreeDurationConnection, insideFreeDurationWorkspace } from './FreeDurationPlanner.js';
import { buildIdealTrackPath } from './IdealTrackPath.js';
import { cellKey, moveCell } from './Math.js';

export const FEASIBILITY_VERSION = '6.3.8-F6-D-completion-feasibility-v1';
export const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
export const serializePrefixNode = (node, sequenceIndex) => ({ sequenceIndex,
    modelName: node.modelName, modeId: node.modeId, ability: node.mode.ability,
    col: node.col, row: node.row, layer: node.layer, rotation: node.rotation,
    geometryPorts: node.mode.geometryPorts });
const models = ['2.glb', '5.glb', '6.glb', 'MK.glb'];

export function initialPrefix(task) {
    const mode = listFreeDurationVerifiedModes()['2.glb'].find(value => value.outputDir === task.startOutputDirection);
    const node = mode && createFreeDurationPlacement('2.glb', mode, task.startCell, 0);
    if (!node || task.inventory['2.glb'] < 1 || !insideFreeDurationWorkspace(node, task.workspace))
        throw new Error('invalid-feasibility-start');
    return [node];
}

// All callers share the same static port/stock/space constraints. No probability gate.
export function expandPrefix(task, sequence, charge = () => true) {
    if (sequence.length >= task.targetRouteLength || sequence.at(-1).modelName === 'MK.glb') return [];
    const table = listFreeDurationVerifiedModes(), previous = sequence.at(-1);
    const position = moveCell(previous, previous.mode.outputDir);
    const final = sequence.length + 1 === task.targetRouteLength, children = [];
    for (const model of final ? ['MK.glb'] : models.slice(0, 3)) {
        for (const mode of table[model]) {
            if (mode.inputTravelDir !== previous.mode.outputDir) continue;
            if (!charge()) return children;
            if (sequence.filter(node => node.modelName === model).length >= task.inventory[model]) continue;
            if (!insideFreeDurationWorkspace(position, task.workspace)) continue;
            if (sequence.some(node => cellKey(node) === cellKey(position))) continue;
            const next = createFreeDurationPlacement(model, mode, position, sequence.length);
            const edge = buildFreeDurationConnection(previous, next, final ? 'capture' : 'contact');
            if (!edge.geometry.hardConstraintPassed) continue;
            children.push([...sequence, next]);
        }
    }
    return children;
}

export function proveCompletion(task, prefix, maxNodes = 2000) {
    if (!Number.isInteger(maxNodes) || maxNodes < 1) throw new Error('invalid-proof-budget');
    let nodesExpanded = 0, budgetHit = false;
    const stack = [prefix];
    while (stack.length) {
        const sequence = stack.pop();
        if (sequence.length === task.targetRouteLength && sequence.at(-1).modelName === 'MK.glb') {
            const path = buildIdealTrackPath({ functionalSequence: sequence });
            if (path.status !== 'available' || path.failures.length) throw new Error('invalid-completion-witness');
            return { completionStatus: 'feasible-witness', feasibilityLabel: 1, feasibilityMask: true,
                nodesExpanded, exhaustiveEnumerationCompleted: false,
                witness: { nodes: sequence.map(serializePrefixNode), centerlineLengthCells: path.totalLengthCells },
                labelSource: 'verified-static-port-constrained-DFS-witness' };
        }
        const children = expandPrefix(task, sequence, () => {
            if (nodesExpanded >= maxNodes) { budgetHit = true; return false; }
            nodesExpanded++; return true;
        });
        if (budgetHit) break;
        stack.push(...children.reverse());
    }
    return { completionStatus: budgetHit ? 'unknown-budget' : 'infeasible-exhaustive',
        feasibilityLabel: budgetHit ? null : 0, feasibilityMask: !budgetHit,
        nodesExpanded, exhaustiveEnumerationCompleted: !budgetHit, witness: null,
        labelSource: budgetHit ? 'bounded-search-unresolved' : 'verified-static-port-exhaustive-DFS' };
}

export function inferencePair(task, parent, child) {
    const nodes = parent.map(serializePrefixNode), childNodes = child.map(serializePrefixNode);
    const context = { remainingInventory: Object.fromEntries(models.map(model =>
        [model, task.inventory[model] - parent.filter(node => node.modelName === model).length])),
        targetRouteLength: task.targetRouteLength, workspace: task.workspace,
        originCell: [parent[0].col, parent[0].row, parent[0].layer] };
    const decisionStateId = digest({ nodes, context });
    return { state: { decisionStateId, nodes, prefixLength: parent.length, context },
        action: { actionId: digest({ childNodes, context }), nextNode: childNodes.at(-1) } };
}
