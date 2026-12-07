import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { createGeneralObserverContract } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { addReverseUpperChannels } from './reverse-upper-single-reuse.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';

export const PILOT_VERSION = 'eight-turn-structural-coverage-p31-v1';
export const PILOT_SEED = 20261021;
const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]], rotations = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const stock = { '1.glb': 16, '2.glb': 16, '4.glb': 8, '5.glb': 8, '6.glb': 8, '7.glb': 8, '8.glb': 8, '9.glb': 2, '10.glb': 2, '11.glb': 2, 'MK.glb': 1 };
const mode = (modelName, from, to) => rotations.flatMap(rotation => supportedChannelModes({ modelName, rotation }))
    .find(m => m.entryLane === 'top' && m.inputTravelDir === from && m.outputDir === to);

// Conservative SHAPE descriptor: ignore translation, rotation, reflection, start index,
// straight-run lengths and model substitutions. This is NOT statistical independence.
export function canonicalLoopTurns(word) {
    if (!/^[LR]+$/.test(word)) throw Error('P31-invalid-loop-word');
    const reflect = s => [...s].map(x => x === 'L' ? 'R' : 'L').join('');
    const variants = [word, reflect(word), [...word].reverse().join(''), reflect([...word].reverse().join(''))];
    return variants.flatMap(s => [...s].map((_, i) => s.slice(i) + s.slice(0, i))).sort(cmp)[0];
}
export function upperTurnWord(candidate) {
    let word = '';
    for (const id of candidate.walk) {
        const n = candidate.graph.nodes.find(n => n.channelId === id);
        if (n.mode.ability === 'drop' || n.mode.entryLane !== 'top') break;
        const delta = (n.mode.outputDir - n.mode.inputTravelDir + 4) % 4;
        if (delta === 1) word += 'R'; else if (delta === 3) word += 'L'; else if (delta !== 0) throw Error('P31-unregistered-turn');
    }
    return word;
}

export function enumerateEightTurnLoops() {
    // Fixed start (4,3) north; registered 11 drop at (4,4) returns north
    // into a DIFFERENT lower hole in the start entity. At most 15 non-MK entities.
    const result = [], occupied = new Set(['4,3']), start = { col: 4, row: 3, from: 3, to: 3 };
    let expanded = 0;
    function visit(col, row, incoming, path, turns) {
        expanded++;
        if (col < 1 || row < 1 || col > 8 || row > 8 || occupied.has(`${col},${row}`)) return;
        if (col === 4 && row === 4) {
            if (incoming === 3 && turns === 8) result.push([...path, { col, row, from: 3, to: 3, drop: true }]);
            return;
        }
        // Reserve one slot for drop and one for MK. Bound before allocating GLB graphs.
        if (path.length >= 14 || turns > 8 || path.length + Math.abs(col - 4) + Math.abs(row - 4) > 15) return;
        occupied.add(`${col},${row}`);
        for (const delta of [0, 1, 3]) {
            const to = (incoming + delta) % 4, nextTurns = turns + Number(delta !== 0);
            if (nextTurns > 8) continue;
            visit(col + dirs[to][0], row + dirs[to][1], to, [...path, { col, row, from: incoming, to }], nextTurns);
        }
        occupied.delete(`${col},${row}`);
    }
    visit(4, 2, 3, [start], 0);
    return { paths: result, expanded };
}

function assemble(graph, nodes, end, args, recipe, ancestry) {
    const last = nodes.at(-1);
    const taskInput = { inventory: graph.inventory, workspace: graph.workspace, startModel: nodes[0].modelName,
        startMode: nodes[0].modeId, initialization: 'frozen-baseline-above-GLB-bounds' };
    // SAME task hashing and ancestor keys as P27: new ids cannot launder relatives.
    const taskFamilyId = 'p27-task-' + hash(taskInput).slice(0, 16);
    const body = { graph, walk: nodes.map(n => n.channelId), endChannelId: end.channelId,
        terminalTransfer: { type: 'passive-flight' }, proposedFlight: { from: last.channelId, to: end.channelId,
            type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null },
        taskId: taskFamilyId + '-development', taskFamilyId,
        routeFamilyId: 'p26-four-turn-reverse-start-return-family', routeLineageId: 'p26-four-turn-reverse-start-return-lineage', ancestry,
        recipe, generationPurpose: 'structural-coverage-pilot-not-independent-holdout', trainingEligible: false, formalTrainingEligible: false };
    const candidate = { version: PILOT_VERSION, candidateId: 'p31-' + hash(body).slice(0, 20), ...body };
    const contract = createGeneralObserverContract(candidate, args.basinEvidence), release = auditPhysicalRelease(candidate, args.root);
    if (release.status !== 'reference-clearance-compatible') throw Error('P31-release-pending');
    const plannedReusedEntities = contract.plannedReusedEntities;
    return { candidate, release, signature: physicalLayoutSignature(candidate), upperTurnWord: upperTurnWord(candidate),
        structuralShapeKey: canonicalLoopTurns(upperTurnWord(candidate)),
        stratum: plannedReusedEntities.length === 1 ? 'single-reuse' : 'multiple-reuse',
        geometryAudit: { functionalEntities: graph.entities.filter(e => e.modelName !== '1.glb').length,
            supportEntities: graph.entities.filter(e => e.modelName === '1.glb').length, visitsIncludingMK: nodes.length + 1,
            plannedReusedEntities, physicsVerified: false, actualVisitedBaseLayers: null },
        split: 'unassigned-development-pilot-only', runStatus: 'not-run', captureLabel: null, labelMask: false };
}

function fromPath(path, startModel, turnVariant, args) {
    const functional = path.map((p, i) => {
        const modelName = i === 0 ? startModel : p.drop ? '11.glb' : p.from === p.to ? '4.glb'
            : turnVariant === 0 ? '7.glb' : turnVariant === 1 ? '8.glb' : i % 2 ? '7.glb' : '8.glb';
        const m = i === 0 ? { rotation: 0 } : mode(modelName, p.from, p.to);
        if (!m) throw Error('P31-missing-registered-top-mode');
        return { instanceId: i === 0 ? 'start' : 'e' + i, modelName, col: p.col, row: p.row, layer: 1, rotation: m.rotation };
    });
    const entities = [...functional, ...functional.map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb',
        col: e.col, row: e.row, layer: 0, rotation: 0 }))];
    const base = addReverseUpperChannels(buildNonuniformPhysicalGraph({ entities, inventory: stock, workspace: { cols: 11, rows: 11, layers: 2 } }, args.evidence), args.proofs);
    const upper = path.map((p, i) => base.nodes.find(n => n.instanceId === functional[i].instanceId && n.mode.inputTravelDir === p.from && n.mode.outputDir === p.to
        && n.mode.entryLane === 'top' && (i !== 0 || n.modeId.includes('p26-reverse-top'))));
    if (upper.some(n => !n)) throw Error('P31-upper-walk-unregistered');
    const rows = [], ancestry = { stage: 'P26', routeFamilyId: 'p26-four-turn-reverse-start-return-family',
        routeLineageId: 'p26-four-turn-reverse-start-return-lineage', relationship: 'same-reverse-start-return-principle-not-independent' };
    function lowerSearch(nodes, used, depth) {
        const last = nodes.at(-1), dir = last.mode.outputDir;
        if (depth > 0) {
            const col = last.placement.col + dirs[dir][0], row = last.placement.row + dirs[dir][1];
            if (col >= 0 && col < 11 && row >= 0 && row < 11 && !entities.some(e => e.col === col && e.row === row)) {
                const endMode = rotations.flatMap(rotation => supportedChannelModes({ modelName: 'MK.glb', rotation })).find(m => m.inputTravelDir === dir);
                const mk = { instanceId: 'mk', modelName: 'MK.glb', col, row, layer: 0, rotation: endMode.rotation };
                const graph = addReverseUpperChannels(buildNonuniformPhysicalGraph({ entities: [...entities, mk], inventory: stock, workspace: base.workspace }, args.evidence), args.proofs);
                const end = graph.nodes.find(n => n.instanceId === 'mk' && n.terminal);
                rows.push(assemble(graph, nodes, end, args, { kind: 'enumerated-eight-turn-loop', path, startModel, turnVariant, lowerDepth: depth }, ancestry));
            }
        }
        if (depth >= 5) return;
        for (const n of base.nodes) {
            if (!['middle', 'lower-high', 'lower-low'].includes(n.mode.entryLane) || used.has(n.physicalChannelId) || !measuredPortConnection(last, n).ok) continue;
            lowerSearch([...nodes, n], new Set([...used, n.physicalChannelId]), depth + 1);
        }
    }
    lowerSearch(upper, new Set(upper.map(n => n.physicalChannelId)), 0);
    return rows;
}

export function generateStructuralPilot(args, oldCandidates) {
    const enumeration = enumerateEightTurnLoops(), oldLayouts = new Set(oldCandidates.map(physicalLayoutSignature));
    const oldShapes = new Set(oldCandidates.map(upperTurnWord).filter(Boolean).map(canonicalLoopTurns));
    const seen = new Set(), pool = [], rejected = { oldLayout: 0, duplicateLayout: 0, oldShape: 0 };
    // Shape-balanced deterministic bounded search, no outcome-based selection.
    const buckets = new Map();
    for (const p of enumeration.paths) {
        const word = p.filter(x => x.from !== x.to).map(x => (x.to - x.from + 4) % 4 === 1 ? 'R' : 'L').join('');
        const key = canonicalLoopTurns(word);
        if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push(p);
    }
    const paths = [...buckets].sort(([a], [b]) => cmp(a, b)).flatMap(([, values]) => values.sort((a, b) => cmp(hash([PILOT_SEED, a]), hash([PILOT_SEED, b]))).slice(0, 12));
    for (const path of paths) for (const start of ['9.glb', '10.glb']) for (const variant of [0, 1, 2]) {
        for (const row of fromPath(path, start, variant, args)) {
            if (oldLayouts.has(row.signature)) { rejected.oldLayout++; continue; }
            if (seen.has(row.signature)) { rejected.duplicateLayout++; continue; }
            if (oldShapes.has(row.structuralShapeKey)) { rejected.oldShape++; continue; }
            seen.add(row.signature); pool.push(row);
        }
    }
    const groups = new Map();
    for (const row of pool.sort((a, b) => cmp(hash([PILOT_SEED, a.signature]), hash([PILOT_SEED, b.signature])))) {
        const key = row.stratum + ':' + row.structuralShapeKey;
        if (!groups.has(key)) groups.set(key, []); groups.get(key).push(row);
    }
    const selected = [], keys = [...groups.keys()].sort(cmp);
    while (selected.length < 12 && keys.some(k => groups.get(k).length)) for (const key of keys) {
        if (selected.length === 12) break;
        if (groups.get(key).length) selected.push(groups.get(key).shift());
    }
    if (!selected.length) throw Error('P31-no-new-shape-with-registered-return');
    return { version: PILOT_VERSION, rootSeed: PILOT_SEED, enumeration: { expanded: enumeration.expanded, closedEightTurnPaths: enumeration.paths.length,
        shapeCount: buckets.size, pathsAdmittedToGeometry: paths.length, geometryPool: pool.length }, rejected,
        candidates: selected.map((r, runIndex) => ({ ...r, runIndex })),
        independentNewLineagesClaimed: 0, splitCreated: false, newPhysicalRuns: 0, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
}

export function validateStructuralCandidate(row, args) {
    const c = row.candidate, { version, candidateId, ...body } = c;
    if (version !== PILOT_VERSION || candidateId !== 'p31-' + hash(body).slice(0, 20)) throw Error('P31-candidate-hash');
    const graph = addReverseUpperChannels(buildNonuniformPhysicalGraph({ entities: c.graph.entities, inventory: c.graph.inventory, workspace: c.graph.workspace }, args.evidence), args.proofs);
    if (JSON.stringify(graph) !== JSON.stringify(c.graph)) throw Error('P31-geometry-rebuild');
    const contract = createGeneralObserverContract(c, args.basinEvidence);
    if (upperTurnWord(c).length !== 8 || row.upperTurnWord !== upperTurnWord(c) || row.structuralShapeKey !== canonicalLoopTurns(row.upperTurnWord)
        || row.signature !== physicalLayoutSignature(c) || JSON.stringify(row.release) !== JSON.stringify(auditPhysicalRelease(c, args.root))
        || JSON.stringify(contract.plannedReusedEntities) !== JSON.stringify(row.geometryAudit.plannedReusedEntities)
        || row.geometryAudit.functionalEntities !== graph.entities.filter(e => e.modelName !== '1.glb').length
        || row.geometryAudit.supportEntities !== graph.entities.filter(e => e.modelName === '1.glb').length
        || row.geometryAudit.visitsIncludingMK !== c.walk.length + 1 || row.geometryAudit.physicsVerified !== false || row.geometryAudit.actualVisitedBaseLayers !== null
        || row.stratum !== (contract.plannedReusedEntities.length === 1 ? 'single-reuse' : 'multiple-reuse')
        || c.routeLineageId !== 'p26-four-turn-reverse-start-return-lineage' || c.ancestry?.routeLineageId !== c.routeLineageId
        || c.trainingEligible !== false || c.formalTrainingEligible !== false || row.split !== 'unassigned-development-pilot-only'
        || row.runStatus !== 'not-run' || row.captureLabel !== null || row.labelMask !== false) throw Error('P31-audit-mismatch');
    const first = graph.nodes.find(n => n.channelId === c.walk[0]), taskInput = { inventory: graph.inventory, workspace: graph.workspace,
        startModel: first.modelName, startMode: first.modeId, initialization: 'frozen-baseline-above-GLB-bounds' };
    if (c.taskFamilyId !== 'p27-task-' + hash(taskInput).slice(0, 16) || c.taskId !== c.taskFamilyId + '-development') throw Error('P31-task-identity-laundering');
    return true;
}
