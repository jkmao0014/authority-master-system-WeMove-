import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { createGeneralObserverContract } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { createIntermediateContract } from '../../assets/vendor/motion-design/IntermediateFlightObserver.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';
import { canonicalLoopTurns } from './structural-coverage-pilot.mjs';

export const TASK_VERSION = 'straight-fed-curved-return-and-cross-layer-p32-v1';
export const TASK_SEED = 20261022;
const directions = [[1, 0], [0, 1], [-1, 0], [0, -1]], rotations = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const stock = { '1.glb': 16, '2.glb': 16, '4.glb': 8, '5.glb': 8, '6.glb': 8, '7.glb': 8, '8.glb': 8, '9.glb': 2, '10.glb': 2, '11.glb': 2, 'MK.glb': 1 };
const modeCache = new Map();
function mode(modelName, from, to, ability) {
    const key = [modelName, from, to, ability].join(':');
    if (!modeCache.has(key)) modeCache.set(key, rotations.flatMap(rotation => supportedChannelModes({ modelName, rotation }))
        .find(m => (m.entryLane === 'top' || m.terminal) && m.inputTravelDir === from && (to === null || m.outputDir === to) && (!ability || m.ability === ability)));
    const result = modeCache.get(key); if (!result) throw Error('P32-unregistered-mode: ' + key); return result;
}
const topWord = path => path.filter(p => p.from !== p.to).map(p => (p.to - p.from + 4) % 4 === 1 ? 'R' : 'L').join('');
export function recognizesFedReturn(candidate) {
    const nodes = candidate.walk.map(id => candidate.graph.nodes.find(n => n.channelId === id)), first = nodes[0], upperCurve = nodes[1];
    const lowerIndex = nodes.findIndex(n => n.mode.entryLane !== 'top'), lower = nodes[lowerIndex], lowerCurve = nodes[lowerIndex + 1];
    return Boolean(first?.modelName === '4.glb' && first.mode.ability === 'straight' && ['7.glb', '8.glb'].includes(upperCurve?.modelName)
        && upperCurve.mode.ability === 'curve' && lower?.instanceId === first.instanceId && lowerCurve?.instanceId === upperCurve.instanceId
        && lower.mode.entryLane === 'middle' && lowerCurve.mode.inputTravelDir === upperCurve.mode.inputTravelDir
        && (lowerCurve.mode.outputDir - upperCurve.mode.outputDir + 4) % 4 === 2);
}
export function enumerateFedReturnLoops(turnCount) {
    if (![4, 6, 8].includes(turnCount)) throw Error('P32-turn-count-out-of-scope');
    const paths = [], occupied = new Set(['4,4', '4,3']); let expanded = 0;
    function walk(col, row, incoming, path, turns) {
        expanded++;
        if (col < 1 || col > 8 || row < 1 || row > 8 || occupied.has(`${col},${row}`)) return;
        if (col === 4 && row === 5) {
            if (incoming === 3 && turns === turnCount && path.length >= 5) paths.push([...path, { col, row, from: 3, to: 3, drop: true }]);
            return;
        }
        if (path.length >= 14 || turns > turnCount || path.length + Math.abs(col - 4) + Math.abs(row - 5) > 15) return;
        occupied.add(`${col},${row}`);
        for (const delta of [0, 1, 3]) {
            const to = (incoming + delta) % 4;
            if (turns + Number(delta !== 0) <= turnCount) walk(col + directions[to][0], row + directions[to][1], to,
                [...path, { col, row, from: incoming, to }], turns + Number(delta !== 0));
        }
        occupied.delete(`${col},${row}`);
    }
    // Keep the original straight-4 release. Reuse its middle channel BEFORE
    // returning through the adjacent curve's distinct lower branch.
    walk(3, 3, 2, [{ col: 4, row: 4, from: 3, to: 3 }, { col: 4, row: 3, from: 3, to: 2 }], 1);
    return { paths, expanded };
}
function graphFor(functional, args) {
    const entities = [...functional, ...functional.filter(e => e.layer === 1 && !functional.some(f => f.layer === 0 && f.col === e.col && f.row === e.row))
        .map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
    return buildNonuniformPhysicalGraph({ entities, inventory: stock, workspace: { cols: 11, rows: 11, layers: 2 } }, args.evidence);
}
export function auditDirectCurvedRelease(args) {
    return ['7.glb', '8.glb'].flatMap(modelName => {
        const graph = graphFor([{ instanceId: 'probe', modelName, col: 4, row: 3, layer: 1, rotation: 0 }], args);
        return graph.nodes.filter(n => n.mode.entryLane === 'top').map(n => ({ modelName, from: n.mode.inputTravelDir, to: n.mode.outputDir,
            audit: auditPhysicalRelease({ candidateId: 'p32-release-probe-' + modelName.replace('.glb', '') + '-' + n.mode.inputTravelDir, graph, walk: [n.channelId] }, args.root),
            physicalRuns: 0, runStatus: 'not-run', captureLabel: null, labelMask: false }));
    });
}
function makeRow(graph, nodes, end, args, mechanism, recipe, ancestry = null, intermediateAt = null) {
    const first = nodes[0], taskInput = { inventory: graph.inventory, workspace: graph.workspace, startModel: first.modelName,
        startMode: first.modeId, initialization: 'frozen-baseline-above-GLB-bounds' }, taskFamilyId = 'p27-task-' + hash(taskInput).slice(0, 16);
    const flight = (a, b) => ({ from: a.channelId, to: b.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null });
    const family = mechanism === 'straight-fed-curved-return' ? { routeFamilyId: 'p32-straight-fed-curved-return-family',
        routeLineageId: 'p32-straight-fed-curved-return-lineage' } : { routeFamilyId: ancestry.routeFamilyId, routeLineageId: ancestry.routeLineageId };
    const body = { graph, walk: nodes.map(n => n.channelId), endChannelId: end.channelId, taskId: taskFamilyId + '-development', taskFamilyId, ...family,
        mechanism, ancestry, recipe, terminalTransfer: { type: intermediateAt === null ? 'passive-flight' : 'contact' },
        ...(intermediateAt === null ? { proposedFlight: flight(nodes.at(-1), end) } : { intermediateTransfers: [flight(nodes[intermediateAt], nodes[intermediateAt + 1])] }),
        generationPurpose: 'predeclared-mechanism-development-pilot-no-model-training', trainingEligible: false, formalTrainingEligible: false };
    const candidate = { version: TASK_VERSION, candidateId: 'p32-' + hash(body).slice(0, 20), ...body };
    const contract = intermediateAt === null ? createGeneralObserverContract(candidate, args.basinEvidence) : createIntermediateContract(candidate, args.basinEvidence);
    const release = auditPhysicalRelease(candidate, args.root);
    if (release.status !== 'reference-clearance-compatible') return { pending: true, candidateId: candidate.candidateId, reason: release.reason };
    return { candidate, release, signature: physicalLayoutSignature(candidate),
        shapeKey: intermediateAt === null ? canonicalLoopTurns(topWord(recipe.path)) : 'registered-east-11-to-4-with-upper-curves',
        stratum: mechanism, geometryAudit: { functionalEntities: graph.entities.filter(e => e.modelName !== '1.glb').length,
            supportEntities: graph.entities.filter(e => e.modelName === '1.glb').length, visitsIncludingMK: nodes.length + 1,
            plannedReusedEntities: contract.plannedReusedEntities, plannedNonMKBaseLayers: [...new Set(nodes.map(n => n.placement.layer))].sort(),
            intermediateTransfer: intermediateAt !== null, physicsVerified: false, actualVisitedBaseLayers: null },
        runStatus: 'not-run', captureLabel: null, labelMask: false };
}
function curvedReturn(path, mirrored, variant, args) {
    if (mirrored) path = path.map(p => ({ ...p, col: 8 - p.col, from: (2 - p.from + 4) % 4, to: (2 - p.to + 4) % 4 }));
    const functional = path.map((p, i) => {
        const modelName = i === 0 ? '4.glb' : i === 1 ? mirrored ? '8.glb' : '7.glb' : p.drop ? '11.glb' : p.from === p.to ? '4.glb' : variant ? '8.glb' : '7.glb';
        const m = mode(modelName, p.from, p.to, p.drop ? 'drop' : undefined);
        return { instanceId: i === 0 ? 'start' : 'e' + i, modelName, col: p.col, row: p.row, layer: 1, rotation: m.rotation };
    });
    const base = graphFor(functional, args), upper = path.map((p, i) => base.nodes.find(n => n.instanceId === functional[i].instanceId
        && n.mode.entryLane === 'top' && n.mode.inputTravelDir === p.from && n.mode.outputDir === p.to));
    const rows = [];
    function search(nodes, used, depth) {
        const last = nodes.at(-1), dir = last.mode.outputDir;
        if (depth >= 2) {
            const col = last.placement.col + directions[dir][0], row = last.placement.row + directions[dir][1];
            if (col >= 0 && col < 11 && row >= 0 && row < 11 && !functional.some(e => e.col === col && e.row === row)) {
                const mkMode = mode('MK.glb', dir, null), graph = graphFor([...functional, { instanceId: 'mk', modelName: 'MK.glb', col, row, layer: 0, rotation: mkMode.rotation }], args);
                rows.push(makeRow(graph, nodes, graph.nodes.find(n => n.instanceId === 'mk' && n.terminal), args, 'straight-fed-curved-return',
                    { kind: 'from-scratch-straight-fed-loop', path, mirrored, variant, lowerDepth: depth }));
            }
        }
        if (depth >= 5) return;
        for (const n of base.nodes) {
            if (!['middle', 'lower-high', 'lower-low'].includes(n.mode.entryLane) || used.has(n.physicalChannelId)
                || (depth === 0 && n.instanceId !== 'start') || (depth === 1 && n.instanceId !== 'e1') || !measuredPortConnection(last, n).ok) continue;
            search([...nodes, n], new Set([...used, n.physicalChannelId]), depth + 1);
        }
    }
    search(upper, new Set(upper.map(n => n.physicalChannelId)), 0); return rows;
}
function crossedTask(variant, args, ancestor) {
    // Existing eastward 11->4 interface only; both non-MK base layers are visited.
    // The new upper entry contains two bends, not a renamed straight baseline.
    const specs = [
        ['start', '4.glb', 1, 2, 1, 0, 0], ['upper-first-turn', '7.glb', 2, 2, 1, 0, 1], ['upper-straight', '2.glb', 2, 3, 1, 1, 1],
        ['upper-turn', variant % 2 ? '8.glb' : '7.glb', 2, 4, 1, 1, 0], ['drop', '11.glb', 3, 4, 1, 0, 0],
        ['receiver', '4.glb', 4, 4, 0, 0, 0], ['ground-turn', variant % 2 ? '8.glb' : '7.glb', 5, 4, 0, 0, 3],
        ['ground-straight', variant < 2 ? '2.glb' : '4.glb', 5, 3, 0, 3, 3],
        ['ground-straight-2', '2.glb', 5, 2, 0, 3, 3],
        ['ground-final-turn', variant < 4 ? '7.glb' : '8.glb', 5, 1, 0, 3, 2],
        ...Array.from({ length: Math.floor(variant / 2) }, (_, i) => ['ground-extra-' + i, '2.glb', 4 - i, 1, 0, 2, 2])
    ];
    const functional = specs.map(([instanceId, modelName, col, row, layer, from, to]) => ({ instanceId, modelName, col, row, layer,
        rotation: mode(modelName, from, to, modelName === '11.glb' ? 'drop' : undefined).rotation }));
    const last = functional.at(-1), mk = mode('MK.glb', 2, null);
    functional.push({ instanceId: 'mk', modelName: 'MK.glb', col: last.col - 1, row: last.row, layer: 0, rotation: mk.rotation });
    const graph = graphFor(functional, args), nodes = specs.map(([id, , , , , from, to]) => graph.nodes.find(n => n.instanceId === id && n.mode.entryLane === 'top'
        && n.mode.inputTravelDir === from && n.mode.outputDir === to));
    return makeRow(graph, nodes, graph.nodes.find(n => n.instanceId === 'mk' && n.terminal), args, 'curved-upper-registered-cross-layer',
        { kind: 'two-upper-bends-before-registered-flight', variant }, { candidateId: ancestor.candidateId, taskFamilyId: ancestor.taskFamilyId,
            routeFamilyId: ancestor.routeFamilyId, routeLineageId: ancestor.routeLineageId, relationship: 'same-P25-interface-family-not-independent' }, 4);
}
export function generateReturnTaskPreflight(args, oldCandidates) {
    const old = new Set(oldCandidates.map(physicalLayoutSignature)), seen = new Set(), pool = [], pending = [], enumerations = [];
    const accept = row => {
        if (row.pending) { pending.push(row); return; }
        if (old.has(row.signature) || seen.has(row.signature)) return;
        seen.add(row.signature); pool.push(row);
    };
    for (const turns of [4, 6, 8]) {
        const enumeration = enumerateFedReturnLoops(turns); enumerations.push({ turns, expanded: enumeration.expanded, paths: enumeration.paths.length });
        // Fixed geometry budget per turn-count, chosen before any new labels.
        const paths = enumeration.paths.sort((a, b) => a.length - b.length || cmp(hash([TASK_SEED, a]), hash([TASK_SEED, b]))).slice(0, 6);
        for (const path of paths) for (const mirrored of [false, true]) for (const variant of [0, 1]) for (const row of curvedReturn(path, mirrored, variant, args)) accept(row);
    }
    const groups = new Map();
    for (const row of pool.sort((a, b) => a.geometryAudit.functionalEntities - b.geometryAudit.functionalEntities || cmp(hash([TASK_SEED, a.signature]), hash([TASK_SEED, b.signature])))) {
        const key = row.candidate.recipe.path.filter(p => p.from !== p.to).length + ':' + row.candidate.graph.entities[1].modelName;
        if (!groups.has(key)) groups.set(key, []); groups.get(key).push(row);
    }
    const selected = [...groups.keys()].sort(cmp).map(k => groups.get(k)[0]);
    if (selected.length !== 6) throw Error('P32-missing-curved-start-model-or-turn-count: ' + JSON.stringify({ groups: [...groups.keys()], pool: pool.length, pending: pending.slice(0, 2), enumerations }));
    const cross = Array.from({ length: 6 }, (_, i) => crossedTask(i, args, args.p25.candidate));
    for (const row of cross) if (row.pending || old.has(row.signature) || selected.some(r => r.signature === row.signature)) throw Error('P32-cross-task-pending-or-duplicate');
    const candidates = [...selected, ...cross].map((row, runIndex) => ({ ...row, runIndex }));
    if (new Set(candidates.map(r => r.signature)).size !== 12) throw Error('P32-duplicate-selected-layout');
    return { version: TASK_VERSION, rootSeed: TASK_SEED, enumeration: enumerations, curvedGeometryPool: pool.length, pendingReleaseCount: pending.length,
        directCurveReleaseAudit: auditDirectCurvedRelease(args), existingMechanismMatchCount: oldCandidates.filter(recognizesFedReturn).length,
        candidates, splitCreated: false, newPhysicalRuns: 0, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
}

export function validateReturnTask(row, args) {
    const c = row.candidate, { candidateId, version, ...body } = c;
    if (version !== TASK_VERSION || candidateId !== 'p32-' + hash(body).slice(0, 20)) throw Error('P32-candidate-hash');
    const functional = c.graph.entities.filter(e => e.modelName !== '1.glb'), graph = graphFor(functional, args);
    if (JSON.stringify(graph) !== JSON.stringify(c.graph)) throw Error('P32-graph-rebuild');
    const contract = c.intermediateTransfers ? createIntermediateContract(c, args.basinEvidence) : createGeneralObserverContract(c, args.basinEvidence);
    const nodes = contract.nodes, first = nodes[0], lowerIndex = nodes.findIndex(n => n.mode.entryLane !== 'top'), firstReturn = nodes[lowerIndex];
    if (c.mechanism === 'straight-fed-curved-return') {
        const upperCurve = nodes[1], lowerCurve = nodes[lowerIndex + 1];
        if (!recognizesFedReturn(c) || first.modelName !== '4.glb' || first.mode.ability !== 'straight' || first.mode.inputTravelDir !== 3
            || firstReturn?.instanceId !== first.instanceId || firstReturn.mode.inputTravelDir !== first.mode.inputTravelDir
            || !['7.glb', '8.glb'].includes(upperCurve.modelName) || lowerCurve?.instanceId !== upperCurve.instanceId
            || lowerCurve.mode.inputTravelDir !== upperCurve.mode.inputTravelDir || (lowerCurve.mode.outputDir - upperCurve.mode.outputDir + 4) % 4 !== 2
            || !['start', 'e1'].every(id => contract.plannedReusedEntities.includes(id)) || c.ancestry !== null || c.walk.some(id => id.includes('p26-reverse'))
            || c.routeFamilyId !== 'p32-straight-fed-curved-return-family' || c.routeLineageId !== 'p32-straight-fed-curved-return-lineage') throw Error('P32-false-curved-return-mechanism');
    } else if (c.mechanism === 'curved-upper-registered-cross-layer') {
        if (!c.intermediateTransfers || first.modelName !== '4.glb' || first.mode.inputTravelDir !== 0 || nodes.slice(0, 5).filter(n => n.mode.ability === 'curve').length !== 2
            || c.ancestry?.candidateId !== args.p25.candidate.candidateId || c.routeFamilyId !== args.p25.candidate.routeFamilyId
            || c.routeLineageId !== args.p25.candidate.routeLineageId) throw Error('P32-false-cross-layer-family');
    } else throw Error('P32-unknown-mechanism');
    const taskInput = { inventory: graph.inventory, workspace: graph.workspace, startModel: first.modelName, startMode: first.modeId, initialization: 'frozen-baseline-above-GLB-bounds' };
    if (c.taskFamilyId !== 'p27-task-' + hash(taskInput).slice(0, 16) || c.taskId !== c.taskFamilyId + '-development'
        || row.signature !== physicalLayoutSignature(c) || JSON.stringify(row.release) !== JSON.stringify(auditPhysicalRelease(c, args.root))
        || row.geometryAudit.functionalEntities !== functional.length || row.geometryAudit.supportEntities !== graph.entities.length - functional.length
        || row.geometryAudit.visitsIncludingMK !== c.walk.length + 1 || JSON.stringify(row.geometryAudit.plannedReusedEntities) !== JSON.stringify(contract.plannedReusedEntities)
        || JSON.stringify(row.geometryAudit.plannedNonMKBaseLayers) !== JSON.stringify([...new Set(nodes.map(n => n.placement.layer))].sort())
        || row.stratum !== c.mechanism || row.shapeKey !== (c.intermediateTransfers ? 'registered-east-11-to-4-with-upper-curves' : canonicalLoopTurns(topWord(c.recipe.path)))
        || row.geometryAudit.intermediateTransfer !== Boolean(c.intermediateTransfers) || row.geometryAudit.physicsVerified !== false || row.geometryAudit.actualVisitedBaseLayers !== null
        || c.trainingEligible !== false || c.formalTrainingEligible !== false || row.runStatus !== 'not-run' || row.captureLabel !== null || row.labelMask !== false) throw Error('P32-task-or-audit-mismatch');
    return true;
}
