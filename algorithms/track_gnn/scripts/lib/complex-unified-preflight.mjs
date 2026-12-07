import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { createUnifiedContract } from '../../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';
import { LOWER_LANDING_INTERFACE } from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import { canonicalLoopTurns, upperTurnWord } from './structural-coverage-pilot.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';

export const P41_VERSION = 'complex-unified-new-protocol-p41-v1';
export const P41_SEED = 20261022;
const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]], angles = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const requireValid = (ok, why) => { if (!ok) throw Error('P41-' + why); };
const cache = new Map();
function mode(modelName, from, to) {
    const key = [modelName, from, to].join(':');
    if (!cache.has(key)) cache.set(key, angles.flatMap(rotation => supportedChannelModes({ modelName, rotation }))
        .find(m => (m.entryLane === 'top' || m.terminal) && m.inputTravelDir === from && (to === null ? m.terminal : m.outputDir === to)));
    requireValid(cache.get(key), 'unregistered-mode:' + key); return cache.get(key);
}
const word = path => path.filter(p => p.from !== p.to).map(p => (p.to - p.from + 4) % 4 === 1 ? 'R' : 'L').join('');
const mirrorWord = s => [...s].map(c => c === 'L' ? 'R' : 'L').join('');
// Cross-layer roots ignore straight-run lengths and model substitutions. Mirrored
// and reversed whole paths share a key. The transfer marker is not erased.
export function canonicalTransferShape(upper, lower) {
    requireValid(/^[LR]*$/.test(upper + lower), 'bad-transfer-turn-word');
    return [upper + '>' + lower, mirrorWord(upper) + '>' + mirrorWord(lower),
        [...lower].reverse().join('') + '>' + [...upper].reverse().join(''),
        mirrorWord([...lower].reverse().join('')) + '>' + mirrorWord([...upper].reverse().join(''))].sort(cmp)[0];
}
export function historicalTransferShape(c) {
    const transfer = c.intermediateTransfers?.[0]; if (!transfer || transfer.interfaceVersion) return null;
    const at = c.walk.indexOf(transfer.from), nodes = c.walk.map(id => c.graph.nodes.find(n => n.channelId === id));
    const turns = ns => word(ns.map(n => ({ from: n.mode.inputTravelDir, to: n.mode.outputDir })));
    return canonicalTransferShape(turns(nodes.slice(0, at + 1)), turns(nodes.slice(at + 1)));
}
export function enumerateComplexReturnLoops(turnCount) {
    requireValid([4, 6, 8, 10, 12].includes(turnCount), 'turn-count-scope');
    const paths = [], occupied = new Set(['4,4', '4,3']); let expanded = 0;
    function visit(col, row, incoming, path, turns) {
        expanded++;
        if (col < 0 || row < 0 || col > 9 || row > 9 || occupied.has(`${col},${row}`)) return;
        if (col === 4 && row === 5) {
            if (incoming === 3 && turns === turnCount) paths.push([...path, { col, row, from: 3, to: 3, drop: true }]);
            return;
        }
        if (path.length >= 14 || turns > turnCount || path.length + Math.abs(col - 4) + Math.abs(row - 5) > 15) return;
        occupied.add(`${col},${row}`);
        for (const delta of [0, 1, 3]) {
            const to = (incoming + delta) % 4;
            visit(col + dirs[to][0], row + dirs[to][1], to, [...path, { col, row, from: incoming, to }], turns + Number(delta !== 0));
        }
        occupied.delete(`${col},${row}`);
    }
    visit(3, 3, 2, [{ col: 4, row: 4, from: 3, to: 3 }, { col: 4, row: 3, from: 3, to: 2 }], 1);
    return { paths, expanded };
}
export function inventoryForRoot(index) {
    requireValid(Number.isInteger(index) && index >= 0 && index < 60, 'inventory-index');
    // Real, distinct available-stock inputs, not task IDs salted by split names.
    // These profiles are assigned before labels; no claim of arbitrary-stock generalization.
    return { '1.glb': 16, '2.glb': 4 + index % 6, '4.glb': 16, '5.glb': 4 + Math.floor(index / 6),
        '6.glb': 8, '7.glb': 16, '8.glb': 16, '11.glb': 2, 'MK.glb': 1 };
}
export function graphFor(functional, inventory, args) {
    const entities = [...functional, ...functional.filter(e => e.layer === 1 && !functional.some(f => f.layer === 0 && f.col === e.col && f.row === e.row))
        .map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
    return buildNonuniformPhysicalGraph({ entities, inventory, workspace: { cols: 18, rows: 18, layers: 2 } }, args.evidence);
}
export function taskIdentity(graph, first) {
    const input = { inventory: graph.inventory, workspace: graph.workspace, startModel: first.modelName,
        startMode: first.modeId, initialization: 'frozen-baseline-above-GLB-bounds' };
    return 'p27-task-' + hash(input).slice(0, 16);
}
function makeRow(graph, nodes, end, root, args, recipe, parent = null, intermediateAt = null, landing = false) {
    const taskFamilyId = taskIdentity(graph, nodes[0]);
    const flight = (a, b) => ({ from: a.channelId, to: b.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null });
    const body = { graph, walk: nodes.map(n => n.channelId), endChannelId: end.channelId,
        taskId: taskFamilyId + '-development', taskFamilyId, routeFamilyId: root.rootId + '-family', routeLineageId: root.rootId + '-lineage',
        ancestry: parent ? { candidateId: parent.candidateId, taskFamilyId: parent.taskFamilyId, routeFamilyId: parent.routeFamilyId,
            routeLineageId: parent.routeLineageId, relationship: 'exact-new-version-prefix-child-same-role' } : null,
        terminalTransfer: { type: intermediateAt === null ? 'passive-flight' : 'contact' },
        ...(intermediateAt === null ? { proposedFlight: flight(nodes.at(-1), end) }
            : { intermediateTransfers: [{ ...flight(nodes[intermediateAt], nodes[intermediateAt + 1]), ...(landing ? { interfaceVersion: LOWER_LANDING_INTERFACE } : {}) }] }),
        mechanism: landing ? 'reuse-before-lower-ground-receiver' : root.kind,
        recipe: { rootSeed: P41_SEED, structuralRootId: root.rootId, ...recipe },
        generationPurpose: 'new-protocol-geometry-only-prelabel-reservation', trainingEligible: false, formalTrainingEligible: false };
    const candidate = { version: P41_VERSION, candidateId: 'p41-' + hash(body).slice(0, 20), ...body };
    const contract = createUnifiedContract(candidate, args.basinEvidence), release = auditPhysicalRelease(candidate, args.root);
    requireValid(release.status === 'reference-clearance-compatible', 'release-pending');
    return { candidate, release, signature: physicalLayoutSignature(candidate), structuralRootId: root.rootId, structuralShapeKey: root.shapeKey,
        oldMechanismExposure: 'known-development-mechanism; old-validation-retired-for-this-protocol',
        semanticInput: contract.semanticInput, geometryAudit: { functionalEntities: graph.entities.filter(e => e.modelName !== '1.glb').length,
            supportEntities: graph.entities.filter(e => e.modelName === '1.glb').length, visitsIncludingMK: nodes.length + 1,
            plannedReusedEntities: contract.plannedReusedEntities, intermediateTransfer: Boolean(contract.intermediate),
            interfaceKind: contract.interfaceKind, geometryStatus: 'registered-static-contract-accepted-dynamics-pending', physicsVerified: false },
        reservedRole: root.role, runStatus: 'not-run', captureLabel: null, labelMask: false, formalTrainingEligible: false };
}
function returnRows(path, mirrored, root, args, index) {
    if (mirrored) path = path.map(p => ({ ...p, col: 8 - p.col, from: (2 - p.from + 4) % 4, to: (2 - p.to + 4) % 4 }));
    // Translate into the interior. Translation never creates a new structural root.
    path = path.map(p => ({ ...p, col: p.col + 3, row: p.row + 3 }));
    const functional = path.map((p, i) => {
        const modelName = i === 0 ? '4.glb' : i === 1 ? mirrored ? '8.glb' : '7.glb' : p.drop ? '11.glb' : p.from === p.to ? '4.glb' : '7.glb';
        return { instanceId: 'e' + i, modelName, col: p.col, row: p.row, layer: 1, rotation: mode(modelName, p.from, p.to).rotation };
    });
    const inventory = inventoryForRoot(index), graph = graphFor(functional, inventory, args);
    const upper = path.map((p, i) => graph.nodes.find(n => n.instanceId === 'e' + i && n.mode.entryLane === 'top'
        && n.mode.inputTravelDir === p.from && n.mode.outputDir === p.to));
    requireValid(upper.every(Boolean), 'upper-node-missing');
    // Preserve the straight-4 -> curve lower-hole reuse mechanism. Only two lower
    // visits are needed; no search through P35's ordinary 9/10 counterflow mechanism.
    const lower4 = graph.nodes.find(n => n.instanceId === 'e0' && n.mode.entryLane === 'middle' && measuredPortConnection(upper.at(-1), n).ok);
    const lowerCurve = graph.nodes.find(n => n.instanceId === 'e1' && n.mode.entryLane === 'lower-high' && lower4 && measuredPortConnection(lower4, n).ok);
    if (!lower4 || !lowerCurve) return [];
    const source = lowerCurve, direction = source.mode.outputDir, [dx, dz] = dirs[direction];
    const free = offset => !functional.some(e => e.col === source.placement.col + dx * offset && e.row === source.placement.row + dz * offset);
    if (!free(1)) return [];
    const mkMode = mode('MK.glb', direction, null), mk = { instanceId: 'mk', modelName: 'MK.glb',
        col: source.placement.col + dx, row: source.placement.row + dz, layer: 0, rotation: mkMode.rotation };
    const parentGraph = graphFor([...functional, mk], inventory, args), nodes = [...upper, lower4, lowerCurve];
    const parentRow = makeRow(parentGraph, nodes, parentGraph.nodes.find(n => n.instanceId === 'mk' && n.terminal), root, args,
        { kind: 'from-scratch-fed-loop', path, mirrored });
    const rows = [parentRow];
    if (functional.length + 3 <= 16 && [1, 2, 3].every(free)) {
        const tail = [[1, 'receiver', '4.glb'], [2, 'ground-straight', '2.glb'], [3, 'mk', 'MK.glb']].map(([o, instanceId, modelName]) => ({
            instanceId, modelName, col: source.placement.col + dx * o, row: source.placement.row + dz * o, layer: 0,
            rotation: mode(modelName, direction, modelName === 'MK.glb' ? null : direction).rotation }));
        const childGraph = graphFor([...functional, ...tail], inventory, args), pick = id => childGraph.nodes.find(n => n.instanceId === id
            && (n.terminal || n.mode.entryLane === 'top' && n.mode.inputTravelDir === direction && n.mode.outputDir === direction));
        rows.push(makeRow(childGraph, [...nodes, pick('receiver'), pick('ground-straight')], pick('mk'), root, args,
            { kind: 'new-parent-prefix-then-registered-lower-ground-receiver', mirrored, prefixWalkSHA256: hash(parentRow.candidate.walk) },
            parentRow.candidate, nodes.length - 1, true));
    }
    return rows;
}
function crossedRows(upperWord, lowerWord, root, args, index) {
    return [0, 1].map(variant => {
        const functional = [], desired = []; let col = 3, row = 3, direction = 0;
        const add = (modelName, layer, to) => {
            const instanceId = 'e' + functional.length, m = mode(modelName, direction, modelName === 'MK.glb' ? null : to);
            functional.push({ instanceId, modelName, col, row, layer, rotation: m.rotation });
            desired.push({ instanceId, from: direction, to, terminal: modelName === 'MK.glb' });
            direction = to; col += dirs[to][0]; row += dirs[to][1];
        };
        add('4.glb', 1, 0);
        for (const c of upperWord) add(variant ? '8.glb' : '7.glb', 1, (direction + (c === 'R' ? 1 : 3)) % 4);
        requireValid(direction === 0, 'cross-upper-must-exit-east');
        add('11.glb', 1, 0); const intermediateAt = functional.length - 1;
        add('4.glb', 0, 0);
        for (const c of lowerWord) add(variant ? '8.glb' : '7.glb', 0, (direction + (c === 'R' ? 1 : 3)) % 4);
        add('4.glb', 0, direction); add('MK.glb', 0, direction);
        const graph = graphFor(functional, inventoryForRoot(index), args), nodes = desired.map(d => graph.nodes.find(n => n.instanceId === d.instanceId
            && (d.terminal ? n.terminal : n.mode.entryLane === 'top' && n.mode.inputTravelDir === d.from && n.mode.outputDir === d.to)));
        requireValid(nodes.every(Boolean), 'cross-node-missing');
        return makeRow(graph, nodes.slice(0, -1), nodes.at(-1), root, args,
            { kind: 'independent-upper-and-lower-turn-program', upperWord, lowerWord, variant }, null, intermediateAt);
    });
}
export function reserveRoles(roots, rows) {
    const byId = new Map(roots.map(r => [r.rootId, r])), ids = new Set(rows.map(r => r.candidate.candidateId));
    requireValid(byId.size === roots.length, 'duplicate-structural-root');
    requireValid(ids.size === rows.length, 'duplicate-candidate-id');
    const maps = Object.fromEntries(['taskFamilyId', 'routeFamilyId', 'routeLineageId'].map(k => [k, new Map()]));
    const assignments = {}, components = new Map();
    for (const row of rows) {
        const c = row.candidate, r = byId.get(row.structuralRootId);
        requireValid(r && ['train-new', 'validation-new'].includes(r.role) && row.reservedRole === r.role, 'unreserved-or-conflicting-role');
        requireValid(c.recipe.structuralRootId === r.rootId && c.routeFamilyId === r.rootId + '-family'
            && c.routeLineageId === r.rootId + '-lineage' && row.structuralShapeKey === r.shapeKey, 'root-identity');
        for (const key of Object.keys(maps)) {
            const prior = maps[key].get(c[key]); requireValid(!prior || prior === r.role, 'leakage:' + key); maps[key].set(c[key], r.role);
        }
        if (c.ancestry) {
            const parent = rows.find(p => p.candidate.candidateId === c.ancestry.candidateId);
            requireValid(parent && parent.reservedRole === r.role && parent.structuralRootId === r.rootId
                && ['taskFamilyId', 'routeFamilyId', 'routeLineageId'].every(k => parent.candidate[k] === c[k] && c.ancestry[k] === c[k]), 'parent-child-leakage');
            requireValid(parent.candidate.walk.every((id, i) => c.walk[i] === id), 'child-prefix-mismatch');
        }
        assignments[c.candidateId] = r.role;
        if (!components.has(r.rootId)) components.set(r.rootId, []); components.get(r.rootId).push(c.candidateId);
    }
    requireValid(roots.every(r => components.has(r.rootId)), 'empty-reserved-root');
    return { assignments, groups: roots.map(r => ({ ...r, candidateIds: components.get(r.rootId) })),
        counts: Object.values(assignments).reduce((m, r) => (m[r] = (m[r] ?? 0) + 1, m), {}),
        rolesReservedBeforeLabels: true, oldSplitModified: false, newFinalTestCreated: false, formalTrainingEligible: false };
}
export function generateComplexPreflight(args) {
    const oldLayouts = new Set(args.historical.map(physicalLayoutSignature)), oldLoops = new Set(args.historical.map(upperTurnWord).filter(Boolean).map(canonicalLoopTurns));
    const oldCross = new Set(args.historical.map(historicalTransferShape).filter(x => x !== null));
    const roots = [], rows = [], enumeration = [], rejected = [];
    const root = (kind, shapeKey, role, oldShapeSeen) => ({ rootId: 'p41-root-' + hash([kind, shapeKey]).slice(0, 16), kind, shapeKey, role,
        oldShapeSeen, groupingIgnoresModelsStraightLengthsMirrorsAndParentTail: true, statisticalIndependenceProven: false });
    const accept = batch => {
        requireValid(batch.every(r => !oldLayouts.has(r.signature)), 'historical-layout-copy');
        const existing = new Set(rows.map(r => r.signature)); requireValid(batch.every(r => !existing.has(r.signature)), 'duplicate-new-layout');
        requireValid(new Set(batch.map(r => r.signature)).size === batch.length, 'duplicate-variant-layout'); rows.push(...batch);
    };
    const grouped = new Map();
    for (const turns of [4, 6, 8, 10, 12]) {
        const found = enumerateComplexReturnLoops(turns); enumeration.push({ turns, expanded: found.expanded, paths: found.paths.length });
        for (const path of found.paths) {
            const key = canonicalLoopTurns(word(path)); if (!grouped.has(key)) grouped.set(key, []); grouped.get(key).push(path);
        }
    }
    const novel = [...grouped.keys()].filter(k => !oldLoops.has(k)).sort((a, b) => cmp(hash([P41_SEED, a]), hash([P41_SEED, b])));
    requireValid(novel.length >= 4, 'insufficient-novel-return-roots');
    const validationShapes = new Set(novel.filter((_, i) => i % 2 === 0));
    for (const [shapeKey, paths] of [...grouped].sort(([a], [b]) => cmp(a, b))) {
        const r = root('straight-fed-curved-return', shapeKey, validationShapes.has(shapeKey) ? 'validation-new' : 'train-new', oldLoops.has(shapeKey));
        let chosen = null;
        for (const path of paths.sort((a, b) => a.length - b.length || cmp(hash([P41_SEED, a]), hash([P41_SEED, b])))) {
            const a = returnRows(path, false, r, args, roots.length), b = returnRows(path, true, r, args, roots.length);
            if (a.length && b.length && a.every(x => !oldLayouts.has(x.signature)) && b.every(x => !oldLayouts.has(x.signature))) { chosen = [...a, ...b]; break; }
        }
        if (!chosen) { rejected.push({ shapeKey, reason: 'no-new-valid-free-terminal-column-in-bounded-pool' }); continue; }
        roots.push(r); accept(chosen);
    }
    // Alternating staircase programs are bounded, self-avoiding on each layer.
    // Group the JOINT upper/lower topology, not each model replacement as a family.
    const programs = new Map();
    for (const u of ['RL', 'LR', 'RLRL', 'LRLR']) for (const l of ['R', 'L', 'RL', 'LR', 'RLR', 'LRL', 'RLRL', 'LRLR']) {
        const shape = canonicalTransferShape(u, l); if (!programs.has(shape)) programs.set(shape, [u, l]);
    }
    const novelCross = [...programs].filter(([shape]) => !oldCross.has(shape)).sort(([a], [b]) => cmp(hash([P41_SEED, a]), hash([P41_SEED, b])));
    for (const [i, [shapeKey, [u, l]]] of novelCross.entries()) {
        if (i >= 12) break;
        const r = root('registered-drop-to-ground-receiver', shapeKey, i % 3 === 0 ? 'validation-new' : 'train-new', false);
        const batch = crossedRows(u, l, r, args, roots.length); roots.push(r); accept(batch);
    }
    requireValid(roots.some(r => r.role === 'validation-new' && r.kind === 'straight-fed-curved-return'), 'no-new-return-validation');
    const reservation = reserveRoles(roots, rows);
    return { version: P41_VERSION, rootSeed: P41_SEED, enumeration, rejected, rows, roots, reservation,
        selectionUsesPhysicalLabels: false, selectionUsesGnn: false, oldCandidateGeometriesAudited: args.historical.length,
        oldOutcomesReadForSelection: false, sealed12UsedForGeneration: false, newPhysicalTrials: 0, formalTrainingEligible: false };
}
export function auditComplexRows(generation, args) {
    const reservation = reserveRoles(generation.roots, generation.rows);
    requireValid(JSON.stringify(reservation) === JSON.stringify(generation.reservation), 'reservation-mismatch');
    const signatures = new Set(), old = new Set(args.historical.map(physicalLayoutSignature));
    const oldLoops = new Set(args.historical.map(upperTurnWord).filter(Boolean).map(canonicalLoopTurns));
    const oldCross = new Set(args.historical.map(historicalTransferShape).filter(x => x !== null));
    const finite = value => {
        if (typeof value === 'number') requireValid(Number.isFinite(value), 'nonfinite-number');
        else if (value && typeof value === 'object') for (const v of Object.values(value)) finite(v);
    };
    finite(generation);
    for (const row of generation.rows) {
        const c = row.candidate, { candidateId, version, ...body } = c;
        requireValid(version === P41_VERSION && candidateId === 'p41-' + hash(body).slice(0, 20), 'candidate-hash');
        requireValid(row.runStatus === 'not-run' && row.captureLabel === null && row.labelMask === false
            && row.formalTrainingEligible === false && c.formalTrainingEligible === false && c.trainingEligible === false, 'forged-label-or-training-status');
        const graph = graphFor(c.graph.entities.filter(e => e.modelName !== '1.glb'), c.graph.inventory, args);
        requireValid(JSON.stringify(graph) === JSON.stringify(c.graph), 'graph-rebuild');
        const k = createUnifiedContract(c, args.basinEvidence);
        requireValid(c.taskFamilyId === taskIdentity(graph, k.nodes[0]) && c.taskId === c.taskFamilyId + '-development', 'task-identity');
        const r = generation.roots.find(r => r.rootId === row.structuralRootId);
        const shape = r.kind === 'straight-fed-curved-return' ? canonicalLoopTurns(upperTurnWord(c)) : historicalTransferShape(c);
        requireValid(shape === r.shapeKey && r.rootId === 'p41-root-' + hash([r.kind, shape]).slice(0, 16), 'derived-shape-root');
        requireValid(r.oldShapeSeen === (r.kind === 'straight-fed-curved-return' ? oldLoops : oldCross).has(shape), 'historical-shape-exposure');
        const signature = physicalLayoutSignature(c);
        requireValid(signature === row.signature && !signatures.has(signature) && !old.has(signature), 'layout-duplicate-or-signature'); signatures.add(signature);
        requireValid(JSON.stringify(k.semanticInput) === JSON.stringify(row.semanticInput), 'static-input');
        requireValid(JSON.stringify(auditPhysicalRelease(c, args.root)) === JSON.stringify(row.release), 'release-audit');
        requireValid(row.geometryAudit.functionalEntities === graph.entities.filter(e => e.modelName !== '1.glb').length
            && row.geometryAudit.supportEntities === graph.entities.filter(e => e.modelName === '1.glb').length
            && row.geometryAudit.visitsIncludingMK === c.walk.length + 1 && row.geometryAudit.physicsVerified === false
            && JSON.stringify(row.geometryAudit.plannedReusedEntities) === JSON.stringify(k.plannedReusedEntities)
            && row.geometryAudit.intermediateTransfer === Boolean(k.intermediate) && row.geometryAudit.interfaceKind === k.interfaceKind, 'geometry-audit');
        requireValid(!c.graph.entities.some(e => ['9.glb', '10.glb'].includes(e.modelName)), 'sealed-counterflow-mechanism-excluded');
    }
    requireValid(generation.roots.filter(r => r.role === 'validation-new').every(r => !r.oldShapeSeen), 'old-shape-not-new-validation');
    return true;
}
