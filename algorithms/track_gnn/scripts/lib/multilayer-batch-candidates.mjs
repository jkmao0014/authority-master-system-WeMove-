import { createHash } from 'node:crypto';
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createGeneralObserverContract } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { createIntermediateContract } from '../../assets/vendor/motion-design/IntermediateFlightObserver.js';
import { addReverseUpperChannels } from './reverse-upper-single-reuse.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';

export const BATCH_VERSION = 'multilayer-balanced-development-p27-v1', ROOT_SEED = 20261019;
export const hash = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');
const rotations = [0, Math.PI / 2, Math.PI, -Math.PI / 2], dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]], cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const point = p => [p.x, p.y, p.z].map(n => Number(n.toFixed(6)));
export function physicalLayoutSignature(c) {
    return hash(rotations.map(angle => {
        const rotate = p => ({ x: Math.cos(angle) * p.x + Math.sin(angle) * p.z, y: p.y, z: -Math.sin(angle) * p.x + Math.cos(angle) * p.z });
        const centers = c.graph.entities.map(e => rotate({ x: e.col + .5, y: e.layer, z: e.row + .5 }));
        const minX = Math.min(...centers.map(p => p.x)), minZ = Math.min(...centers.map(p => p.z));
        const normalize = p => { const q = rotate(p); return point({ x: q.x - minX, y: q.y, z: q.z - minZ }); };
        const keys = new Map(c.graph.entities.map((e, i) => [e.instanceId, [e.modelName, ...point({ x: centers[i].x - minX, y: centers[i].y, z: centers[i].z - minZ }),
            e.modelName === '1.glb' ? 0 : Number((((e.rotation + angle) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI)).toFixed(6))].join(':')]));
        const visits = [...c.walk, c.endChannelId].map(id => { const n = c.graph.nodes.find(n => n.channelId === id); return [keys.get(n.instanceId), normalize(n.input), n.output ? normalize(n.output) : 'MK']; });
        return JSON.stringify({ entities: [...keys.values()].sort(cmp), visits, terminal: c.terminalTransfer?.type ?? (c.proposedFlight ? 'passive-flight' : 'contact'),
            intermediate: c.intermediateTransfers?.map(t => [c.walk.indexOf(t.from), c.walk.indexOf(t.to)]) ?? [] });
    }).sort(cmp)[0]);
}
function mode(modelName, from, to, ability) {
    const m = rotations.flatMap(rotation => supportedChannelModes({ modelName, rotation })).find(m => m.entryLane === 'top' && m.inputTravelDir === from && m.outputDir === to && (!ability || m.ability === ability));
    if (!m) throw Error('P27-unregistered-recipe-mode'); return m;
}
function inventory() { return { '1.glb': 16, '2.glb': 16, '4.glb': 8, '5.glb': 8, '6.glb': 8, '7.glb': 8, '8.glb': 8, '9.glb': 2, '10.glb': 2, '11.glb': 2, 'MK.glb': 1 }; }
const spec = n => ({ instanceId: n.instanceId, from: n.mode.inputTravelDir, to: n.mode.outputDir, lane: n.mode.entryLane, ability: n.mode.ability });
function make({ functional, visits, terminalType = 'contact', intermediateAt = null, family, lineage, stock = inventory(), ancestry, recipe }, args) {
    const entities = [...functional, ...functional.filter(e => e.layer === 1).map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
    let graph = buildNonuniformPhysicalGraph({ entities, inventory: stock, workspace: { cols: 11, rows: 11, layers: 2 } }, args.evidence);
    if (visits.some(v => v.reverse)) graph = addReverseUpperChannels(graph, args.proofs);
    const nodes = visits.map(v => graph.nodes.find(n => n.instanceId === v.instanceId && n.mode.inputTravelDir === v.from && n.mode.outputDir === v.to
        && n.mode.entryLane === v.lane && n.mode.ability === v.ability && (!v.reverse || n.modeId.includes('p26-reverse-top'))));
    const end = graph.nodes.find(n => n.instanceId === 'mk' && n.terminal);
    if (!end || nodes.some(n => !n)) throw Error('P27-recipe-channel-missing');
    const walk = nodes.map(n => n.channelId), terminal = { type: terminalType };
    const flight = (a, b) => ({ from: a.channelId, to: b.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null });
    const taskInput = { inventory: stock, workspace: graph.workspace, startModel: nodes[0].modelName, startMode: nodes[0].modeId, initialization: 'frozen-baseline-above-GLB-bounds' };
    const taskFamilyId = 'p27-task-' + hash(taskInput).slice(0, 16);
    const body = { graph, walk, endChannelId: end.channelId, terminalTransfer: terminal,
        ...(terminalType === 'passive-flight' ? { proposedFlight: flight(nodes.at(-1), end) } : {}),
        ...(intermediateAt !== null ? { intermediateTransfers: [flight(nodes[intermediateAt], nodes[intermediateAt + 1])] } : {}),
        taskId: taskFamilyId + '-development', taskFamilyId, routeFamilyId: family, routeLineageId: lineage, ancestry, recipe,
        generationPurpose: 'fixed-120-development-candidates-before-new-physical-labels', trainingEligible: false, formalTrainingEligible: false };
    const c = { version: BATCH_VERSION, candidateId: 'p27-' + hash(body).slice(0, 20), ...body };
    const contract = intermediateAt !== null ? createIntermediateContract(c, args.basinEvidence) : createGeneralObserverContract(c, args.basinEvidence);
    const release = auditPhysicalRelease(c, args.root); if (release.status !== 'reference-clearance-compatible') throw Error('P27-release-pending');
    return { candidate: c, release, signature: physicalLayoutSignature(c), stratum: contract.plannedReusedEntities.length === 0 ? 'no-reuse' : contract.plannedReusedEntities.length === 1 ? 'single-reuse' : 'multiple-reuse',
        geometryAudit: { functionalEntities: functional.length, supportEntities: entities.length - functional.length, visitsIncludingMK: walk.length + 1,
            plannedReusedEntities: contract.plannedReusedEntities, intermediateTransfer: intermediateAt !== null,
            plannedNonMKBaseLayers: [...new Set(nodes.map(n => n.placement.layer))].sort(), physicsVerified: false, actualVisitedBaseLayers: null },
        runStatus: 'not-run', captureLabel: null, labelMask: false };
}
function fromParent(c, args, replacements = {}, recipe = { kind: 'parent-static-not-run' }) {
    const functional = c.graph.entities.filter(e => e.modelName !== '1.glb').map(e => ({ ...e, ...(e.modelName === 'MK.glb' ? { instanceId: 'mk' } : {}) }));
    const visits = c.walk.map(id => spec(c.graph.nodes.find(n => n.channelId === id)));
    for (const [id, modelName] of Object.entries(replacements)) {
        const e = functional.find(e => e.instanceId === id), v = visits.find(v => v.instanceId === id);
        if (visits.filter(v => v.instanceId === id).length !== 1 || v.lane !== 'top' || v.ability !== 'curve') throw Error('P27-illegal-model-substitution');
        const m = mode(modelName, v.from, v.to, 'curve'); e.modelName = modelName; e.rotation = m.rotation;
    }
    return make({ functional, visits, terminalType: c.terminalTransfer.type, family: c.routeFamilyId, lineage: c.routeLineageId, stock: c.graph.inventory,
        ancestry: { candidateId: c.candidateId, taskFamilyId: c.taskFamilyId, routeFamilyId: c.routeFamilyId, routeLineageId: c.routeLineageId }, recipe }, args);
}
function singleRectangle(width, height, startModel, turnModel, extension, args) {
    const functional = [{ instanceId: 'start', modelName: startModel, col: 2, row: 3, layer: 1, rotation: 0 }];
    const visits = [{ instanceId: 'start', from: 3, to: 3, lane: 'top', ability: 'straight', reverse: true }];
    function add(modelName, col, row, from, to, ability) {
        const m = mode(modelName, from, to, ability), instanceId = 'e' + functional.length;
        functional.push({ instanceId, modelName, col, row, layer: 1, rotation: m.rotation }); visits.push({ instanceId, from, to, lane: 'top', ability: m.ability });
    }
    add(turnModel, 2, 2, 3, 0, 'curve');
    for (let x = 3; x < 2 + width; x++) add('2.glb', x, 2, 0, 0, 'straight');
    add(turnModel, 2 + width, 2, 0, 1, 'curve');
    for (let y = 3; y < 2 + height; y++) add('2.glb', 2 + width, y, 1, 1, 'straight');
    add(turnModel, 2 + width, 2 + height, 1, 2, 'curve');
    for (let x = 1 + width; x > 2; x--) add('2.glb', x, 2 + height, 2, 2, 'straight');
    add(turnModel, 2, 2 + height, 2, 3, 'curve');
    for (let y = 1 + height; y > 4; y--) add('2.glb', 2, y, 3, 3, 'straight');
    add('11.glb', 2, 4, 3, 3, 'drop');
    let out = startModel === '9.glb' ? 0 : 2, lastCol = 2, lastRow = 3;
    visits.push({ instanceId: 'start', from: 3, to: out, lane: 'lower-high', ability: 'curve' });
    if (extension) {
        const modelName = startModel === '9.glb' ? '8.glb' : '7.glb';
        functional.push({ instanceId: 'lower-extension', modelName, col: 2 + dirs[out][0], row: 3, layer: 1, rotation: 0 });
        visits.push({ instanceId: 'lower-extension', from: out, to: 1, lane: 'lower-low', ability: 'curve' }); lastCol += dirs[out][0]; out = 1;
    }
    const endMode = rotations.flatMap(rotation => supportedChannelModes({ modelName: 'MK.glb', rotation })).find(m => m.inputTravelDir === out);
    functional.push({ instanceId: 'mk', modelName: 'MK.glb', col: lastCol + dirs[out][0], row: lastRow + dirs[out][1], layer: 0, rotation: endMode.rotation });
    return make({ functional, visits, terminalType: 'passive-flight', family: 'p26-four-turn-reverse-start-return-family', lineage: 'p26-four-turn-reverse-start-return-lineage',
        ancestry: { stage: 'P26', family: 'p26-four-turn-reverse-start-return-family' }, recipe: { kind: 'single-rectangle', width, height, startModel, turnModel, extension } }, args);
}
function crossLayer(target, turnModel, ancestry, args) {
    const functional = [{ instanceId: 'start', modelName: '2.glb', col: 1, row: 2, layer: 1, rotation: 0 },
        { instanceId: 'drop', modelName: '11.glb', col: 2, row: 2, layer: 1, rotation: 0 },
        { instanceId: 'receiver', modelName: '4.glb', col: 3, row: 2, layer: 0, rotation: 0 }];
    const visits = [{ instanceId: 'start', from: 0, to: 0, lane: 'top', ability: 'straight' }, { instanceId: 'drop', from: 0, to: 0, lane: 'top', ability: 'drop' },
        { instanceId: 'receiver', from: 0, to: 0, lane: 'top', ability: 'straight' }];
    const path = [[4, 2, 0, 1], [4, 3, 1, 1], [4, 4, 1, 1], [4, 5, 1, 1], [4, 6, 1, 0], [5, 6, 0, 0], [6, 6, 0, 0],
        [7, 6, 0, 3], [7, 5, 3, 3], [7, 4, 3, 3], [7, 3, 3, 0], [8, 3, 0, 0]].slice(0, target - 4);
    for (const [col, row, from, to] of path) {
        const modelName = from === to ? '2.glb' : turnModel, ability = from === to ? 'straight' : 'curve', m = mode(modelName, from, to, ability), instanceId = 'lower-' + visits.length;
        functional.push({ instanceId, modelName, col, row, layer: 0, rotation: m.rotation }); visits.push({ instanceId, from, to, lane: 'top', ability });
    }
    const [col, row, , out] = path.at(-1), end = rotations.flatMap(rotation => supportedChannelModes({ modelName: 'MK.glb', rotation })).find(m => m.inputTravelDir === out);
    functional.push({ instanceId: 'mk', modelName: 'MK.glb', col: col + dirs[out][0], row: row + dirs[out][1], layer: 0, rotation: end.rotation });
    return make({ functional, visits, intermediateAt: 1, family: ancestry.routeFamilyId, lineage: ancestry.routeLineageId,
        ancestry: { candidateId: ancestry.candidateId, routeLineageId: ancestry.routeLineageId }, recipe: { kind: 'cross-layer-prefix', target, turnModel } }, args);
}
function spread(rows, count, key) {
    const buckets = new Map();
    for (const r of [...rows].sort((a, b) => cmp(hash(ROOT_SEED + a.signature), hash(ROOT_SEED + b.signature)))) { const k = key(r); if (!buckets.has(k)) buckets.set(k, []); buckets.get(k).push(r); }
    const keys = [...buckets.keys()].sort(cmp), selected = [];
    while (selected.length < count && keys.some(k => buckets.get(k).length)) for (const k of keys) { if (selected.length === count) break; if (buckets.get(k).length) selected.push(buckets.get(k).shift()); }
    if (selected.length !== count) throw Error('P27-insufficient-stratum'); return selected;
}
export function generateBalancedBatch({ prior, coverage, p25, p26, historicalCandidates, ...args }) {
    const old = new Set(historicalCandidates.map(physicalLayoutSignature)), seen = new Set(), rejected = [], parentPool = [], singlePool = [], multiPool = [];
    function accept(row, pool) { if (old.has(row.signature)) { rejected.push({ candidateId: row.candidate.candidateId, reason: 'historical-physical-layout-excluded' }); return; }
        if (seen.has(row.signature)) { rejected.push({ candidateId: row.candidate.candidateId, reason: 'duplicate-physical-layout' }); return; } seen.add(row.signature); pool.push(row); }
    for (const row of [...prior.candidates, ...coverage.candidates].filter(r => r.geometryAudit.plannedReusedEntities.length === 0)) accept(fromParent(row.candidate, args), parentPool);
    for (const [w, h] of [[2, 3], [2, 4], [2, 5], [3, 3], [3, 4], [4, 3]]) for (const start of ['9.glb', '10.glb']) for (const turn of ['5.glb', '6.glb', '7.glb', '8.glb']) for (const extension of [false, true])
        accept(singleRectangle(w, h, start, turn, extension, args), singlePool);
    const multi = prior.candidates.find(r => r.geometryAudit.plannedReusedEntities.length > 1).candidate;
    for (let i = 0; i < 256; i++) {
        const names = i.toString(4).padStart(4, '0').split('').map(n => ['5.glb', '6.glb', '7.glb', '8.glb'][Number(n)]);
        accept(fromParent(multi, args, Object.fromEntries(['e1', 'e2', 'e4', 'e8'].map((id, j) => [id, names[j]])), { kind: 'multiple-reuse-nonreused-curve-substitution', models: names }), multiPool);
    }
    const cross = [];
    for (let n = 6; n <= 16; n++) accept(crossLayer(n, '7.glb', p25.candidate, args), cross);
    accept(crossLayer(6, '8.glb', p25.candidate, args), cross);
    if (cross.length !== 12) throw Error('P27-cross-layer-coverage');
    const parents = spread(parentPool, 28, r => r.candidate.routeFamilyId);
    const parentOrder = spread(parents, 28, r => String(r.geometryAudit.functionalEntities).padStart(2, '0'));
    const crossOrder = spread(cross, 12, r => String(r.geometryAudit.functionalEntities).padStart(2, '0'));
    // Every 30-trial batch contains 10 per reuse stratum and 3 intermediate flights.
    const noReuse = Array.from({ length: 4 }, (_, b) => [...crossOrder.slice(b * 3, b * 3 + 3), ...parentOrder.slice(b * 7, b * 7 + 7)]).flat();
    const single = spread(singlePool, 40, r => r.geometryAudit.functionalEntities + ':' + r.candidate.graph.entities[0].modelName);
    const multiple = spread(multiPool, 40, r => r.candidate.recipe.models[0]);
    const queues = [noReuse, ...[single, multiple].map(rows => spread(rows, rows.length, r => String(r.geometryAudit.functionalEntities).padStart(2, '0')))], candidates = [];
    while (queues.some(q => q.length)) for (const q of queues) if (q.length) candidates.push(q.shift());
    const selected = candidates.map((r, i) => ({ ...r, runIndex: i, batchIndex: Math.floor(i / 30) }));
    if (new Set(selected.map(r => r.signature)).size !== 120 || new Set(selected.map(r => r.candidate.candidateId)).size !== 120) throw Error('P27-invalid-batch-count-or-duplicates');
    return { version: BATCH_VERSION, rootSeed: ROOT_SEED, plannedCount: 120, plannedBatchSize: 30, candidates: selected, rejected,
        pools: { noReuse: parentPool.length + cross.length, singleReuse: singlePool.length, multipleReuse: multiPool.length },
        strata: { 'no-reuse': 40, 'single-reuse': 40, 'multiple-reuse': 40 },
        independentRouteFamilies: new Set(selected.map(r => r.candidate.routeFamilyId)).size,
        formalTrainingEligible: false, trainingEligible: false, gnnInvoked: false, physicalRuns: 0 };
}
export function validateBatchCandidate(row, args) {
    const c = row.candidate, { candidateId, version, ...body } = c;
    if (version !== BATCH_VERSION || candidateId !== 'p27-' + hash(body).slice(0, 20)) throw Error('P27-candidate-hash-mismatch');
    let graph = buildNonuniformPhysicalGraph({ entities: c.graph.entities, inventory: c.graph.inventory, workspace: c.graph.workspace }, args.evidence);
    if (c.walk.some(id => id.includes('p26-reverse-top'))) graph = addReverseUpperChannels(graph, args.proofs);
    if (JSON.stringify(graph) !== JSON.stringify(c.graph)) throw Error('P27-rebuilt-graph-mismatch');
    const contract = c.intermediateTransfers ? createIntermediateContract(c, args.basinEvidence) : createGeneralObserverContract(c, args.basinEvidence);
    const n = contract.plannedReusedEntities.length, stratum = n === 0 ? 'no-reuse' : n === 1 ? 'single-reuse' : 'multiple-reuse';
    if (stratum !== row.stratum || JSON.stringify(auditPhysicalRelease(c, args.root)) !== JSON.stringify(row.release) || physicalLayoutSignature(c) !== row.signature) throw Error('P27-audit-mismatch');
    if (row.geometryAudit.functionalEntities !== graph.entities.filter(e => e.modelName !== '1.glb').length
        || row.geometryAudit.supportEntities !== graph.entities.filter(e => e.modelName === '1.glb').length || row.geometryAudit.visitsIncludingMK !== c.walk.length + 1
        || JSON.stringify(row.geometryAudit.plannedReusedEntities) !== JSON.stringify(contract.plannedReusedEntities)
        || row.geometryAudit.physicsVerified !== false || row.geometryAudit.actualVisitedBaseLayers !== null || row.runStatus !== 'not-run' || row.labelMask !== false
        || row.captureLabel !== null || c.trainingEligible !== false || c.formalTrainingEligible !== false) throw Error('P27-geometry-or-label-audit-mismatch');
    return true;
}
