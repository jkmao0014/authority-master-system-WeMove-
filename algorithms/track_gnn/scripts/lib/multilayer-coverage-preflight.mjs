import { createHash } from 'node:crypto';
import { supportedChannelModes, validateChannelWalk } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { measuredFourLowerModes, measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { nonuniformChannelModes, buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createGeneralObserverContract } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { canonicalTurnFamily, deriveUpperTurnFamily } from './multilayer-family-preflight.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';

export const COVERAGE_VERSION = 'multilayer-coverage-preflight-p24-v1';
const hash = v => createHash('sha256').update(JSON.stringify(v)).digest('hex');
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]], rotations = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
const cell = e => [e.col, e.row, e.layer].join(','), sameRotation = (a, b) => Math.abs(Math.sin(a - b)) < 1e-7 && Math.cos(a - b) > 0;
function node(e, mode) {
    const key = p => [p.x, p.y, p.z].map(v => Number(v.toFixed(8))).join(',');
    const world = p => p && ({ x: e.col + .5 + p.x, y: e.layer + p.y, z: e.row + .5 + p.z });
    return { channelId: e.instanceId + '@' + mode.id,
        physicalChannelId: e.instanceId + ':' + [key(mode.geometryPorts.input.point), mode.geometryPorts.output ? key(mode.geometryPorts.output.point) : 'MK'].sort().join('|'),
        instanceId: e.instanceId, modelName: e.modelName, modeId: mode.id, mode, placement: { ...e, mode, modeId: mode.id },
        input: world(mode.geometryPorts.input.point), output: world(mode.geometryPorts.output?.point), terminal: mode.terminal === true };
}
function modePool(evidence) {
    const pool = [];
    for (const modelName of ['2.glb', '4.glb', '5.glb', '6.glb', '7.glb', '8.glb', '9.glb', '10.glb', '11.glb', 'MK.glb']) for (const rotation of rotations) {
        const modes = supportedChannelModes({ modelName, rotation }).filter(m => m.entryLane === 'top' || m.terminal);
        if (modelName === '4.glb') modes.push(...measuredFourLowerModes(rotation, evidence.fourEvidence));
        if (evidence.curveEvidence[modelName]) modes.push(...nonuniformChannelModes(rotation, evidence.curveEvidence[modelName]));
        for (const mode of modes) pool.push({ modelName, rotation, mode });
    }
    return pool;
}
function next(last, option, instanceId) {
    if (!option || !last.output) return null;
    const p = option.mode.geometryPorts.input.point, v = [last.output.x - .5 - p.x, last.output.z - .5 - p.z, last.output.y - p.y];
    if (v.some(x => Math.abs(x - Math.round(x)) > 1e-7)) return null;
    const [col, row, layer] = v.map(Math.round), e = { instanceId, modelName: option.modelName, col, row, layer, rotation: option.rotation };
    return { entity: e, node: node(e, option.mode) };
}
// Fixed lexical composition order, not random search or model selection.
export function* straightRunCompositions(total, count = 6, maxRun = 4) {
    if (!Number.isInteger(total) || total < 0 || !Number.isInteger(count) || count < 1 || !Number.isInteger(maxRun) || maxRun < 0) throw Error('P24-invalid-composition');
    if (count === 1) { if (total <= maxRun) yield [total]; return; }
    for (let n = 0; n <= Math.min(maxRun, total); n++) for (const tail of straightRunCompositions(total - n, count - 1, maxRun)) yield [n, ...tail];
}
function upper(word, runs, startModel, pool) {
    const option = pool.find(o => o.modelName === startModel && o.mode.entryLane === 'top' && o.mode.inputTravelDir === 0 && o.mode.outputDir === 0);
    const e = { instanceId: 'e0', modelName: startModel, col: 0, row: 0, layer: 1, rotation: option.rotation };
    const state = { entities: [e], walk: [node(e, option.mode)] }; let direction = 0, straightIndex = 0;
    const add = o => { const n = next(state.walk.at(-1), o, 'e' + state.entities.length);
        if (!n || state.entities.some(e => cell(e) === cell(n.entity))) return false;
        state.entities.push(n.entity); state.walk.push(n.node); return true; };
    for (const [i, turn] of [...word].entries()) {
        const out = (direction + (turn === 'R' ? 1 : 3)) % 4;
        if (!add(pool.find(o => o.modelName === '7.glb' && o.mode.entryLane === 'top' && o.mode.inputTravelDir === direction && o.mode.outputDir === out))) return null;
        direction = out;
        for (let j = 0; j < runs[i]; j++) if (!add(pool.find(o => o.modelName === (++straightIndex % 2 ? '2.glb' : '4.glb')
            && o.mode.entryLane === 'top' && o.mode.inputTravelDir === direction && o.mode.outputDir === direction))) return null;
    }
    const dx = 1 - Math.min(...state.entities.map(e => e.col)), dz = 1 - Math.min(...state.entities.map(e => e.row));
    const entities = state.entities.map(e => ({ ...e, col: e.col + dx, row: e.row + dz }));
    if (entities.some(e => e.col > 9 || e.row > 9)) return null;
    return { entities, walk: state.walk.map((n, i) => node(entities[i], n.mode)) };
}
function assemble(state, family, pool, evidence, basinEvidence, root, terminalType, recipe) {
    const last = state.walk.at(-1), d = last.mode.outputDir, option = pool.find(o => o.modelName === 'MK.glb' && o.mode.inputTravelDir === d);
    const end = { instanceId: 'mk', modelName: 'MK.glb', col: last.placement.col + dirs[d][0], row: last.placement.row + dirs[d][1],
        layer: terminalType === 'contact' ? last.placement.layer : 0, rotation: option.rotation };
    if (end.col < 0 || end.row < 0 || end.col >= 11 || end.row >= 11 || state.entities.some(e => e.col === end.col && e.row === end.row)) return null;
    const functional = [...state.entities, end]; if (functional.length < 6 || functional.length > 16) return null;
    const entities = [...functional, ...functional.filter(e => e.layer === 1).map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
    const usage = entities.reduce((m, e) => (m[e.modelName] = (m[e.modelName] ?? 0) + 1, m), {});
    if (Object.entries(usage).some(([m, n]) => n > (family.inventory[m] ?? 0))) return null;
    const graph = buildNonuniformPhysicalGraph({ entities, workspace: { cols: 11, rows: 11, layers: 2 }, inventory: family.inventory }, evidence);
    const walk = state.walk.map(n => n.channelId), endNode = graph.nodes.find(n => n.instanceId === 'mk' && n.modeId === option.mode.id);
    validateChannelWalk(graph, walk, { requireMK: false });
    if (terminalType === 'contact' && !measuredPortConnection(last, endNode).ok) return null;
    if (terminalType === 'passive-flight' && last.output.y <= endNode.input.y) return null;
    const body = { graph, walk, endChannelId: endNode.channelId, terminalTransfer: { type: terminalType },
        ...(terminalType === 'passive-flight' ? { proposedFlight: { from: walk.at(-1), to: endNode.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null } } : {}),
        taskId: family.taskId, taskFamilyId: family.taskFamilyId, routeFamilyId: family.routeFamilyId, routeLineageId: family.routeLineageId,
        structuralRoot: family.canonicalTurnWord, recipe, generationPurpose: 'coverage-preflight-only-no-physics', trainingEligible: false, formalTrainingEligible: false };
    const candidate = { version: COVERAGE_VERSION, candidateId: 'p24-' + hash(body).slice(0, 20), ...body };
    if (deriveUpperTurnFamily(candidate) !== family.canonicalTurnWord) throw Error('P24-false-family');
    const release = auditPhysicalRelease(candidate, root); if (release.status !== 'reference-clearance-compatible') return null;
    const contract = createGeneralObserverContract(candidate, basinEvidence);
    return { candidate, release, geometryAudit: { status: 'static-preflight-passed', functionalEntities: functional.length, supportEntities: entities.length - functional.length,
        channelVisitsIncludingMK: walk.length + 1, plannedReusedEntities: contract.plannedReusedEntities,
        plannedStaticFunctionalBaseLayers: [...new Set(state.walk.map(n => n.placement.layer))].sort(), terminalTransfer: terminalType,
        terminalPhysicalOutcome: 'requires-rapier', actualVisitedBaseLayers: null, physicsVerified: false, captured: null },
        runStatus: 'not-run', captureLabel: null, labelMask: false };
}
function singleReuseSearch(state, family, pool, evidence, basinEvidence, root, maxExpanded, recipe) {
    const last = state.walk.at(-1), drop = next(last, pool.find(o => o.modelName === '11.glb' && o.mode.ability === 'drop' && o.mode.inputTravelDir === last.mode.outputDir), 'e' + state.entities.length);
    if (!drop || state.entities.some(e => cell(e) === cell(drop.entity)) || drop.entity.col < 0 || drop.entity.row < 0 || drop.entity.col >= 11 || drop.entity.row >= 11) return { row: null, expanded: 0, reason: 'drop-cell-rejected' };
    const lower = pool.filter(o => ['middle', 'lower-high', 'lower-low'].includes(o.mode.entryLane));
    let beam = [{ entities: [...state.entities, drop.entity], walk: [...state.walk, drop.node], used: new Set([...state.walk, drop.node].map(n => n.physicalChannelId)), reused: [] }], expanded = 0;
    for (let depth = 0; depth < 12 && beam.length && expanded < maxExpanded; depth++) {
        const children = [];
        for (const s of beam) {
            if (expanded >= maxExpanded) break; expanded++;
            if (s.reused.length === 1) { const row = assemble(s, family, pool, evidence, basinEvidence, root, 'passive-flight', recipe); if (row) return { row, expanded, reason: 'single-reuse-static-found' }; }
            if (s.walk.length >= 31) continue;
            for (const option of lower) {
                const n = next(s.walk.at(-1), option, 'e' + s.entities.length); if (!n) continue;
                const e = n.entity; if (e.layer !== 1 || e.col < 0 || e.row < 0 || e.col >= 11 || e.row >= 11) continue;
                const old = s.entities.find(e0 => cell(e0) === cell(e));
                if (old && (old.modelName !== e.modelName || !sameRotation(old.rotation, e.rotation))) continue;
                if (!old && s.entities.length >= 15) continue;
                const now = old ? node(old, option.mode) : n.node;
                if (s.used.has(now.physicalChannelId) || !measuredPortConnection(s.walk.at(-1), now).ok) continue;
                const reused = old ? [...new Set([...s.reused, old.instanceId])] : s.reused; if (reused.length > 1) continue;
                const entities = old ? s.entities : [...s.entities, e];
                if (entities.filter(x => x.modelName === e.modelName).length > (family.inventory[e.modelName] ?? 0)) continue;
                children.push({ entities, walk: [...s.walk, now], used: new Set([...s.used, now.physicalChannelId]), reused });
            }
        }
        const seen = new Set();
        const distance = s => { const p = s.walk.at(-1).placement; return Math.min(...state.entities.map(e => Math.abs(e.col - p.col) + Math.abs(e.row - p.row))); };
        beam = children.sort((a, b) => b.reused.length - a.reused.length || distance(a) - distance(b) || cmp(a.walk.map(n => n.channelId).join('|'), b.walk.map(n => n.channelId).join('|')))
            .filter(s => { const k = s.walk.map(n => n.channelId).join('|'); if (seen.has(k)) return false; seen.add(k); return true; }).slice(0, 64);
    }
    return { row: null, expanded, reason: expanded >= maxExpanded ? 'bounded-geometry-budget-reached-not-proof-of-infeasibility' : 'bounded-grammar-exhausted-not-proof-of-infeasibility' };
}
export function generateCoveragePreflight({ prior, evidence, basinEvidence, root, maxRecipesPerLength = 256, maxSingleExpanded = 400 } = {}) {
    if (!Number.isInteger(maxRecipesPerLength) || maxRecipesPerLength < 1 || maxRecipesPerLength > 256 || !Number.isInteger(maxSingleExpanded) || maxSingleExpanded < 1 || maxSingleExpanded > 400) throw Error('P24-budget-cap');
    if (prior.families.length !== 12 || new Set(prior.families.map(f => canonicalTurnFamily(f.canonicalTurnWord))).size !== 12) throw Error('P24-parent-families-required');
    const pool = modePool(evidence), candidates = [], log = [], releaseAudits = [];
    for (const start of pool.filter(o => o.rotation === 0 && o.mode.entryLane === 'top' && ['4.glb', '5.glb', '6.glb', '7.glb', '8.glb', '9.glb', '10.glb'].includes(o.modelName))) {
        const e = { instanceId: 'release-audit', modelName: start.modelName, col: 5, row: 5, layer: 1, rotation: 0 }, n = node(e, start.mode);
        releaseAudits.push(auditPhysicalRelease({ candidateId: 'static-release-audit-' + start.mode.id, walk: [n.channelId], graph: { nodes: [n] } }, root));
    }
    for (const family of prior.families) {
        // Count variants stay with the parent's family/lineage, never new independent roots.
        for (const target of [13, 14, 15, 16]) {
            let attempted = 0, found = false;
            for (const runs of straightRunCompositions(target - 8)) {
                if (attempted++ >= maxRecipesPerLength) break;
                const state = upper(family.canonicalTurnWord, runs, '4.glb', pool); if (!state) continue;
                const row = assemble(state, family, pool, evidence, basinEvidence, root, 'contact', { type: 'long-count-variant', startModel: '4.glb', runs, target });
                if (row) { candidates.push(row); found = true; break; }
            }
            log.push({ routeFamilyId: family.routeFamilyId, target, attempted: Math.min(attempted, maxRecipesPerLength), status: found ? 'static-found' : 'bounded-recipe-pending' });
        }
        for (const startModel of ['4.glb', '9.glb', '10.glb']) {
            const runs = Array.from({ length: 6 }, (_, i) => family.straightAfter.includes(i) ? 1 : 0), state = upper(family.canonicalTurnWord, runs, startModel, pool);
            if (!state) { log.push({ routeFamilyId: family.routeFamilyId, startModel, status: 'single-root-shape-rejected', expanded: 0 }); continue; }
            const result = singleReuseSearch(state, family, pool, evidence, basinEvidence, root, maxSingleExpanded, { type: 'single-reuse-search', startModel, runs });
            if (result.row) candidates.push(result.row);
            log.push({ routeFamilyId: family.routeFamilyId, startModel, status: result.reason, expanded: result.expanded });
        }
    }
    return { version: COVERAGE_VERSION, families: prior.families.map(f => ({ ...f, inheritance: 'P23-family-and-lineage-preserved-no-new-independent-family' })),
        candidates, releaseAudits, log, budgets: { maxRecipesPerLength, maxSingleExpanded, lowerBeamWidth: 64, maxLowerDepth: 12 },
        newPhysicalRuns: 0, gnnInvoked: false, trainingEligible: false, formalTrainingEligible: false };
}

export function validateCoverageRow(row, { evidence, basinEvidence, root }) {
    const c = row.candidate, graph = buildNonuniformPhysicalGraph({ entities: c.graph.entities, inventory: c.graph.inventory, workspace: c.graph.workspace }, evidence);
    if (JSON.stringify(graph) !== JSON.stringify(c.graph)) throw Error('P24-rebuilt-graph-mismatch');
    const contract = createGeneralObserverContract(c, basinEvidence), functional = graph.entities.filter(e => e.modelName !== '1.glb').length;
    const { candidateId, version, ...body } = c;
    if (version !== COVERAGE_VERSION || candidateId !== 'p24-' + hash(body).slice(0, 20)) throw Error('P24-candidate-hash-mismatch');
    if (deriveUpperTurnFamily(c) !== c.structuralRoot || functional !== row.geometryAudit.functionalEntities
        || JSON.stringify(contract.plannedReusedEntities) !== JSON.stringify(row.geometryAudit.plannedReusedEntities)) throw Error('P24-audit-mismatch');
    if (row.geometryAudit.supportEntities !== graph.entities.length - functional || row.geometryAudit.channelVisitsIncludingMK !== c.walk.length + 1
        || row.geometryAudit.status !== 'static-preflight-passed' || row.geometryAudit.terminalTransfer !== contract.transferType
        || row.geometryAudit.terminalPhysicalOutcome !== 'requires-rapier' || row.geometryAudit.actualVisitedBaseLayers !== null
        || JSON.stringify(row.geometryAudit.plannedStaticFunctionalBaseLayers) !== JSON.stringify([...new Set(contract.nodes.map(n => n.placement.layer))].sort())) throw Error('P24-audit-mismatch');
    if (c.recipe.target && functional !== c.recipe.target) throw Error('P24-exact-count-mismatch');
    if (JSON.stringify(auditPhysicalRelease(c, root)) !== JSON.stringify(row.release)) throw Error('P24-release-audit-mismatch');
    if (row.runStatus !== 'not-run' || row.captureLabel !== null || row.labelMask !== false || row.geometryAudit.physicsVerified !== false
        || row.geometryAudit.captured !== null || c.trainingEligible !== false || c.formalTrainingEligible !== false) throw Error('P24-fabricated-physical-label');
    return { candidateId, functional, reused: contract.plannedReusedEntities.length };
}
