import { supportedChannelModes, validateChannelWalk } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { measuredFourLowerModes, measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { nonuniformChannelModes, buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { sha256Hex } from '../../assets/vendor/motion-design/FreeDurationDataset.js';
import { createGeneralObserverContract, GENERAL_PHYSICS } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';

export const FAMILY_PREFLIGHT_VERSION = 'multilayer-structural-preflight-p23-v1';
const directions = [[1, 0], [0, 1], [-1, 0], [0, -1]], cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const cell = e => `${e.col},${e.row},${e.layer}`, rotations = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
const reflect = word => [...word].map(c => c === 'L' ? 'R' : 'L').join('');
export function canonicalTurnFamily(word) {
    if (!/^[LR]{6}$/.test(word)) throw Error('P23-exact-six-turn-root-required');
    const reverse = [...word].reverse().join(''); return [word, reflect(word), reverse, reflect(reverse)].sort(cmp)[0];
}
export function deriveUpperTurnFamily(candidate) {
    let word = '';
    for (const id of candidate.walk) {
        const n = candidate.graph.nodes.find(n => n.channelId === id);
        if (n.mode.ability === 'drop' || n.mode.entryLane !== 'top') break;
        const turn = (n.mode.outputDir - n.mode.inputTravelDir + 4) % 4;
        if (turn === 1) word += 'R'; else if (turn === 3) word += 'L'; else if (turn !== 0) throw Error('P23-unregistered-upper-turn');
    }
    return canonicalTurnFamily(word);
}
function placed(entity, mode) {
    const key = p => [p.x, p.y, p.z].map(v => Number(v.toFixed(8))).join(','), world = p => p && ({ x: entity.col + 0.5 + p.x, y: entity.layer + p.y, z: entity.row + 0.5 + p.z });
    return { channelId: entity.instanceId + '@' + mode.id, physicalChannelId: entity.instanceId + ':' + [key(mode.geometryPorts.input.point), mode.geometryPorts.output ? key(mode.geometryPorts.output.point) : 'MK'].sort().join('|'),
        instanceId: entity.instanceId, modelName: entity.modelName, modeId: mode.id, mode, placement: { ...entity, mode, modeId: mode.id },
        input: world(mode.geometryPorts.input.point), output: world(mode.geometryPorts.output?.point), terminal: mode.terminal === true };
}
function pool(evidence) {
    const result = [];
    for (const modelName of ['2.glb', '4.glb', '5.glb', '6.glb', '7.glb', '8.glb', '9.glb', '10.glb', '11.glb', 'MK.glb']) for (const rotation of rotations) {
        const modes = supportedChannelModes({ modelName, rotation }).filter(m => m.entryLane === 'top' || m.terminal);
        if (modelName === '4.glb') modes.push(...measuredFourLowerModes(rotation, evidence.fourEvidence));
        if (evidence.curveEvidence[modelName]) modes.push(...nonuniformChannelModes(rotation, evidence.curveEvidence[modelName]));
        for (const mode of modes) result.push({ modelName, rotation, mode });
    }
    return result;
}
function nextPlacement(last, option, instanceId) {
    const p = option.mode.geometryPorts.input.point, values = [last.output.x - 0.5 - p.x, last.output.z - 0.5 - p.z, last.output.y - p.y];
    if (values.some(v => Math.abs(v - Math.round(v)) > 1e-7)) return null;
    const [col, row, layer] = values.map(Math.round), e = { instanceId, modelName: option.modelName, col, row, layer, rotation: option.rotation };
    return { entity: e, node: placed(e, option.mode) };
}
function inventory(index) { return { '1.glb': 16, '2.glb': 6 + index % 3, '3.glb': 0, '4.glb': 8 + Math.floor(index / 3) % 3,
    '5.glb': 8 + Math.floor(index / 9) % 3, '6.glb': 8, '7.glb': 8, '8.glb': 8, '9.glb': 4, '10.glb': 4, '11.glb': 2, 'MK.glb': 1 }; }
function topRecipe(word, straightAfter, variant, modes) {
    const startOption = modes.find(m => m.modelName === '4.glb' && m.mode.entryLane === 'top' && m.mode.inputTravelDir === 0 && m.mode.outputDir === 0);
    const entities = [{ instanceId: 'e0', modelName: '4.glb', col: 5, row: 5, layer: 1, rotation: startOption.rotation }], walk = [placed(entities[0], startOption.mode)];
    let direction = 0;
    const add = option => { if (!option) return false; const next = nextPlacement(walk.at(-1), option, 'e' + entities.length);
        if (!next || entities.some(e => cell(e) === cell(next.entity))) return false; entities.push(next.entity); walk.push(next.node); return true; };
    for (const [i, turn] of [...word].entries()) {
        const output = (direction + (turn === 'R' ? 1 : 3)) % 4, preferred = variant === 3 ? (i % 2 ? '8.glb' : '7.glb') : ['7.glb', '5.glb', '8.glb'][variant];
        if (!add(modes.find(m => m.modelName === preferred && m.mode.entryLane === 'top' && m.mode.ability === 'curve'
            && m.mode.inputTravelDir === direction && m.mode.outputDir === output))) return null;
        direction = output;
        if (straightAfter.includes(i) && !add(modes.find(m => m.modelName === (variant === 2 ? '2.glb' : '4.glb')
            && m.mode.entryLane === 'top' && m.mode.inputTravelDir === direction && m.mode.outputDir === direction))) return null;
    }
    const minCol = Math.min(...entities.map(e => e.col)), minRow = Math.min(...entities.map(e => e.row)), maxCol = Math.max(...entities.map(e => e.col)), maxRow = Math.max(...entities.map(e => e.row));
    if (maxCol - minCol > 6 || maxRow - minRow > 6) return null;
    const dx = 2 - minCol, dz = 2 - minRow;
    return { entities: entities.map(e => ({ ...e, col: e.col + dx, row: e.row + dz })),
        walk: walk.map(n => placed({ ...n.placement, col: n.placement.col + dx, row: n.placement.row + dz }, n.mode)) };
}
function assemble(state, family, modes, evidence, basinEvidence, root, terminalType) {
    const last = state.walk.at(-1), dir = last.mode.outputDir;
    const endMode = modes.find(o => o.modelName === 'MK.glb' && o.mode.inputTravelDir === dir);
    const end = { instanceId: 'mk', modelName: 'MK.glb', col: last.placement.col + directions[dir][0], row: last.placement.row + directions[dir][1],
        layer: terminalType === 'contact' ? last.placement.layer : 0, rotation: endMode.rotation };
    if (end.col < 0 || end.row < 0 || end.col >= 11 || end.row >= 11 || state.entities.some(e => e.col === end.col && e.row === end.row)) return null;
    const functional = [...state.entities, end]; if (functional.length < 6 || functional.length > 16) return null;
    const entities = [...functional, ...functional.filter(e => e.layer === 1).map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
    const graph = buildNonuniformPhysicalGraph({ entities, workspace: { cols: 11, rows: 11, layers: 2 }, inventory: family.inventory }, evidence);
    const walk = state.walk.map(n => n.channelId), endNode = graph.nodes.find(n => n.instanceId === 'mk' && n.modeId === endMode.mode.id);
    validateChannelWalk(graph, walk, { requireMK: false });
    if (terminalType === 'contact' && !measuredPortConnection(state.walk.at(-1), endNode).ok) return null;
    if (terminalType === 'passive-flight' && last.output.y <= endNode.input.y) return null;
    const body = { graph, walk, endChannelId: endNode.channelId, terminalTransfer: { type: terminalType },
        ...(terminalType === 'passive-flight' ? { proposedFlight: { from: walk.at(-1), to: endNode.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null } } : {}),
        taskId: family.taskId, taskFamilyId: family.taskFamilyId, routeFamilyId: family.routeFamilyId, routeLineageId: family.routeLineageId,
        structuralRoot: family.canonicalTurnWord, generationPurpose: 'geometry-preflight-only-no-physics', trainingEligible: false, formalTrainingEligible: false };
    const candidate = { version: FAMILY_PREFLIGHT_VERSION, candidateId: 'p23-' + sha256Hex(JSON.stringify(body)).slice(0, 20), ...body };
    if (/^[LR]{6}$/.test(family.canonicalTurnWord) && deriveUpperTurnFamily(candidate) !== family.canonicalTurnWord) throw Error('P23-false-family-root');
    const release = auditPhysicalRelease(candidate, root);
    if (release.status !== 'reference-clearance-compatible') return { pendingRelease: true, candidate, release };
    const observer = createGeneralObserverContract(candidate, basinEvidence);
    return { candidate, release, geometryAudit: { status: 'static-preflight-passed', functionalEntities: functional.length,
        supportEntities: entities.length - functional.length, channelVisitsIncludingMK: walk.length + 1,
        plannedReusedEntities: observer.plannedReusedEntities, terminalTransfer: terminalType,
        plannedStaticFunctionalBaseLayers: [...new Set(state.walk.map(n => n.placement.layer))].sort(),
        withinEntityHeightChangeVisits: state.walk.filter(n => Math.abs(n.input.y - n.output.y) > 1e-7).length,
        actualVisitedBaseLayers: null, physicsVerified: false, captured: null }, runStatus: 'not-run', captureLabel: null, labelMask: false };
}
function closeLower(rootState, family, modes, evidence, basinEvidence, root, maxExpanded) {
    const last = rootState.walk.at(-1), option = modes.find(o => o.modelName === '11.glb' && o.mode.inputTravelDir === last.mode.outputDir && o.mode.ability === 'drop');
    const drop = nextPlacement(last, option, 'e' + rootState.entities.length);
    if (!drop || rootState.entities.some(e => cell(e) === cell(drop.entity)) || drop.entity.col < 0 || drop.entity.col >= 11 || drop.entity.row < 0 || drop.entity.row >= 11) return { rows: [], expanded: 0, reason: 'drop-placement-rejected' };
    let beam = [{ entities: [...rootState.entities, drop.entity], walk: [...rootState.walk, drop.node], used: new Set([...rootState.walk, drop.node].map(n => n.physicalChannelId)), reused: [] }];
    const lower = modes.filter(o => ['middle', 'lower-high', 'lower-low'].includes(o.mode.entryLane)), rows = [], covered = new Set(); let expanded = 0;
    for (let depth = 0; depth < 10 && beam.length && expanded < maxExpanded; depth++) {
        const children = [];
        for (const state of beam) {
            if (expanded >= maxExpanded) break; expanded++;
            if (state.reused.length && !covered.has(Math.min(2, state.reused.length))) {
                const row = assemble(state, family, modes, evidence, basinEvidence, root, 'passive-flight');
                if (row && !row.pendingRelease) { rows.push(row); covered.add(Math.min(2, state.reused.length)); if (covered.size === 2) return { rows, expanded, reason: 'one-and-multiple-reuse-static-found' }; }
            }
            if (state.entities.length >= 15 || state.walk.length >= 31) continue;
            for (const nextMode of lower) {
                const next = nextPlacement(state.walk.at(-1), nextMode, 'e' + state.entities.length); if (!next) continue;
                const e = next.entity; if (e.col < 0 || e.row < 0 || e.col >= 11 || e.row >= 11 || e.layer !== 1) continue;
                const existing = state.entities.find(v => cell(v) === cell(e));
                if (existing && (existing.modelName !== e.modelName || Math.abs(Math.sin(existing.rotation - e.rotation)) > 1e-7 || Math.cos(existing.rotation - e.rotation) < 0)) continue;
                const node = existing ? placed(existing, nextMode.mode) : next.node;
                if (state.used.has(node.physicalChannelId) || !measuredPortConnection(state.walk.at(-1), node).ok) continue;
                const entities = existing ? state.entities : [...state.entities, e], usage = entities.filter(v => v.modelName === e.modelName).length;
                if (usage > family.inventory[e.modelName]) continue;
                const reused = existing ? [...new Set([...state.reused, existing.instanceId])] : state.reused;
                children.push({ entities, walk: [...state.walk, node], used: new Set([...state.used, node.physicalChannelId]), reused });
            }
        }
        const seen = new Set();
        // Geometry-only bounded exploration, no learned score or new physical labels.
        beam = children.sort((a, b) => b.reused.length - a.reused.length || nearest(a) - nearest(b)
            || cmp(a.walk.map(n => n.channelId).join('|'), b.walk.map(n => n.channelId).join('|')))
            .filter(s => { const key = s.walk.map(n => n.channelId).join('|'); if (seen.has(key)) return false; seen.add(key); return true; }).slice(0, 64);
    }
    return { rows, expanded, reason: expanded >= maxExpanded ? 'geometry-budget-reached' : 'bounded-lower-search-exhausted' };
}
function nearest(state) { const p = state.walk.at(-1).placement; return Math.min(...state.entities.slice(0, -1).map(e => Math.abs(e.col - p.col) + Math.abs(e.row - p.row))); }

export function generateMultilayerFamilyPreflight({ evidence, basinEvidence, root, maxFamilies = 12, maxLowerExpanded = 800 } = {}) {
    if (!Number.isInteger(maxFamilies) || maxFamilies < 1 || maxFamilies > 12 || !Number.isInteger(maxLowerExpanded) || maxLowerExpanded < 1 || maxLowerExpanded > 800) throw Error('P23-preflight-cap');
    const modes = pool(evidence), roots = [...new Set(Array.from({ length: 64 }, (_, i) => canonicalTurnFamily(i.toString(2).padStart(6, '0').replaceAll('0', 'L').replaceAll('1', 'R'))))].sort(cmp);
    const candidates = [], families = [], log = [], globalIds = new Set(); let totalExpanded = 0;
    for (const [rootIndex, word] of roots.entries()) {
        if (families.length >= maxFamilies) break;
        const id = 'p23-family-' + sha256Hex(word).slice(0, 16), stock = inventory(rootIndex), input = { workspace: { cols: 11, rows: 11, layers: 2 }, inventory: stock, release: 'audited-4-upper-east-baseline' };
        const taskFamilyId = 'p23-task-family-' + sha256Hex(JSON.stringify(input)).slice(0, 16), family = { familyId: id, canonicalTurnWord: word, inventory: stock,
            taskId: taskFamilyId + '-development', taskFamilyId, routeFamilyId: id, routeLineageId: id + '-six-turn-grammar-root', variantCount: 0, lowerExpanded: 0 };
        let selectedStraight = null;
        for (const straightAfter of [[1, 3], [0, 2], [2, 4], [0, 4], [1, 4], [0, 3]]) {
            const state = topRecipe(word, straightAfter, 0, modes); if (!state) { log.push({ word, straightAfter, status: 'top-cell-self-overlap-or-span-rejected' }); continue; }
            const row = assemble(state, family, modes, evidence, basinEvidence, root, 'contact');
            if (row && !row.pendingRelease) { selectedStraight = straightAfter; break; }
            log.push({ word, straightAfter, status: row?.pendingRelease ? 'pending-release-evidence' : 'terminal-placement-rejected' });
        }
        if (!selectedStraight) { log.push({ word, status: 'no-valid-six-turn-root-in-fixed-recipe-budget' }); continue; }
        for (let variant = 0; variant < 4; variant++) {
            const state = topRecipe(word, selectedStraight, variant, modes); if (!state) throw Error('P23-internal-shape-variant-mismatch');
            const row = assemble(state, family, modes, evidence, basinEvidence, root, 'contact');
            if (row && !row.pendingRelease) add(row); else log.push({ word, variant, status: 'variant-preflight-pending' });
            const closed = closeLower(state, family, modes, evidence, basinEvidence, root, maxLowerExpanded);
            family.lowerExpanded += closed.expanded; totalExpanded += closed.expanded;
            for (const row of closed.rows) add(row);
            log.push({ word, variant, status: closed.reason, lowerExpanded: closed.expanded, reuseCandidates: closed.rows.length });
        }
        family.variantCount = candidates.filter(c => c.candidate.routeFamilyId === id).length; family.straightAfter = selectedStraight; families.push(family);
    }
    function add(row) { if (!globalIds.has(row.candidate.candidateId)) { globalIds.add(row.candidate.candidateId); candidates.push(row); } }
    const strata = { noReuse: 0, oneReusedEntity: 0, multipleReusedEntities: 0 };
    for (const r of candidates) { const count = r.geometryAudit.plannedReusedEntities.length; strata[count === 0 ? 'noReuse' : count === 1 ? 'oneReusedEntity' : 'multipleReusedEntities']++; }
    return { version: FAMILY_PREFLIGHT_VERSION, families, candidates, log, totalLowerExpanded: totalExpanded, strata,
        structuralFamilyCount: families.length, actualPhysicalCoverageKnown: false, newPhysicalRuns: 0, gnnInvoked: false,
        readyFor120PhysicalBatch: false, formalTrainingEligible: false };
}

export function createStraightContactControl({ evidence, basinEvidence, root }) {
    const modes = pool(evidence), start = modes.find(o => o.modelName === '4.glb' && o.mode.entryLane === 'top' && o.mode.inputTravelDir === 0 && o.mode.outputDir === 0);
    const entities = Array.from({ length: 5 }, (_, i) => ({ instanceId: 'e' + i, modelName: '4.glb', col: 2 + i, row: 2, layer: 1, rotation: start.rotation }));
    const family = { canonicalTurnWord: 'straight-six-entity-interface-control-not-a-new-six-turn-family', inventory: inventory(0),
        taskId: 'p23-straight-contact-control', taskFamilyId: 'p23-interface-control-family', routeFamilyId: 'p23-interface-control-family', routeLineageId: 'p23-interface-control-family' };
    const result = assemble({ entities, walk: entities.map(e => placed(e, start.mode)) }, family, modes, evidence, basinEvidence, root, 'contact');
    if (!result || result.pendingRelease) throw Error('P23-straight-control-preflight-failed'); return result;
}
