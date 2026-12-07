// New bounded static program generator. Does not call physics, GNN, or read outcomes.
import { posedNode, rotationIndex } from './diverse-channel-registry.mjs';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { MK_BASIN_RULE, validateMkBasinEvidence } from '../../assets/vendor/motion-design/MkBasinCapture.js';
import { DIAGNOSTIC_PHYSICS } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { resourceFingerprint } from './matched-time-data-protocol.mjs';
import { sha, stable } from './platform-simulation.mjs';
export const VERSION = 'platform-progressive-material-programs-v1';
const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]], need = (v, m) => { if (!v) throw Error('progressive-generator: ' + m); };
export function supportLayout(functional, task) {
    const cells = new Map(), counts = {};
    for (const e of functional) {
        if (![e.col, e.row, e.layer].every(Number.isInteger) || e.col < 0 || e.col >= task.workspace.cols || e.row < 0 || e.row >= task.workspace.rows || e.layer < 0 || e.layer >= task.workspace.layers) return null;
        const key = [e.col, e.row, e.layer].join(':'); if (cells.has(key)) return null; cells.set(key, e);
        counts[e.modelName] = (counts[e.modelName] ?? 0) + 1;
    }
    const supports = [];
    for (const e of functional) for (let layer = 0; layer < e.layer; layer++) {
        const key = [e.col, e.row, layer].join(':'); if (cells.has(key)) continue;
        const p = { instanceId: task.workspace.layers === 2 ? 'support-' + e.instanceId : `support-${e.col}-${e.row}-${layer}`, modelName: '1.glb', col: e.col, row: e.row, layer, rotation: 0 };
        supports.push(p); cells.set(key, p);
    }
    counts['1.glb'] = (counts['1.glb'] ?? 0) + supports.length;
    if (Object.entries(counts).some(([m, n]) => n > (task.inventory[m] ?? 0)) || functional.length + supports.length > 100) return null;
    return { supports, entities: [...functional, ...supports], counts };
}
export function adjacentDescent(a, b) {
    const d = dirs[a.mode.outputDir];
    return a.entity.modelName === '11.glb' && a.mode.ability === 'drop' && b.entity.modelName === '4.glb' && b.mode.entryLane === 'top'
        && b.mode.inputTravelDir === a.mode.outputDir && b.mode.outputDir === a.mode.outputDir && a.entity.layer === b.entity.layer + 1
        && b.entity.col === a.entity.col + d[0] && b.entity.row === a.entity.row + d[1]
        && Math.hypot(a.output.x - b.input.x, a.output.z - b.input.z) < 1e-7 && a.output.y > b.input.y
        && !measuredPortConnection({ ...a, placement: a.entity }, { ...b, placement: b.entity }).ok;
}
export function descentRegion(a, b) {
    need(adjacentDescent(a, b), 'unregistered relative descent geometry');
    const d = dirs[a.mode.outputDir], t = [-d[1], d[0]], points = [];
    const length = (b.entity.col + .5 - a.output.x) * d[0] + (b.entity.row + .5 - a.output.z) * d[1] + .75;
    for (const along of [-.25, length]) for (const side of [-.5, .5]) points.push([a.output.x + along * d[0] + side * t[0], a.output.z + along * d[1] + side * t[1]]);
    // Exactly the frozen endpoint-derived corridor (including .165-cell reference radius), rigidly rotated/height-translated.
    return { minX: Math.min(...points.map(p => p[0])), maxX: Math.max(...points.map(p => p[0])),
        minZ: Math.min(...points.map(p => p[1])), maxZ: Math.max(...points.map(p => p[1])),
        minY: b.input.y + .165 - .16, maxY: a.output.y + .165 + .16 };
}
export function validateProgressiveTask(task) {
    need(Number.isInteger(task.target) && task.target >= 6 && task.target <= 24, 'target6..24');
    need([2, 3].includes(task.workspace?.layers) && ['cols', 'rows'].every(k => Number.isInteger(task.workspace[k]) && task.workspace[k] >= 2 && task.workspace[k] <= 18), 'workspace');
    need(task.start && ['2.glb', '4.glb'].includes(task.start.modelName) && Number.isInteger(task.start.layer) && task.start.layer === task.descents && task.descents < task.workspace.layers, 'release/layer scope');
    need([0, 1, 2].includes(task.descents) && task.inventory?.['MK.glb'] === 1 && (task.inventory['11.glb'] ?? 0) >= task.descents, 'descent stock');
    need(Object.values(task.inventory).every(n => Number.isInteger(n) && n >= 0 && n <= 100), 'inventory');
    need(Number.isInteger(task.maximumPrograms) && task.maximumPrograms > 0 && Number.isInteger(task.maximumReturned) && task.maximumReturned > 0, 'budgets');
    need(!['physics', 'gravity', 'friction', 'initialSpeed', 'initialSpeedCells', 'restitution'].some(k => Object.hasOwn(task, k)), 'physics override');
    return task;
}
export function buildProgressiveProgram(task, registry, program, material = 'two-rich') {
    validateProgressiveTask(task); need(['two-rich', 'three-rich', 'mixed', 'legacy-mix'].includes(material), 'material family');
    const drops = new Set(program.drops), turns = new Map(program.turns.map(t => [t.index, t.delta]));
    need(drops.size === task.descents && program.drops.every((d, i) => Number.isInteger(d) && d >= 1 && d <= task.target - 3 && (!i || d - program.drops[i - 1] >= 3)), 'drop schedule');
    need(turns.size === program.turns.length && program.turns.length <= 2 && program.turns.every((t, i) => [1, 3].includes(t.delta)
        && t.index >= 2 && t.index < task.target - 1 && !drops.has(t.index) && !drops.has(t.index - 1) && (!i || t.index - program.turns[i - 1].index >= 3)), 'turn schedule');
    const nodes = []; let direction = task.start.direction ?? 0;
    for (let i = 0; i < task.target; i++) {
        const previous = nodes.at(-1), receiver = i > 0 && drops.has(i - 1), terminal = i === task.target - 1, turning = turns.has(i), output = terminal ? null : (direction + (turns.get(i) ?? 0)) % 4;
        const model = i === 0 ? task.start.modelName : terminal ? 'MK.glb' : drops.has(i) ? '11.glb' : receiver ? '4.glb' : turning
            ? ['5.glb', '6.glb', '7.glb', '8.glb'][(program.variant + i) % 4]
            : material === 'two-rich' ? '2.glb' : material === 'three-rich' ? '3.glb'
                : material === 'mixed' ? ['2.glb', '2.glb', '3.glb', '4.glb'][(i + program.variant) % 4]
                    : ['4.glb', '4.glb', '2.glb'][(i + program.variant) % 3];
        const mode = registry.modes.find(m => m.modelName === model && (m.entryLane === 'top' || m.terminal)
            && m.inputTravelDir === direction && (terminal ? m.terminal : m.outputDir === output));
        if (!mode) return { rejection: 'missing-mode' };
        let e;
        if (!i) e = { instanceId: 'e0', modelName: model, col: task.start.col, row: task.start.row, layer: task.start.layer, rotation: mode.rotation };
        else if (receiver) {
            const d = dirs[direction]; e = { instanceId: 'e' + i, modelName: model, col: previous.entity.col + d[0], row: previous.entity.row + d[1], layer: previous.entity.layer - 1, rotation: mode.rotation };
            if (nodes.some(n => n.entity.col === e.col && n.entity.row === e.row)) return { rejection: 'occupied-receiver-column' };
        } else {
            const p = mode.geometryPorts.input.point, c = previous.output.x - .5 - p.x, r = previous.output.z - .5 - p.z, h = previous.output.y - p.y;
            if ([c, r, h].some(x => Math.abs(x - Math.round(x)) > 1e-6)) return { rejection: 'nonintegral-contact' };
            e = { instanceId: 'e' + i, modelName: model, col: Math.round(c), row: Math.round(r), layer: Math.round(h), rotation: mode.rotation };
        }
        const node = posedNode(e, mode);
        if (previous && !(receiver ? adjacentDescent(previous, node) : measuredPortConnection({ ...previous, placement: previous.entity }, { ...node, placement: e }).ok)) return { rejection: 'unverified-contact-or-descent' };
        nodes.push(node); if (!supportLayout(nodes.map(n => n.entity), task)) return { rejection: 'stock-bounds-overlap-support' };
        direction = output;
    }
    if (nodes.at(-1).entity.layer !== 0) return { rejection: 'terminal-not-ground' };
    return { nodes, program, material };
}
export function progressivePrograms(task) {
    validateProgressiveTask(task); const schedules = [];
    if (!task.descents) schedules.push([]);
    if (task.descents === 1) for (let a = 2; a <= task.target - 3; a++) schedules.push([a]);
    if (task.descents === 2) for (let a = 2; a <= task.target - 6; a++) for (let b = a + 3; b <= task.target - 3; b++) schedules.push([a, b]);
    const programs = [];
    for (const drops of schedules) {
        const runLengths = [...drops, task.target - 1].map((x, i, xs) => x - (i ? xs[i - 1] : -1));
        if (task.descents === 2 && Math.max(...runLengths) > 10) continue;
        const allowed = Array.from({ length: task.target - 3 }, (_, i) => i + 2).filter(i => !drops.includes(i) && !drops.includes(i - 1));
        programs.push({ drops, turns: [], variant: task.seed % 4 });
        for (const a of allowed) for (const delta of [1, 3]) programs.push({ drops, turns: [{ index: a, delta }], variant: task.seed % 4 });
        for (const a of allowed) for (const b of allowed.filter(b => b - a >= 3)) for (const d of [1, 3]) for (const e of [1, 3]) programs.push({ drops, turns: [{ index: a, delta: d }, { index: b, delta: e }], variant: task.seed % 4 });
    }
    return programs;
}
export function searchProgressiveRoutes(task, registry, { exhaustive = false, signal } = {}) {
    validateProgressiveTask(task); const proposals = progressivePrograms(task), buckets = new Map();
    for (const p of proposals) {
        const positions = p.drops.map(x => Math.min(2, Math.floor(x / (task.target - 1) * 3))).join('-'), key = [p.turns.length, positions,
            p.turns.map(t => t.delta === 1 ? 'R' : 'L').join(''), p.turns.length ? Math.floor(p.turns[0].index / task.target * 3) : -1].join(':');
        if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push(p);
    }
    const xs = [...buckets].sort(([a], [b]) => sha(task.seed + a).localeCompare(sha(task.seed + b))).map(([, ps]) => ps.sort((a, b) => sha(task.seed + stable(a)).localeCompare(sha(task.seed + stable(b)))));
    const states = [], rejections = {}; let attempted = 0, returnLimitHit = false, budgetExhausted = false;
    outer: for (let round = 0; xs.some(b => b.length > round); round++) for (const bucket of xs) {
        if (signal?.aborted) throw Error('progressive-generator: cancelled');
        if (attempted >= task.maximumPrograms) { budgetExhausted = true; break outer; }
        const p = bucket[round]; if (!p) continue; attempted++;
        const result = buildProgressiveProgram(task, registry, p, 'two-rich');
        if (result.nodes) { states.push(result); if (!exhaustive && states.length >= task.maximumReturned) { returnLimitHit = true; break outer; } }
        else rejections[result.rejection] = (rejections[result.rejection] ?? 0) + 1;
    }
    return { states, diagnostics: { version: VERSION, totalDeclaredPrograms: proposals.length, attempted, maximumPrograms: task.maximumPrograms,
        budgetExhausted, returnLimitHit, completed: states.length, rejections, exhaustive: exhaustive && !budgetExhausted,
        scope: 'top registered channels, exact program lengths, <=2 turns, adjacent rotated 11-to4 one-layer flights, no reuse; at most three layers',
        noRouteIsNotProofOfInfeasibility: true, physicsRuns: 0, trainingRuns: 0 } };
}
export function materializeProgressive(state, task, args, profile, { arm = state.material, ancestry = null } = {}) {
    need(state.nodes.length === task.target && state.nodes.at(-1).mode.terminal, 'incomplete program'); validateMkBasinEvidence(args.basinEvidence);
    const layout = supportLayout(state.nodes.map(n => n.entity), task); need(layout, 'illegal layout');
    const graph = buildNonuniformPhysicalGraph({ entities: layout.entities, inventory: task.inventory, workspace: task.workspace }, args.evidence);
    const mapped = state.nodes.map(n => graph.nodes.find(g => g.instanceId === n.entity.instanceId && g.modeId === n.mode.id)); need(mapped.every(Boolean), 'registry graph mapping');
    const visits = state.nodes.map((n, index) => ({ index, instanceId: n.entity.instanceId, physicalChannelId: n.physicalKey,
        modelName: n.entity.modelName, modeId: n.mode.id, input: n.input, output: n.output, baseLayer: n.entity.layer,
        rotation: n.entity.rotation, inputDir: n.mode.inputTravelDir, outputDir: n.mode.terminal ? null : n.mode.outputDir, terminal: !!n.mode.terminal }));
    const terminal = state.nodes.at(-1), last = state.nodes.at(-2), e = terminal.entity, release = last.output, margin = .3;
    const terminalRegion = { minX: Math.min(release.x, terminal.input.x, e.col) - margin, maxX: Math.max(release.x, terminal.input.x, e.col + 1) + margin,
        minZ: Math.min(release.z, terminal.input.z, e.row) - margin, maxZ: Math.max(release.z, terminal.input.z, e.row + 1) + margin,
        minY: e.layer + args.basinEvidence.floorCellHeight + .165 - .16, maxY: Math.max(release.y, terminal.input.y) + .165 + .16 };
    const transitions = state.nodes.slice(0, -1).map((n, i) => {
        const b = state.nodes[i + 1], flight = adjacentDescent(n, b); need(flight || measuredPortConnection({ ...n, placement: n.entity }, { ...b, placement: b.entity }).ok, 'invalid static transition');
        return { fromIndex: i, toIndex: i + 1, type: b.mode.terminal ? 'terminal-contact' : flight ? 'registered-passive-flight' : 'measured-port-contact',
            hardConstraintPassed: flight ? null : true, requireAirborneThenReceiverContact: flight, flightRegion: flight ? descentRegion(n, b) : b.mode.terminal ? terminalRegion : null };
    });
    need(transitions.filter(t => t.requireAirborneThenReceiverContact).length === task.descents, 'wrong descent count');
    const b = profile.ball, first = visits[0], d = dirs[first.inputDir], physics = { ...DIAGNOSTIC_PHYSICS,
        version: 'unified-platform-observation-metadata-v1', gravityCells: profile.gravity_mps2 / .048, initialSpeedCells: b.initial_speed_mps / .048,
        friction: b.friction, restitution: b.restitution, radiusCells: b.radius_m / .048, mass: 7800 * 4 * Math.PI * b.radius_m ** 3 / 3,
        linearDamping: .005, angularDamping: .04, timeStep: 1 / 240, maxTime: 45, stallWait: .5, profileId: profile.id, qualification: profile.qualification };
    const s = { entities: layout.entities, visits, transitions, workspace: task.workspace, inventory: task.inventory,
        initialPosition: { x: first.input.x + .22 * d[0], y: first.baseLayer + 1.1782, z: first.input.z + .22 * d[1] },
        physics, basinEvidence: args.basinEvidence, basinRule: MK_BASIN_RULE, functionalEntityMaximum: 24, noOutcomeDerivedInputs: true };
    const resource = resourceFingerprint({ inventory: task.inventory, workspace: task.workspace, startModel: first.modelName, startMode: first.modeId });
    const candidateId = 'progressive-' + sha(stable({ version: VERSION, s, taskId: task.taskId, arm })).slice(0, 24), family = 'progressive-recipe-' + sha(stable({ taskId: task.taskId, program: state.program })).slice(0, 24);
    const row = { version: VERSION, candidateId, taskId: task.taskId, taskFamilyId: 'progressive-resource-' + resource, routeFamilyId: family,
        routeLineageId: family, structuralRootId: family, ancestry, poolId: 'platform-progressive-development', reservedRole: 'platform-generation-development-unassigned',
        mechanism: task.descents === 2 ? 'two-adjacent-descents-three-layers' : task.descents ? 'registered-drop-to-ground-receiver' : 'contact-only', static: s,
        label: { runStatus: 'not-run', evaluation: null, executionError: null }, formalTrainingEligible: false,
        provenance: { generatorVersion: VERSION, arm, staticSHA256: sha(stable(s)), noOutcomeDerivedInputs: true, physicalExecutionAuthorized: true,
            initialPositionRole: 'legacy-geometric-reference-only; actual release is the unchanged platform endpoint rule', graphFeatures: 'not-tensorized-or-trained' } };
    return { candidateId, row, program: state.program, arm, task, geometryValidated: true, physicsExecuted: false };
}
export function progressiveFeatures(s) {
    const layers = [...new Set(s.visits.map(v => v.baseLayer))].sort((a, b) => a - b), drops = s.transitions.filter(t => t.requireAirborneThenReceiverContact).map(t => t.fromIndex);
    const turns = s.visits.filter(v => !v.terminal && v.inputDir !== v.outputDir);
    return { functionalEntities: s.entities.filter(e => e.modelName !== '1.glb').length, visits: s.visits.length,
        realLayers: layers, supportEntities: s.entities.filter(e => e.modelName === '1.glb').length, turnCount: turns.length,
        turnIndices: turns.map(v => v.index), turnWord: turns.map(v => (v.outputDir - v.inputDir + 4) % 4 === 1 ? 'R' : 'L').join(''),
        descentIndices: drops, descentCount: drops.length,
        longestLayerRun: Math.max(...[...drops, s.visits.length - 1].map((n, i, ns) => n - (i ? ns[i - 1] : -1))),
        modelCounts: Object.fromEntries([...new Set(s.visits.map(v => v.modelName))].sort().map(m => [m, s.entities.filter(e => e.modelName === m).length])) };
}
