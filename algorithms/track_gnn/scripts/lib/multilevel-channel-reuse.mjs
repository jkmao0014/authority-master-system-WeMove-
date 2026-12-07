// Static search primitives. Entities have fixed poses; visits consume physical channels.
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { MK_BASIN_RULE } from '../../assets/vendor/motion-design/MkBasinCapture.js';
import { DIAGNOSTIC_PHYSICS } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { NONUNIFORM_PROOF_HASHES } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { supportLayout } from './platform-progressive-generation.mjs';
import { posedNode, rotationIndex } from './diverse-channel-registry.mjs';
import { resourceFingerprint } from './matched-time-data-protocol.mjs';
import { sha, stable } from './platform-simulation.mjs';
export const VERSION = 'multilevel-physical-channel-reuse-generator-v1';
export const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const need = (x, m) => { if (!x) throw Error('multilevel-reuse: ' + m); };
export const uniqueEntities = nodes => { const entities = new Map(); for (const n of nodes) if (!entities.has(n.entity.instanceId)) entities.set(n.entity.instanceId, n.entity); return [...entities.values()]; };
export const holeKey = n => n.entity.instanceId + ':' + [n.input, n.output].filter(Boolean)
    .map(p => [p.x, p.y, p.z].map(x => Math.round(x * 1e6) / 1e6).join(',')).sort().join('|');
const rigid = e => [e.instanceId, e.modelName, e.col, e.row, e.layer, rotationIndex(e.rotation)];
export function validateReuseTask(t) {
    need(Number.isInteger(t.target) && t.target >= 6 && t.target <= 32, 'functional target6..32');
    need([2, 3, 4].includes(t.workspace?.layers) && ['cols', 'rows'].every(k => Number.isInteger(t.workspace[k]) && t.workspace[k] >= 2 && t.workspace[k] <= 18), 'workspace');
    need(t.inventory?.['MK.glb'] === 1 && Object.values(t.inventory).every(n => Number.isInteger(n) && n >= 0 && n <= 100), 'inventory');
    need(Number.isInteger(t.maximumVisits) && t.maximumVisits >= t.target && t.maximumVisits <= 40, 'visit budget');
    need(Number.isInteger(t.maximumVisitsPerEntity) && t.maximumVisitsPerEntity >= 1 && t.maximumVisitsPerEntity <= 4, 'per-entity budget');
    need(!['physics', 'gravity', 'gravityCells', 'friction', 'initialSpeed', 'initialSpeedCells', 'restitution', 'maxTime', 'gateHeightTolerance', 'captureRadius', 'linearDamping', 'angularDamping'].some(k => Object.hasOwn(t, k)), 'physics override');
    return t;
}
export const initialReuseState = () => ({ nodes: [], flights: [], operations: [] });
export function registeredReuseFlight(state, b) {
    const a = state.nodes.at(-1); if (!a?.output || b.entity.modelName !== '4.glb' || b.mode.entryLane !== 'top') return null;
    const d = a.mode.outputDir, [dx, dz] = DIRS[d];
    if (b.mode.inputTravelDir !== d || b.mode.outputDir !== d || a.entity.layer !== b.entity.layer + 1
        || b.entity.col !== a.entity.col + dx || b.entity.row !== a.entity.row + dz || a.output.y <= b.input.y
        || Math.hypot(a.output.x - b.input.x, a.output.z - b.input.z) > 1e-7
        || measuredPortConnection({ ...a, placement: a.entity }, { ...b, placement: b.entity }).ok) return null;
    if (a.entity.modelName === '11.glb' && a.mode.ability === 'drop') return 'adjacent-11-to4-one-layer';
    const reusedTop = state.nodes.some(n => n !== a && n.entity.instanceId === a.entity.instanceId && n.mode.entryLane === 'top');
    if (['7.glb', '8.glb'].includes(a.entity.modelName) && a.mode.entryLane === 'lower-high' && a.mode.exitLane === 'lower-low'
        && a.mode.geometryEvidenceSHA256 === NONUNIFORM_PROOF_HASHES[a.entity.modelName] && reusedTop) return 'reused-7-8-lower-to4-one-layer';
    return null;
}
export function reuseFlightRegion(a, b) {
    const d = DIRS[a.mode.outputDir], cross = [-d[1], d[0]], points = [], far = (b.entity.col + .5 - a.output.x) * d[0] + (b.entity.row + .5 - a.output.z) * d[1] + .75;
    for (const along of [-.25, far]) for (const side of [-.5, .5]) points.push([a.output.x + along * d[0] + side * cross[0], a.output.z + along * d[1] + side * cross[1]]);
    // Unchanged original endpoint margins and reference radius. No success-driven enlargement.
    return { minX: Math.min(...points.map(p => p[0])), maxX: Math.max(...points.map(p => p[0])),
        minZ: Math.min(...points.map(p => p[1])), maxZ: Math.max(...points.map(p => p[1])),
        minY: b.input.y + .165 - .16, maxY: a.output.y + .165 + .16 };
}
export function appendReuseVisit(state, b, task, { flight = false } = {}) {
    const old = uniqueEntities(state.nodes), existing = old.find(e => e.instanceId === b.entity.instanceId), a = state.nodes.at(-1);
    const reject = rejection => ({ rejection });
    if (state.nodes.length >= task.maximumVisits) return reject('visit-budget');
    if (existing && stable(rigid(existing)) !== stable(rigid(b.entity))) return reject('entity-pose-mutation');
    if (existing && task.allowReuse === false) return reject('entity-reuse-disabled');
    if (state.nodes.some(n => holeKey(n) === holeKey(b))) return reject('same-physical-channel');
    if (state.nodes.filter(n => n.entity.instanceId === b.entity.instanceId).length >= task.maximumVisitsPerEntity) return reject('per-entity-visit-budget');
    if (a?.entity.instanceId === b.entity.instanceId) return reject('unregistered-internal-transfer');
    if (a?.mode.terminal) return reject('after-terminal');
    const transition = a && flight ? registeredReuseFlight(state, b) : null;
    if (a && (flight ? !transition : !measuredPortConnection({ ...a, placement: a.entity }, { ...b, placement: b.entity }).ok)) return reject(flight ? 'unregistered-flight' : 'port-contact');
    const entities = existing ? old : [...old, b.entity];
    if (entities.length > task.target || !supportLayout(entities, task)) return reject('stock-bounds-overlap-support');
    if (b.mode.terminal && (b.entity.layer !== 0 || entities.length !== task.target)) return reject('terminal-target-or-height');
    return { state: { nodes: [...state.nodes, b], flights: a && flight ? [...state.flights, { fromIndex: state.nodes.length - 1, toIndex: state.nodes.length, interface: transition }] : state.flights,
        operations: [...state.operations, { kind: existing ? 'reuse-existing-channel' : 'place-new-entity', instanceId: b.entity.instanceId, modeId: b.mode.id }] } };
}
export function expandReuseState(state, task, registry, { allowedModels = null } = {}) {
    const a = state.nodes.at(-1); if (!a || a.mode.terminal) return [];
    const out = [], old = uniqueEntities(state.nodes), pool = registry.modes.filter(m => task.inventory[m.modelName] > 0 && (!allowedModels || allowedModels.includes(m.modelName)));
    for (const e of old) for (const m of pool.filter(m => m.modelName === e.modelName && rotationIndex(m.rotation) === rotationIndex(e.rotation))) {
        const n = posedNode(e, m); for (const flight of [false, true]) { const r = appendReuseVisit(state, n, task, { flight }); if (r.state) out.push(r.state); }
    }
    if (old.length >= task.target) return out;
    for (const m of pool.filter(m => m.inputTravelDir === a.mode.outputDir)) {
        const p = m.geometryPorts.input.point, e = { instanceId: 'e' + old.length, modelName: m.modelName,
            col: Math.round(a.output.x - .5 - p.x), row: Math.round(a.output.z - .5 - p.z), layer: Math.round(a.output.y - p.y), rotation: m.rotation };
        const r = appendReuseVisit(state, posedNode(e, m), task); if (r.state) out.push(r.state);
        if (m.modelName === '4.glb' && m.entryLane === 'top') { const d = DIRS[a.mode.outputDir], f = { ...e, col: a.entity.col + d[0], row: a.entity.row + d[1], layer: a.entity.layer - 1 };
            const x = appendReuseVisit(state, posedNode(f, m), task, { flight: true }); if (x.state) out.push(x.state); }
    }
    return out;
}
export function enumerateReuseLayout(entities, start, goal, task, registry, { maximumStates = 100000 } = {}) {
    const options = entities.flatMap(e => registry.modes.filter(m => m.modelName === e.modelName && rotationIndex(m.rotation) === rotationIndex(e.rotation)).map(m => posedNode(e, m)));
    const routes = []; let expanded = 0, truncated = false;
    function dfs(s) { if (expanded++ >= maximumStates) { truncated = true; return; }
        if (holeKey(s.nodes.at(-1)) === goal && uniqueEntities(s.nodes).length === entities.length) { routes.push(s.nodes); return; }
        for (const n of options) { const x = appendReuseVisit(s, n, task); if (x.state) dfs(x.state); if (truncated) return; }
    }
    const first = appendReuseVisit(initialReuseState(), start, task); need(first.state, 'invalid fixed-layout start'); dfs(first.state);
    return { routes, expanded, truncated, completeWithinDeclaredFixedLayout: !truncated };
}
export function reuseFeatures(state) {
    const entities = uniqueEntities(state.nodes), visits = new Map(); for (const n of state.nodes) visits.set(n.entity.instanceId, (visits.get(n.entity.instanceId) ?? 0) + 1);
    return { functionalEntities: entities.length, visits: state.nodes.length, reusedEntities: [...visits].filter(([, n]) => n > 1).length,
        reuseIndices: state.nodes.flatMap((n, i) => state.nodes.slice(0, i).some(a => a.entity.instanceId === n.entity.instanceId) ? [i] : []),
        realLayers: [...new Set(state.nodes.map(n => n.entity.layer))].sort((a, b) => a - b), flightCount: state.flights.length,
        turnCount: state.nodes.filter(n => !n.mode.terminal && n.mode.inputTravelDir !== n.mode.outputDir).length };
}
export function materializeReuseState(state, task, args, profile, recipe) {
    validateReuseTask(task); const f = reuseFeatures(state), entities = uniqueEntities(state.nodes), layout = supportLayout(entities, task);
    need(layout && f.functionalEntities === task.target && f.reusedEntities >= 1 && state.nodes.at(-1).mode.terminal, 'incomplete reusable route');
    const graph = buildNonuniformPhysicalGraph({ entities: layout.entities, inventory: task.inventory, workspace: task.workspace }, args.evidence);
    need(state.nodes.every(n => graph.nodes.some(g => g.instanceId === n.entity.instanceId && g.modeId === n.mode.id)), 'registered graph mapping');
    const visits = state.nodes.map((n, index) => ({ index, instanceId: n.entity.instanceId, physicalChannelId: holeKey(n), modelName: n.entity.modelName, modeId: n.mode.id,
        input: n.input, output: n.output, baseLayer: n.entity.layer, rotation: n.entity.rotation, inputDir: n.mode.inputTravelDir, outputDir: n.mode.terminal ? null : n.mode.outputDir, terminal: Boolean(n.mode.terminal) }));
    const mk = state.nodes.at(-1).entity, last = state.nodes.at(-2), end = state.nodes.at(-1);
    const terminalRegion = { minX: Math.min(last.output.x, end.input.x, mk.col) - .3, maxX: Math.max(last.output.x, end.input.x, mk.col + 1) + .3,
        minZ: Math.min(last.output.z, end.input.z, mk.row) - .3, maxZ: Math.max(last.output.z, end.input.z, mk.row + 1) + .3,
        minY: mk.layer + args.basinEvidence.floorCellHeight + .165 - .16, maxY: Math.max(last.output.y, end.input.y) + .165 + .16 };
    const transitions = state.nodes.slice(0, -1).map((a, i) => { const b = state.nodes[i + 1], flight = state.flights.find(t => t.fromIndex === i);
        return { fromIndex: i, toIndex: i + 1, type: b.mode.terminal ? 'terminal-contact' : flight ? 'registered-passive-flight' : 'measured-port-contact',
            hardConstraintPassed: flight ? null : true, requireAirborneThenReceiverContact: Boolean(flight), flightRegion: flight ? reuseFlightRegion(a, b) : b.mode.terminal ? terminalRegion : null }; });
    const ball = profile.ball, first = visits[0], d = DIRS[first.inputDir];
    const physics = { ...DIAGNOSTIC_PHYSICS, version: 'unified-platform-observation-metadata-v1', gravityCells: profile.gravity_mps2 / .048,
        initialSpeedCells: ball.initial_speed_mps / .048, friction: ball.friction, restitution: ball.restitution, radiusCells: ball.radius_m / .048,
        mass: 7800 * 4 * Math.PI * ball.radius_m ** 3 / 3, linearDamping: .005, angularDamping: .04, timeStep: 1 / 240, maxTime: 45, stallWait: .5, profileId: profile.id };
    const s = { entities: layout.entities, visits, transitions, inventory: task.inventory, workspace: task.workspace,
        initialPosition: { x: first.input.x + .22 * d[0], y: first.baseLayer + 1.1782, z: first.input.z + .22 * d[1] },
        physics, basinEvidence: args.basinEvidence, basinRule: MK_BASIN_RULE, functionalEntityMaximum: 32, noOutcomeDerivedInputs: true };
    const resource = resourceFingerprint({ inventory: task.inventory, workspace: task.workspace, startModel: first.modelName, startMode: first.modeId });
    const candidateId = 'multi-reuse-' + sha(stable({ version: VERSION, static: s })).slice(0, 24), family = 'multi-reuse-motif-' + recipe.motifHash;
    const row = { version: VERSION, candidateId, taskId: task.taskId, taskFamilyId: 'multi-reuse-resource-' + resource,
        routeFamilyId: family, routeLineageId: family, structuralRootId: family, ancestry: null, poolId: 'multilevel-reuse-development',
        reservedRole: 'platform-generation-development-unassigned', mechanism: 'multilevel-top-lower-entity-reuse-and-registered-descents', static: s,
        label: { runStatus: 'not-run', evaluation: null, executionError: null }, formalTrainingEligible: false,
        provenance: { generatorVersion: VERSION, physicalExecutionAuthorized: true, recipe, staticSHA256: sha(stable(s)),
            noOutcomeDerivedInputs: true, initialPositionRole: 'legacy-reference-only; platform endpoint supplies actual release', graphFeatures: 'not-prepared-or-trained' } };
    return { version: VERSION, candidateId, row, task, recipe, operations: state.operations, features: { ...f, supportEntities: layout.supports.length, nativeBodies: layout.entities.length },
        geometryValidated: true, physicsExecuted: false, formalTrainingEligible: false };
}
