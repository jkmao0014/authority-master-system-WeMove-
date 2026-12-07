// Same route serialization, observation windows and physics metadata as the reuse serializer.
import {buildNonuniformPhysicalGraph} from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import {MK_BASIN_RULE,validateMkBasinEvidence} from '../../assets/vendor/motion-design/MkBasinCapture.js';
import {DIAGNOSTIC_PHYSICS} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import {supportLayout} from './platform-progressive-generation.mjs';
import {resourceFingerprint} from './matched-time-data-protocol.mjs';
import {sha,stable} from './platform-simulation.mjs';
import {uniqueEntities,reuseFeatures,holeKey,reuseFlightRegion,DIRS} from './multilevel-channel-reuse.mjs';
import {validateAutomaticCompletion} from './automatic-functional-count-v1.mjs';
const VERSION='automatic-count-materialization-v1';
const need=(value,message)=>{if(!value)throw Error(message);};
export function materializeAutomaticState(state, task, args, profile, recipe) {
    validateMkBasinEvidence(args.basinEvidence); validateAutomaticCompletion(state, task); const f = reuseFeatures(state), entities = uniqueEntities(state.nodes), layout = supportLayout(entities, task);
    need(layout && f.functionalEntities === task.target && state.nodes.at(-1).mode.terminal, 'incomplete reusable route');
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
        physics, basinEvidence: args.basinEvidence, basinRule: MK_BASIN_RULE, functionalEntityMaximum: task.target, noOutcomeDerivedInputs: true };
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
