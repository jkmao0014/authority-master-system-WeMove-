import { createStandardModuleCatalog } from './ModuleCatalog.js';
import { evaluatePortContinuity, GLB_GEOMETRY_CALIBRATION_VERSION } from './GeometryCalibration.js';
import { STANDARD_PHYSICS_CONFIG } from '../StandardPhysicsConfig.js';
import { DIRS } from './Math.js';

export const PHYSICAL_CHANNEL_VERSION = 'physical-channel-pilot-v1';
export const CHANNEL_GRAPH_SCHEMA = 'entity-channel-visit-graph-v1';
// A new development context, not a relabeling of any historical experiment.
export const UNIFORM_CHANNEL_PHYSICS = Object.freeze({
    version: 'uniform-friction-gravity-v1', cellSize: 48,
    gravityCells: -1.2, friction: 0.2, restitution: STANDARD_PHYSICS_CONFIG.restitution,
    linearDamping: STANDARD_PHYSICS_CONFIG.linearDamping, angularDamping: STANDARD_PHYSICS_CONFIG.angularDamping,
    radiusCells: 0.165, mass: 0.02, initialSpeedCells: 0.70,
    startInsetCells: 0.22, startRadiusLift: 1.08, startVerticalMode: 'baseline-above-GLB-bounds', timeStep: 1 / 120,
    maxTime: 30, stallWait: 5, speedThreshold: 0.025,
    gateHorizontalTolerance: 0.25, gateHeightTolerance: 0.16,
    captureRadius: 0.3, captureHeightTolerance: 0.16,
    labelVersion: 'channel-gates-effective-motion-v1',
    calibrationStatus: 'development-assumption-not-reality-calibrated'
});

const catalog = createStandardModuleCatalog();
const quarter = angle => Math.abs(angle / (Math.PI / 2) - Math.round(angle / (Math.PI / 2))) < 1e-6;
const sameAngle = (a, b) => Math.abs(Math.atan2(Math.sin(a-b),Math.cos(a-b))) < 1e-6;
const point = (entity, port) => port && ({x: entity.col + 0.5 + port.x, y: entity.layer + port.y, z: entity.row + 0.5 + port.z});
const portKey = port => [port.point.x,port.point.y,port.point.z].map(x=>Number(x.toFixed(8))).join(',');

export function supportedChannelModes(entity) {
    return catalog.modesFor(entity.modelName, mode =>
        mode.geometryStatus === 'verified' && sameAngle(mode.rotation,entity.rotation || 0)
        && mode.geometryPorts?.input?.point
        && (mode.terminal || (mode.transferType === 'contact' && mode.geometryPorts?.output?.point))
        && ['straight','curve','drop','end'].includes(mode.ability));
}

export function buildPhysicalChannelGraph({entities, inventory, workspace = {cols:6,rows:6,layers:2}}) {
    if (![workspace.cols,workspace.rows,workspace.layers].every(n=>Number.isInteger(n)&&n>0)) throw new Error('invalid-workspace');
    if (!Object.values(inventory).every(n=>Number.isInteger(n)&&n>=0)) throw new Error('invalid-inventory');
    if (!entities.length) throw new Error('empty-layout');
    const ids = new Set(), cells = new Set(), usage = {}, nodes = [], membershipEdges = [];
    for (const entity of entities) {
        if (!entity.instanceId || ids.has(entity.instanceId)) throw new Error('duplicate-entity-id');
        ids.add(entity.instanceId);
        if (![entity.col,entity.row,entity.layer].every(Number.isInteger) || entity.col < 0 || entity.col >= workspace.cols
            || entity.row < 0 || entity.row >= workspace.rows || entity.layer < 0 || entity.layer >= workspace.layers) throw new Error('layout-out-of-bounds');
        if (!quarter(Number(entity.rotation || 0))) throw new Error('illegal-rotation');
        const cell = `${entity.col},${entity.row},${entity.layer}`;
        if (cells.has(cell)) throw new Error('entity-overlap');
        cells.add(cell);
        if (!catalog.get(entity.modelName)) throw new Error('unknown-model');
        usage[entity.modelName] = (usage[entity.modelName] || 0) + 1;
        if (usage[entity.modelName] > (inventory[entity.modelName] || 0)) throw new Error('inventory-exceeded');
        if (entity.modelName === '1.glb') continue;
        for (const mode of supportedChannelModes(entity)) {
            const ports = mode.geometryPorts;
            const physicalChannelId = `${entity.instanceId}:${[portKey(ports.input),ports.output ? portKey(ports.output) : 'MK'].sort().join('|')}`;
            const channelId = `${entity.instanceId}@${mode.id}`;
            nodes.push({channelId,physicalChannelId,instanceId:entity.instanceId,modelName:entity.modelName,
                modeId:mode.id,mode,placement:{...entity,mode,modeId:mode.id},
                input:point(entity,ports.input.point),output:point(entity,ports.output?.point),terminal:mode.terminal === true});
            membershipEdges.push({from:entity.instanceId,to:channelId,type:'entity-has-channel'});
        }
    }
    for (const entity of entities) for (let layer=0;layer<entity.layer;layer++)
        if (!cells.has(`${entity.col},${entity.row},${layer}`)) throw new Error('unsupported-placement');
    const edges = [];
    for (const a of nodes) for (const b of nodes) {
        if (!a.output || a.instanceId === b.instanceId) continue;
        const geometry = evaluatePortContinuity(a.placement,b.placement,{mode:'strict',edgeType:b.terminal?'capture':'contact'});
        if (geometry.ok && geometry.hardConstraintPassed) edges.push({from:a.channelId,to:b.channelId,type:'port-contact',geometry});
    }
    return {version:PHYSICAL_CHANNEL_VERSION,schema:CHANNEL_GRAPH_SCHEMA,geometryVersion:GLB_GEOMETRY_CALIBRATION_VERSION,
        entities:structuredClone(entities),nodes,edges,membershipEdges,inventory:{...inventory},inventoryUsage:usage,workspace,
        gnnStatus:'not-trained-for-this-schema',formalTrainingEligible:false};
}

export function validatePhysicalChannelRecord(record,fixture,{candidateId,physicalContextHash}) {
    if(record.candidateId!==candidateId||record.taskId!==fixture.id||record.trialIndex!==0)throw Error('checkpoint-candidate-mismatch');
    if(record.physicalContextHash!==physicalContextHash)throw Error('checkpoint-context-mismatch');
    if(record.formalTrainingEligible!==false)throw Error('formal-training-qualification-forbidden');
    if(record.runStatus==='execution-error'){
        if(record.labelMask!==false||record.captureLabel!==null||record.captured!==null||!record.executionError)throw Error('execution-error-label-contamination');
        return true;
    }
    if(record.runStatus!=='completed'||typeof record.captured!=='boolean'||record.labelMask!==fixture.complete)throw Error('invalid-run-or-label-status');
    if(record.captureLabel!==(fixture.complete?Number(record.captured):null)||!record.labelSource)throw Error('invalid-label-source');
    if(![record.time,record.effectiveMotionTime,record.trajectoryLength,record.score].every(n=>Number.isFinite(n)&&n>=0)
        ||record.effectiveMotionTime>record.time+1e-7)throw Error('invalid-physical-metrics');
    if(!record.trajectory?.length||record.trajectory.some((p,i)=>![p.time,p.x,p.y,p.z,p.speed].every(Number.isFinite)
        ||(i&&p.time<=record.trajectory[i-1].time)))throw Error('invalid-trajectory');
    if(!record.visits?.length||record.visits.some((v,i)=>v.sequenceIndex!==i||v.channelId!==fixture.walk[i]))throw Error('channel-visit-mismatch');
    if(record.captured&&(!fixture.complete||record.visits.length!==fixture.walk.length))throw Error('fabricated-capture');
    return true;
}

export function validateChannelWalk(graph, visits, {requireMK = true} = {}) {
    const used = new Set(), sequence = [];
    for (const id of visits) {
        const node = graph.nodes.find(item=>item.channelId===id);
        if (!node) throw new Error('unknown-channel');
        if (used.has(node.physicalChannelId)) throw new Error('repeated-physical-channel');
        if (sequence.at(-1)?.terminal) throw new Error('visit-after-terminal');
        if (sequence.length && !graph.edges.some(edge=>edge.from===visits[sequence.length-1]&&edge.to===id)) throw new Error('illegal-port-connection');
        used.add(node.physicalChannelId); sequence.push(node);
    }
    if (!sequence.length) throw new Error('empty-walk');
    if (requireMK && !sequence.at(-1).terminal) throw new Error('missing-terminal-MK');
    return {visitCount:sequence.length,uniqueFunctionalEntities:new Set(sequence.map(n=>n.instanceId)).size,
        reusedEntities:[...new Set(sequence.filter((n,i)=>sequence.slice(0,i).some(p=>p.instanceId===n.instanceId)).map(n=>n.instanceId))],
        complete:sequence.at(-1).terminal,sequence};
}

export function enumerateChannelWalks(graph,startChannelId,{maxVisits=24,budget=5000}={}) {
    if (!Number.isInteger(budget)||budget<1||!Number.isInteger(maxVisits)||maxVisits<1) throw new Error('invalid-search-budget');
    const complete = [], deadEnds = []; let expanded = 0;
    const adjacency = new Map(graph.nodes.map(n=>[n.channelId,graph.edges.filter(e=>e.from===n.channelId).map(e=>e.to).sort()]));
    if (!adjacency.has(startChannelId)) throw new Error('unknown-start-channel');
    const dfs = visits => {
        if (expanded >= budget) return;
        expanded++;
        const state = validateChannelWalk(graph,visits,{requireMK:false});
        if (state.complete) { complete.push([...visits]); return; }
        const children = (adjacency.get(visits.at(-1)) || []).filter(id=>!state.sequence.some(n=>n.physicalChannelId===graph.nodes.find(n=>n.channelId===id).physicalChannelId));
        if (!children.length || visits.length>=maxVisits) { deadEnds.push([...visits]); return; }
        for (const id of children) dfs([...visits,id]);
    };
    dfs([startChannelId]);
    return {complete,deadEnds,expanded,budget,budgetExhausted:expanded>=budget,gnnUsed:false};
}

// Shared-boundary crossing is direction- and height-aware, not a brick-center test.
export function crossedChannelExit(previous,current,node,physics=UNIFORM_CHANNEL_PHYSICS) {
    if (!node.output) return false;
    const d=DIRS[node.mode.outputDir],p=node.output;
    const before=(previous.x-p.x)*d.x+(previous.z-p.z)*d.z;
    const after=(current.x-p.x)*d.x+(current.z-p.z)*d.z;
    if (!(before<=1e-8 && after>=0 && after>before)) return false;
    const t=-before/(after-before), at={x:previous.x+(current.x-previous.x)*t,y:previous.y+(current.y-previous.y)*t,z:previous.z+(current.z-previous.z)*t};
    const sideways=Math.abs((at.x-p.x)*d.z-(at.z-p.z)*d.x);
    return sideways<=physics.gateHorizontalTolerance && Math.abs(at.y-p.y-physics.radiusCells)<=physics.gateHeightTolerance;
}

export function auditPhysicalChannelCoverage() {
    const modes=catalog.list().flatMap(m=>m.modes || []);
    const staticModes=modes.filter(m=>m.geometryStatus==='verified'&&m.transferType==='contact'&&m.geometryPorts?.input&&m.geometryPorts?.output);
    const possibleBaseLayerDeltas=new Set();
    for(const a of staticModes)for(const b of staticModes){const delta=a.geometryPorts.output.point.y-b.geometryPorts.input.point.y;if(Math.abs(delta-Math.round(delta))<1e-8)possibleBaseLayerDeltas.add(Math.round(delta));}
    return {geometryVersion:GLB_GEOMETRY_CALIBRATION_VERSION,
        possibleStrictContactBaseLayerDeltas:[...possibleBaseLayerDeltas].sort(),
        fourLowerTunnel:'pending-not-registered-in-frozen-calibration',
        verifiedHeightDrop:staticModes.some(m=>m.geometryPorts.output.point.y<m.geometryPorts.input.point.y),
        verifiedHeightAscent:staticModes.some(m=>m.geometryPorts.output.point.y>m.geometryPorts.input.point.y),
        limitations:['4.glb lower tunnel requires separate GLB evidence; do not invent a mode',
            '11.glb descends inside a base layer, not by one whole brick layer',
            '12.glb flight is excluded from this static-contact pilot',
            'Elevated layouts are not proof of a route traversing multiple base layers',
            'Existing ideal GNN weights cannot score the new channel schema']};
}
