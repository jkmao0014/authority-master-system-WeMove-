import { buildPhysicalChannelGraph } from './PhysicalChannelPlanning.js';
import { PORT_CONTINUITY_TOLERANCE } from './GeometryCalibration.js';
import { sha256Hex } from './FreeDurationDataset.js';

export const MEASURED_CHANNEL_VERSION='physical-channel-p2-four-lower-v1';
export const FOUR_ASSET_SHA256='6a1e49ffd60f357b1c5c3ff38a56a07e20c6ab66f65496b41faa780c20b63bf4';
export function verifyFourLowerEvidence(evidence){
    const{proofSHA256,...body}=evidence;
    if(proofSHA256!==sha256Hex(JSON.stringify(body)))throw Error('geometry-proof-hash-mismatch');
    if(evidence.assetSHA256!==FOUR_ASSET_SHA256||evidence.geometryStatus!=='verified-static-clearance'
        ||evidence.modelName!=='4.glb'||evidence.version!=='four-lower-sphere-clearance-v1')throw Error('untrusted-geometry-evidence');
    if(!evidence.corridor.passed||!Number.isFinite(evidence.corridor.margin)||evidence.corridor.margin<=0||evidence.corridor.centerRayHits.length
        ||Math.abs(evidence.corridor.radius-7.92)>1e-8||evidence.controls.solidBand.passed||evidence.controls.wrongAxis.passed||evidence.controls.oversizedBall.passed
        ||Math.abs(evidence.referenceFloorCells-14.5/48)>1e-5)throw Error('invalid-channel-clearance');
    return true;
}
function rotate(point,angle){const c=Math.cos(angle),s=Math.sin(angle);return{x:point.x*c+point.z*s,y:point.y,z:-point.x*s+point.z*c};}
const opening=p=>Math.abs(p.x)>Math.abs(p.z)?(p.x>0?0:2):(p.z>0?1:3);
export function measuredFourLowerModes(rotation,evidence){
    verifyFourLowerEvidence(evidence);
    if(!Number.isFinite(rotation)||Math.abs(rotation/(Math.PI/2)-Math.round(rotation/(Math.PI/2)))>1e-6)throw Error('illegal-rotation');
    return[1,-1].map(sign=>{
        const input=rotate({x:-.5*sign,y:evidence.referenceFloorCells,z:0},rotation),output=rotate({x:.5*sign,y:evidence.referenceFloorCells,z:0},rotation);
        const dir=opening(output),inputOpening=opening(input);
        return{id:`4.glb:measured-middle:${dir}:${Math.round(rotation/(Math.PI/2))}`,modelName:'4.glb',ability:'straight',transferType:'contact',rotation,
            entryLane:'middle',exitLane:'middle',inputTravelDir:dir,inputOpening,outputDir:dir,terminal:false,layerDelta:0,
            geometryStatus:'verified',geometryCalibrationVersion:MEASURED_CHANNEL_VERSION,geometryEvidenceSHA256:evidence.proofSHA256,
            geometryPorts:{input:{point:input,opening:inputOpening},output:{point:output,opening:dir}}};
    });
}
export function measuredPortConnection(a,b){
    if(!a.output)return{ok:false,hardConstraintPassed:false,reasons:['missing-exit']};
    if(a.mode.geometryStatus!=='verified'||b.mode.geometryStatus!=='verified')return{ok:false,hardConstraintPassed:false,reasons:['unverified-port']};
    if(![a.output.x,a.output.y,a.output.z,b.input.x,b.input.y,b.input.z].every(Number.isFinite))return{ok:false,hardConstraintPassed:false,reasons:['nonfinite-port']};
    const t=PORT_CONTINUITY_TOLERANCE,distanceCells=Math.hypot(a.output.x-b.input.x,a.output.y-b.input.y,a.output.z-b.input.z);
    const horizontalErrorCells=Math.hypot(a.output.x-b.input.x,a.output.z-b.input.z),heightErrorCells=Math.abs(a.output.y-b.input.y);
    const directionErrorDegrees=(a.mode.outputDir+2)%4===b.mode.geometryPorts.input.opening?0:180;
    const reasons=[];
    if(distanceCells>t.distanceCells)reasons.push('port-distance-exceeds-tolerance');
    if(horizontalErrorCells>t.sharedBoundaryCells)reasons.push('ports-not-on-same-shared-boundary');
    if(heightErrorCells>t.heightCells)reasons.push('track-height-mismatch');
    if(directionErrorDegrees>t.directionDegrees)reasons.push('port-direction-mismatch');
    return{ok:!reasons.length,hardConstraintPassed:!reasons.length,reasons,distanceCells,horizontalErrorCells,heightErrorCells,directionErrorDegrees,tolerance:{...t}};
}
export function buildMeasuredPhysicalGraph(input,evidence){
    verifyFourLowerEvidence(evidence);
    const graph=buildPhysicalChannelGraph(input);
    for(const entity of graph.entities.filter(e=>e.modelName==='4.glb'))for(const mode of measuredFourLowerModes(entity.rotation||0,evidence)){
        const world=p=>({x:entity.col+.5+p.x,y:entity.layer+p.y,z:entity.row+.5+p.z});
        const ports=mode.geometryPorts,channelId=`${entity.instanceId}@${mode.id}`;
        const key=p=>[p.x,p.y,p.z].map(x=>Number(x.toFixed(8))).join(',');
        graph.nodes.push({channelId,physicalChannelId:`${entity.instanceId}:${[key(ports.input.point),key(ports.output.point)].sort().join('|')}`,
            instanceId:entity.instanceId,modelName:entity.modelName,modeId:mode.id,mode,placement:{...entity,mode,modeId:mode.id},
            input:world(ports.input.point),output:world(ports.output.point),terminal:false});
        graph.membershipEdges.push({from:entity.instanceId,to:channelId,type:'entity-has-channel'});
    }
    // All old and new channels obey the identical original numerical tolerances.
    graph.edges=[];
    for(const a of graph.nodes)for(const b of graph.nodes){if(a.instanceId===b.instanceId)continue;const geometry=measuredPortConnection(a,b);
        if(geometry.ok)graph.edges.push({from:a.channelId,to:b.channelId,type:'port-contact',geometry});}
    return{...graph,version:MEASURED_CHANNEL_VERSION,geometryVersion:`${graph.geometryVersion}+${evidence.version}`,evidenceSHA256:evidence.proofSHA256};
}
