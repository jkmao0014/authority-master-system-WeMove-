import { buildMeasuredPhysicalGraph,measuredPortConnection } from './MeasuredPhysicalChannels.js';
import { sha256Hex } from './FreeDurationDataset.js';

export const NONUNIFORM_GEOMETRY_VERSION='physical-nonuniform-lower-ports-p5-v1';
export const NONUNIFORM_ASSET_HASHES=Object.freeze({
    '7.glb':'79d253b364b4bc675ea74993b62ee857008409a9ec243a4a92f39824af7a11ce',
    '8.glb':'76aedabbdec24289d74817884aa4ee3f1a1d5ff5eff952bc28c2f387ca4bc2b3',
    '9.glb':'39fecf7d213fa072a33c6efcb6ffc5e327086a8827f748a8eac83b092d20582b',
    '10.glb':'7a10d79d762990d2ef7daff72b01191ed35b56a0554ac9be3291c2ce93b447d6'
});
export const NONUNIFORM_PROOF_HASHES=Object.freeze({
    '7.glb':'3fa0459650cc71afc01a04d1b13084a3e80b030b1cd98ccf24ec901a63f14fae',
    '8.glb':'5d76c2233984f925cb85441516a8f00f479a54259d7bc658ebb398fe132f1e3f',
    '9.glb':'291308e4f676f1c1bda343271fe9e00d06fd2a6f1ca35a88c91f935a0635e6e5',
    '10.glb':'0ee9ccb4a6462f694062e0afc7cee11cbecb7c2720e6f5e9ad8d4ac84d24eaea'
});
export function verifyNonuniformEvidence(evidence){
    const {proofSHA256,...body}=evidence;
    if(proofSHA256!==sha256Hex(JSON.stringify(body)))throw Error('nonuniform-evidence-hash-mismatch');
    if(proofSHA256!==NONUNIFORM_PROOF_HASHES[evidence.modelName])throw Error('unregistered-clearance-proof-requires-new-version');
    if(evidence.version!=='nonuniform-lower-channel-clearance-p5-v1'||evidence.assetSHA256!==NONUNIFORM_ASSET_HASHES[evidence.modelName])throw Error('untrusted-nonuniform-evidence');
    const {proofSHA256:boundaryHash,...boundaryBody}=evidence.boundary;
    if(boundaryHash!==sha256Hex(JSON.stringify(boundaryBody))||evidence.boundary.assetSHA256!==evidence.assetSHA256)throw Error('invalid-boundary-proof');
    if(evidence.geometryStatus!=='verified-static-clearance'||evidence.corridor.passed!==true
        ||Math.abs(evidence.corridor.radius-7.92)>1e-8||!Number.isFinite(evidence.corridor.lowerBound)||evidence.corridor.lowerBound<=7.92+1e-5
        ||evidence.negativeControls.oversizedBallPassed!==false||evidence.openings.length!==2)throw Error('unproved-interior-clearance');
    if(JSON.stringify(evidence.openings)!==JSON.stringify(evidence.boundary.openings))throw Error('inconsistent-boundary-ports');
    if(evidence.openings.some(o=>!Number.isFinite(o.referenceFloorCells)||!Number.isFinite(o.radius)||o.residual>1e-3||o.points.length<12)
        ||Math.abs(Math.abs(evidence.openings[0].referenceFloorCells-evidence.openings[1].referenceFloorCells)-.25)>1e-5)throw Error('invalid-nonuniform-port-heights');
    const samples=evidence.corridor.samples,segments=evidence.corridor.segments;
    if(samples.length!==81||segments.length!==80||samples.some(p=>![p.x,p.y,p.z,p.clearance].every(Number.isFinite)))throw Error('invalid-clearance-witness');
    for(let i=0;i<segments.length;i++){
        const a=samples[i],b=samples[i+1],length=Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z),bound=Math.min(a.clearance,b.clearance)-length/2;
        if(Math.abs(segments[i].length-length)>1e-8||Math.abs(segments[i].lowerBound-bound)>1e-8||bound<=7.92+1e-5)throw Error('invalid-continuous-clearance-bound');
    }
    if(Math.abs(Math.min(...segments.map(s=>s.lowerBound))-evidence.corridor.lowerBound)>1e-8)throw Error('inconsistent-clearance-bound');
    return true;
}
const rotate=(p,a)=>({x:Math.cos(a)*p.x+Math.sin(a)*p.z,y:p.y,z:-Math.sin(a)*p.x+Math.cos(a)*p.z});
const face=p=>Math.abs(p.x)>Math.abs(p.z)?(p.x>0?0:2):(p.z>0?1:3);
function localPort(opening){return{x:(opening.face%2===0?opening.plane:opening.centerCross)/48,
    y:opening.referenceFloorCells,z:(opening.face%2===1?opening.plane:opening.centerCross)/48};}
export function nonuniformChannelModes(rotation,evidence){
    verifyNonuniformEvidence(evidence);
    if(!Number.isFinite(rotation)||Math.abs(rotation/(Math.PI/2)-Math.round(rotation/(Math.PI/2)))>1e-6)throw Error('illegal-rotation');
    return[false,true].map(reverse=>{
        const openings=reverse?[...evidence.openings].reverse():evidence.openings,input=rotate(localPort(openings[0]),rotation),output=rotate(localPort(openings[1]),rotation);
        const inputOpening=face(input),outputDir=face(output),high=output.y<input.y;
        return{id:`${evidence.modelName}:nonuniform:${Math.round(rotation/(Math.PI/2))}:${inputOpening}-${outputDir}`,
            modelName:evidence.modelName,ability:'curve',transferType:'contact',rotation,entryLane:high?'lower-high':'lower-low',exitLane:high?'lower-low':'lower-high',
            inputTravelDir:(inputOpening+2)%4,inputOpening,outputDir,terminal:false,layerDelta:0,
            heightDeltaCells:output.y-input.y,traversal:high?'descending':'ascending',
            geometryStatus:'verified',geometryCalibrationVersion:NONUNIFORM_GEOMETRY_VERSION,geometryEvidenceSHA256:evidence.proofSHA256,
            dynamicsStatus:'requires-rapier-no-velocity-guidance',geometryPorts:{input:{point:input,opening:inputOpening},output:{point:output,opening:outputDir}}};
    });
}
export function buildNonuniformPhysicalGraph(input,{fourEvidence,curveEvidence}={}){
    const graph=buildMeasuredPhysicalGraph(input,fourEvidence),affected=n=>NONUNIFORM_ASSET_HASHES[n.modelName]&&n.mode.entryLane==='middle';
    const removed=graph.nodes.filter(affected);graph.nodes=graph.nodes.filter(n=>!affected(n));
    graph.membershipEdges=graph.membershipEdges.filter(e=>!removed.some(n=>n.channelId===e.to));const pendingChannels=[];
    for(const entity of graph.entities.filter(e=>NONUNIFORM_ASSET_HASHES[e.modelName])){
        const evidence=curveEvidence?.[entity.modelName];
        if(!evidence){pendingChannels.push({instanceId:entity.instanceId,reason:'missing-interior-clearance-evidence'});continue;}
        if(evidence.modelName!==entity.modelName)throw Error('channel-evidence-model-mismatch');
        for(const mode of nonuniformChannelModes(entity.rotation||0,evidence)){
            const ports=mode.geometryPorts,world=p=>({x:entity.col+.5+p.x,y:entity.layer+p.y,z:entity.row+.5+p.z});
            const key=p=>[p.x,p.y,p.z].map(n=>Number(n.toFixed(8))).join(','),channelId=`${entity.instanceId}@${mode.id}`;
            graph.nodes.push({channelId,physicalChannelId:`${entity.instanceId}:${[key(ports.input.point),key(ports.output.point)].sort().join('|')}`,
                instanceId:entity.instanceId,modelName:entity.modelName,modeId:mode.id,mode,placement:{...entity,mode,modeId:mode.id},
                input:world(ports.input.point),output:world(ports.output.point),terminal:false});
            graph.membershipEdges.push({from:entity.instanceId,to:channelId,type:'entity-has-channel'});
        }
    }
    graph.edges=[];for(const a of graph.nodes)for(const b of graph.nodes){
        if(a.instanceId===b.instanceId)continue;const geometry=measuredPortConnection(a,b);
        if(geometry.ok)graph.edges.push({from:a.channelId,to:b.channelId,type:'port-contact',geometry});
    }
    return{...graph,version:NONUNIFORM_GEOMETRY_VERSION,geometryVersion:`${graph.geometryVersion}+${NONUNIFORM_GEOMETRY_VERSION}`,
        removedLegacyChannelCount:removed.length,pendingChannels,gnnStatus:'not-trained-for-nonuniform-physical-schema'};
}
