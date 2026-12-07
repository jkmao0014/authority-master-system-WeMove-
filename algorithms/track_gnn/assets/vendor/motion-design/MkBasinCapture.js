import { sha256Hex } from './FreeDurationDataset.js';
import { UNIFORM_CHANNEL_PHYSICS as physics } from './PhysicalChannelPlanning.js';
export const MK_BASIN_VERSION='measured-MK-basin-capture-p8-v1';
export const MK_ASSET_SHA256='db1e6cf937b981767e8b350353250348eb921d65544b3a89d431ce960fce464a';
export const MK_BASIN_PROOF_SHA256='c7ed3b793a2aa25eddf92b6923a9d2b45cbf53563a45ea837e01426c17e1177a';
export const MK_BASIN_LABEL='ordered-reuse-MK-basin-contact-within-30s-p8-v1';
// This is a NEW observation/label version, not a change of dynamics or a
// retroactive edit of P1-P7. The .02 floor-contact band is stricter than the
// existing .16 capture-height tolerance and equals the static port height band.
export const MK_BASIN_RULE=Object.freeze({captureRadiusCells:physics.captureRadius,
    captureHeightToleranceCells:physics.captureHeightTolerance,floorContactToleranceCells:.02,
    ballRadiusCells:physics.radiusCells,cellSize:physics.cellSize});
const unsigned=e=>{const {proofSHA256,...value}=e;return value;};
export function validateMkBasinEvidence(e){
    if(!e||e.version!==MK_BASIN_VERSION||e.assetSHA256!==MK_ASSET_SHA256||e.geometryStatus!=='verified-mesh-basin'
        ||e.cellSize!==48||e.ballRadiusCells!==.165||e.proofSHA256!==MK_BASIN_PROOF_SHA256
        ||e.proofSHA256!==sha256Hex(JSON.stringify(unsigned(e))))throw Error('MK-basin-evidence-mismatch');
    if(!Number.isFinite(e.floorLocalY)||!Number.isFinite(e.floorCellHeight)||Math.abs(e.floorCellHeight-(.5+e.floorLocalY/48))>1e-10
        ||!Array.isArray(e.boundary)||e.boundary.length<12||e.boundary.some(p=>p.length!==2||!p.every(Number.isFinite))
        ||!e.controls?.centerDownRayOnFloor||!e.controls?.closedConvexFloor||!e.controls?.wallAdjacentAtEveryBoundary
        ||!e.controls?.sampledLowWallRaysClosed||!e.controls?.areaMatchesTriangles)throw Error('invalid-MK-basin-geometry');
    return true;
}
export function mkWorldToLocal(p,entity){
    if(![p.x,p.y,p.z,entity.col,entity.row,entity.layer,entity.rotation??0].every(Number.isFinite))throw Error('nonfinite-MK-position');
    const angle=entity.rotation??0,dx=(p.x-entity.col-.5)*48,dz=(p.z-entity.row-.5)*48;
    return {x:Math.cos(angle)*dx-Math.sin(angle)*dz,y:(p.y-entity.layer-.5)*48,z:Math.sin(angle)*dx+Math.cos(angle)*dz};
}
export function basinBoundaryClearance(local,e){
    // The measured floor polygon is convex and CCW in local XZ.
    return Math.min(...e.boundary.map((a,i)=>{
        const b=e.boundary[(i+1)%e.boundary.length],dx=b[0]-a[0],dz=b[1]-a[1];
        return (dx*(local.z-a[1])-dz*(local.x-a[0]))/Math.hypot(dx,dz);
    }));
}
export function mkBasinObservation(p,contacts,entity,e,{eligible=false}={}){
    validateMkBasinEvidence(e);
    if(entity.modelName!=='MK.glb'||!Array.isArray(contacts))throw Error('invalid-MK-observation');
    const local=mkWorldToLocal(p,entity),rule=MK_BASIN_RULE;
    const floorGapCells=(local.y-e.floorLocalY)/48-rule.ballRadiusCells,clearanceCells=basinBoundaryClearance(local,e)/48;
    const rawMKContact=contacts.includes(entity.instanceId),withinCaptureRadius=Math.hypot(local.x,local.z)/48<=rule.captureRadiusCells;
    const withinHeightBand=Math.abs(floorGapCells)<=rule.captureHeightToleranceCells;
    const nearMeasuredFloor=Math.abs(floorGapCells)<=rule.floorContactToleranceCells;
    const sphereInsideBasin=clearanceCells>=rule.ballRadiusCells-rule.floorContactToleranceCells;
    const captured=eligible===true&&rawMKContact&&withinCaptureRadius&&withinHeightBand&&nearMeasuredFloor&&sphereInsideBasin;
    return {local,rawMKContact,eligible:eligible===true,withinCaptureRadius,withinHeightBand,nearMeasuredFloor,sphereInsideBasin,
        floorGapCells,boundaryClearanceCells:clearanceCells,captured};
}
