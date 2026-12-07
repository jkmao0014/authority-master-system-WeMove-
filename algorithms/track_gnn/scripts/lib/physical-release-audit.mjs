import { Triangle,Vector3,Ray } from '../../assets/vendor/three/build/three.core.js';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { DIRS } from '../../assets/vendor/motion-design/Math.js';
import { UNIFORM_CHANNEL_PHYSICS as physics } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { resolve } from 'node:path';
export function auditPhysicalRelease(candidate,root){
    const first=candidate.graph.nodes.find(n=>n.channelId===candidate.walk[0]),e=first.placement,d=DIRS[first.mode.inputTravelDir],
        mesh=loadGlbCollisionMesh(resolve(root,'assets/models/edited',first.modelName)),s=physics.cellSize;
    const initialPosition={x:first.input.x+d.x*physics.startInsetCells,
        y:e.layer+.5+mesh.bounds.max[1]/s+physics.radiusCells*physics.startRadiusLift,
        z:first.input.z+d.z*physics.startInsetCells};
    const dx=(initialPosition.x-e.col-.5)*s,dz=(initialPosition.z-e.row-.5)*s,
        local=new Vector3(Math.cos(e.rotation)*dx-Math.sin(e.rotation)*dz,mesh.bounds.max[1]+1,Math.sin(e.rotation)*dx+Math.cos(e.rotation)*dz);
    const triangles=Array.from({length:mesh.indices.length/3},(_,i)=>new Triangle(...[0,1,2].map(j=>new Vector3().fromArray(mesh.vertices,mesh.indices[i*3+j]*3))));
    const ray=new Ray(local,new Vector3(0,-1,0)),p=new Vector3(),q=new Vector3(),hits=[];
    triangles.forEach((t,index)=>{if(ray.intersectTriangle(t.a,t.b,t.c,false,p))hits.push({triangleIndex:index,y:p.y});});
    hits.sort((a,b)=>b.y-a.y||a.triangleIndex-b.triangleIndex);
    if(!hits.length)return {candidateId:candidate.candidateId,status:'pending-release-evidence',reason:'no-surface-under-release-XZ',labelMask:false,formalTrainingEligible:false};
    const referenceCenter=new Vector3(local.x,hits[0].y+physics.radiusCells*s,local.z),
        clearance=Math.min(...triangles.map(t=>referenceCenter.distanceTo(t.closestPointToPoint(referenceCenter,q)))),
        initialBottomAboveBounds=(initialPosition.y-e.layer-.5)*s-physics.radiusCells*s-mesh.bounds.max[1],
        minimum=physics.radiusCells*s-.02*s,compatible=clearance>=minimum&&initialBottomAboveBounds>=0;
    return {version:'physical-release-reference-audit-p9-v1',candidateId:candidate.candidateId,modelName:first.modelName,modeId:first.modeId,
        assetSHA256:mesh.sha256,initialPosition,localReleaseXZ:[local.x,local.z],surfaceHit:hits[0],referenceCenter:referenceCenter.toArray(),
        sphereRadiusGLB:physics.radiusCells*s,referenceClearanceGLB:clearance,minimumAllowedClearanceGLB:minimum,
        initialBottomAboveBoundsGLB:initialBottomAboveBounds,status:compatible?'reference-clearance-compatible':'pending-release-evidence',
        reason:compatible?null:'sphere-at-reference-surface-overlaps-groove-beyond-existing-.02-cell-band',
        scope:'Static audit only; does not simulate a vertical drop, change initialization, or guarantee subsequent trajectory.',
        labelMask:false,formalTrainingEligible:false};
}
