import { Vector3, Triangle, Ray } from '../../assets/vendor/three/build/three.core.js';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { sha256Hex } from '../../assets/vendor/motion-design/FreeDurationDataset.js';

function triangles(mesh){
    return Array.from({length:mesh.indices.length/3},(_,i)=>new Triangle(...[0,1,2].map(j=>new Vector3().fromArray(mesh.vertices,mesh.indices[i*3+j]*3))));
}
function rayHits(tris,origin,direction,length){
    const ray=new Ray(new Vector3(...origin),new Vector3(...direction)),point=new Vector3(),hits=[];
    for(const t of tris)if(ray.intersectTriangle(t.a,t.b,t.c,false,point)){
        const d=point.distanceTo(ray.origin);if(d<=length&&!hits.some(x=>Math.abs(x-d)<1e-5))hits.push(d);
    }
    return hits.sort((a,b)=>a-b);
}
// Distance to any triangle is 1-Lipschitz. Subtracting half the sample interval
// gives a conservative clearance bound over the ENTIRE centerline, not just samples.
export function certifyStraightCorridor(mesh,{axis='x',centerY=0,cross=0,radius=7.92,step=1}={}){
    if(!['x','z'].includes(axis)||![centerY,cross,radius,step].every(Number.isFinite)||radius<=0||step<=0)throw Error('invalid-clearance-query');
    const tris=triangles(mesh),p=new Vector3(),closest=new Vector3(),samples=[];
    const count=Math.ceil(48/step),interval=48/count;
    for(let i=0;i<=count;i++){
        const travel=-24+i*interval;p.set(axis==='x'?travel:cross,centerY,axis==='z'?travel:cross);
        let minimum=Infinity;
        for(const tri of tris)minimum=Math.min(minimum,p.distanceTo(tri.closestPointToPoint(p,closest)));
        samples.push({travel,clearance:minimum});
    }
    const centerRayHits=rayHits(tris,axis==='x'?[-32,centerY,cross]:[cross,centerY,-32],axis==='x'?[1,0,0]:[0,0,1],64);
    const sampledMinimum=Math.min(...samples.map(s=>s.clearance)),continuousLowerBound=sampledMinimum-interval/2;
    return {axis,centerY,cross,radius,interval,samples,sampledMinimum,continuousLowerBound,
        margin:continuousLowerBound-radius,centerRayHits,passed:centerRayHits.length===0&&continuousLowerBound>radius};
}

function solve3(matrix,vector){
    const a=matrix.map((r,i)=>[...r,vector[i]]);
    for(let col=0;col<3;col++){
        let pivot=col;for(let r=col+1;r<3;r++)if(Math.abs(a[r][col])>Math.abs(a[pivot][col]))pivot=r;
        [a[col],a[pivot]]=[a[pivot],a[col]];
        if(Math.abs(a[col][col])<1e-10)throw Error('degenerate-circle-evidence');
        const divisor=a[col][col];for(let k=col;k<4;k++)a[col][k]/=divisor;
        for(let r=0;r<3;r++)if(r!==col){const scale=a[r][col];for(let k=col;k<4;k++)a[r][k]-=scale*a[col][k];}
    }
    return a.map(r=>r[3]);
}
function fitLowerRing(mesh,xFace){
    const unique=new Map();
    // Fixed inspection band separates the enclosed hole from the open top groove.
    for(let i=0;i<mesh.vertices.length;i+=3){const [x,y,z]=mesh.vertices.slice(i,i+3);
        if(Math.abs(x-xFace)<1e-4&&y>=-10&&y<=10&&Math.abs(z)<=10)unique.set(`${y},${z}`,[y,z]);
    }
    const points=[...unique.values()];if(points.length<12)throw Error('insufficient-opening-ring-evidence');
    const matrix=Array.from({length:3},()=>[0,0,0]),vector=[0,0,0];
    for(const[y,z]of points){const row=[y,z,1],rhs=-(y*y+z*z);for(let i=0;i<3;i++){vector[i]+=row[i]*rhs;for(let j=0;j<3;j++)matrix[i][j]+=row[i]*row[j];}}
    const[a,b,c]=solve3(matrix,vector),centerY=-a/2,centerZ=-b/2,radius=Math.sqrt(centerY**2+centerZ**2-c);
    const maxResidual=Math.max(...points.map(([y,z])=>Math.abs(Math.hypot(y-centerY,z-centerZ)-radius)));
    return{xFace,points,centerY,centerZ,radius,maxResidual,floorCellLocal:centerY+24-radius};
}
export function measureFourLowerGeometry(filename){
    const mesh=loadGlbCollisionMesh(filename),left=fitLowerRing(mesh,-24),right=fitLowerRing(mesh,24);
    const centerY=(left.centerY+right.centerY)/2,cross=(left.centerZ+right.centerZ)/2;
    const corridor=certifyStraightCorridor(mesh,{centerY,cross});
    const controls={solidBand:certifyStraightCorridor(mesh,{centerY:12,cross}),wrongAxis:certifyStraightCorridor(mesh,{axis:'z',centerY,cross:0}),oversizedBall:certifyStraightCorridor(mesh,{centerY,cross,radius:10})};
    const evidence={version:'four-lower-sphere-clearance-v1',modelName:'4.glb',assetSHA256:mesh.sha256,triangleCount:mesh.triangleCount,
        left,right,corridor,controls,
        referenceFloorCells:Number((((left.floorCellLocal+right.floorCellLocal)/2)/48).toFixed(8)),
        geometryStatus:corridor.passed&&left.maxResidual<1e-3&&right.maxResidual<1e-3&&!controls.solidBand.passed&&!controls.wrongAxis.passed&&!controls.oversizedBall.passed?'verified-static-clearance':'pending-evidence',
        dynamicsStatus:'not-validated-by-static-clearance',formalTrainingEligible:false};
    return {...evidence,proofSHA256:sha256Hex(JSON.stringify(evidence))};
}
