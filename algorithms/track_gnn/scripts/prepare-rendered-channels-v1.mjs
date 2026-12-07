import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {meshQuery,certifyPath,convexHull,gridCorridor} from './lib/rendered-mesh-query-v1.mjs';
const root=process.cwd(),base=resolve(root,'assets/vendor/wemove-rendered/v1'),sha=b=>createHash('sha256').update(b).digest('hex');
const catalog=JSON.parse(readFileSync(resolve(base,'catalog.json'))),manifest=JSON.parse(readFileSync(resolve(base,'manifest.json')));
const mm=p=>p.map(v=>Math.round(v*1e8)/1e5); // m -> mm, remove catalog rounding noise only
function candidates(a,b){
    const out=[{kind:'straight',points:[a,b]}];
    const center=[0,0,(a[2]+b[2])/2];out.push({kind:'center-elbow',points:[a,center,b]});
    if(Math.abs(a[0]*b[1]-a[1]*b[0])>500){
        const c=[a[0]+b[0],a[1]+b[1]],start=Math.atan2(a[1]-c[1],a[0]-c[0]);let delta=Math.atan2(b[1]-c[1],b[0]-c[0])-start;
        while(delta>Math.PI)delta-=2*Math.PI;while(delta<-Math.PI)delta+=2*Math.PI;
        out.push({kind:'quarter-arc',points:Array.from({length:49},(_,i)=>{const t=i/48,angle=start+delta*t;return[c[0]+24*Math.cos(angle),c[1]+24*Math.sin(angle),a[2]+(b[2]-a[2])*t];})});
    }
    return out;
}
const models=[],counts={};let basin;
for(const model of catalog.models){
    const bytes=readFileSync(resolve(base,'apps/web/public',model.mesh_url));if(sha(bytes)!==model.mesh_sha256)throw Error('Mesh changed');
    const query=meshQuery(bytes),ports=model.ports.filter(p=>Math.abs(p.normal[2])<.1&&p.clearance_m>=.0085),channels=[],pending=[];
    if(model.id==='rendered/MK'){
        const hits=query.hits([0,0,40],[0,0,-1]),floor=40-hits[0];if(!Number.isFinite(floor)||floor>=24||floor<=-24)throw Error('MK floor missing');
        const points=[];let area=0;for(const {tri}of query.triangles){const vs=[tri.a,tri.b,tri.c];if(vs.every(p=>Math.abs(p.z-floor)<.01)){points.push(...vs.map(p=>[p.x,-p.y]));area+=tri.getArea();}}
        const boundary=convexHull(points),polygonArea=Math.abs(boundary.reduce((n,p,i)=>{const q=boundary[(i+1)%boundary.length];return n+p[0]*q[1]-p[1]*q[0];},0))/2;
        if(boundary.length<8||Math.abs(polygonArea-area)>Math.max(.01,area*1e-4))throw Error('MK floor is not a verified convex patch');
        basin={version:'rendered-MK-mesh-basin-v1',assetSHA256:model.sha256,meshSHA256:model.mesh_sha256,floorLocalY:floor,floorCellHeight:(floor+24)/48,boundary,area_mm2:area,centerDownRay:true};
        for(const port of ports){const a=mm(port.position_m),path={kind:'terminal-to-measured-basin',points:[a,[0,0,a[2]],[0,0,floor+8.35]]},proof=certifyPath(query,path.points);
            if(proof.passed)channels.push({inputPortId:port.id,outputPortId:null,terminal:true,path,proof});else pending.push({inputPortId:port.id,reason:'basin corridor not certified'});}
    }else for(let i=0;i<ports.length;i++)for(let j=i+1;j<ports.length;j++){
        const a=ports[i],b=ports[j];if(a.component!==b.component)continue;
        // Distinct heights on the same face are not a supported forward channel.
        if(a.normal.reduce((s,v,k)=>s+v*b.normal[k],0)>.5)continue;
        const paths=candidates(mm(a.position_m),mm(b.position_m));let selected;
        for(const path of paths){const proof=certifyPath(query,path.points);if(proof.passed){selected={inputPortId:a.id,outputPortId:b.id,terminal:false,path,proof};break;}}
        if(!selected){const grid=gridCorridor(query,mm(a.position_m),mm(b.position_m),{step:1,maximumPops:100000});if(grid){const proof=certifyPath(query,grid.points);if(proof.passed)selected={inputPortId:a.id,outputPortId:b.id,terminal:false,path:{kind:'mesh-grid-witness',...grid},proof};}}
        if(selected){const oversize=certifyPath(query,selected.path.points,{radius:14});if(oversize.passed)throw Error('Oversized negative control unexpectedly passed');channels.push(selected);}
        else pending.push({inputPortId:a.id,outputPortId:b.id,reason:'bounded primitive/grid clearance search found no witness; not an infeasibility claim'});
    }
    counts[model.id]={certified:channels.length,pending:pending.length};
    if(model.id!=='rendered/1'&&!channels.length)throw Error('No supported channel '+model.id);
    models.push({modelId:model.id,assetSHA256:model.sha256,meshSHA256:model.mesh_sha256,triangleCount:query.triangleCount,channels,pending});
    process.stderr.write(model.id+' '+JSON.stringify(counts[model.id])+'\n');
}
const body={version:'rendered-mesh-channel-evidence-v1',sourceManifestSHA256:sha(readFileSync(resolve(base,'manifest.json'))),radius_mm:8,
    method:'triangle BVH; continuous 1-Lipschitz distance bound; free-space parity; original platform mesh; component restriction',models,basin,
    coverage:'certified horizontal-face primitive/grid channels; unresolved pairs remain pending',physicsRun:false,trainingEligible:false,
    sourcePins:Object.fromEntries(['scripts/prepare-rendered-channels-v1.mjs','scripts/lib/rendered-mesh-query-v1.mjs'].map(f=>[f,sha(readFileSync(resolve(root,f)))]))};
writeFileSync(resolve(base,'channels.json'),JSON.stringify({...body,proofSHA256:sha(JSON.stringify(body))})+'\n');
console.log(JSON.stringify({counts,basin:{floor:basin.floorLocalY,vertices:basin.boundary.length},file:resolve(base,'channels.json')}));
