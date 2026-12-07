// Triangle distances and ray intersections on the exact platform collision mesh (mm).
import {Vector3,Triangle,Ray,Box3} from '../../assets/vendor/three/build/three.core.js';
export function meshQuery(bytes){
    const f=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4),triangles=[];
    for(let i=0;i<f.length;i+=18){const points=[0,1,2].map(j=>new Vector3(f[i+j*6]*1000,f[i+j*6+1]*1000,f[i+j*6+2]*1000));
        const tri=new Triangle(...points),box=new Box3().setFromPoints(points);triangles.push({tri,box,center:box.getCenter(new Vector3())});}
    function build(rows){const box=new Box3();for(const row of rows)box.union(row.box);if(rows.length<=12)return{box,rows};
        const size=box.getSize(new Vector3()),axis=size.x>=size.y&&size.x>=size.z?'x':size.y>=size.z?'y':'z';
        rows.sort((a,b)=>a.center[axis]-b.center[axis]);const half=rows.length>>1;return{box,left:build(rows.slice(0,half)),right:build(rows.slice(half))};}
    const tree=build([...triangles]),closest=new Vector3(),p=new Vector3();
    function distance(point){p.fromArray(point);let best=Infinity;
        function visit(node){if(node.box.distanceToPoint(p)>=best)return;if(node.rows){for(const row of node.rows)best=Math.min(best,p.distanceTo(row.tri.closestPointToPoint(p,closest)));return;}
            const pair=[node.left,node.right].sort((a,b)=>a.box.distanceToPoint(p)-b.box.distanceToPoint(p));visit(pair[0]);visit(pair[1]);}visit(tree);return best;}
    function hits(origin,direction){const ray=new Ray(new Vector3(...origin),new Vector3(...direction).normalize()),hit=new Vector3(),out=[];
        function visit(node){if(!ray.intersectsBox(node.box))return;if(node.rows){for(const row of node.rows)if(ray.intersectTriangle(row.tri.a,row.tri.b,row.tri.c,false,hit))out.push(hit.distanceTo(ray.origin));return;}visit(node.left);visit(node.right);}visit(tree);
        out.sort((a,b)=>a-b);return out.filter((v,i)=>!i||Math.abs(v-out[i-1])>1e-5);}
    const dirs=[[1,.371,.529],[-.273,1,.413],[.337,-.457,1]];
    const inside=point=>dirs.filter(d=>hits(point,d).length%2===1).length>=2;
    return{triangles,distance,hits,inside,triangleCount:triangles.length};
}
export function certifyPath(query,vertices,{radius=8,step=.4}={}){
    const samples=[];
    for(let i=1;i<vertices.length;i++){const a=vertices[i-1],b=vertices[i],n=Math.max(1,Math.ceil(Math.hypot(...b.map((v,k)=>v-a[k]))/step));
        for(let j=i===1?0:1;j<=n;j++){const p=a.map((v,k)=>v+(b[k]-v)*j/n);samples.push({point:p,clearance:query.distance(p)});}}
    let lowerBound=Infinity;
    for(let i=1;i<samples.length;i++){const a=samples[i-1],b=samples[i];lowerBound=Math.min(lowerBound,Math.min(a.clearance,b.clearance)-Math.hypot(...a.point.map((v,k)=>v-b.point[k]))/2);}
    // A continuous non-intersecting sphere path cannot cross from free space into solid.
    const mid=vertices[Math.floor(vertices.length/2)];
    const free=lowerBound>radius+1e-5&&!query.inside(mid);
    return{passed:free,radius_mm:radius,step_mm:step,continuousLowerBound_mm:lowerBound,samples};
}
export function convexHull(points){
    points=[...new Map(points.map(p=>[p.map(x=>x.toFixed(5)).join(','),p])).values()].sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
    const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
    const half=rows=>{const out=[];for(const p of rows){while(out.length>=2&&cross(out.at(-2),out.at(-1),p)<=1e-7)out.pop();out.push(p);}return out;};
    return [...half(points).slice(0,-1),...half([...points].reverse()).slice(0,-1)];
}
export function gridCorridor(query,start,finish,{step=2,maximumPops=18000}={}){
    const key=p=>p.join(','),snap=p=>p.map(x=>Math.round(x/step)*step),a=snap(start),b=snap(finish),goal=key(b),cache=new Map();
    const distance=p=>{const k=key(p);if(!cache.has(k))cache.set(k,query.distance(p));return cache.get(k);};
    const heuristic=p=>Math.hypot(...p.map((v,i)=>v-b[i]));
    let open=[{p:a,g:0,f:heuristic(a)}],pops=0;const costs=new Map([[key(a),0]]),parents=new Map(),points=new Map([[key(a),a]]);
    const moves=[[step,0,0],[-step,0,0],[0,step,0],[0,-step,0],[0,0,step],[0,0,-step]];
    while(open.length&&pops++<maximumPops){open.sort((a,b)=>a.f-b.f||a.g-b.g);const current=open.shift(),k=key(current.p);if(current.g!==costs.get(k))continue;
        if(k===goal){const path=[];for(let cursor=k;cursor;cursor=parents.get(cursor))path.push(points.get(cursor));path.reverse();return{points:[start,...path,finish],pops};}
        for(const delta of moves){const p=current.p.map((v,i)=>v+delta[i]);if(p.some(v=>v<-24||v>24))continue;
            // Endpoint distance minus half a grid edge certifies the full edge.
            if(Math.min(distance(current.p),distance(p))-step/2<=8.00001)continue;
            const nk=key(p),g=current.g+step;if(g>=(costs.get(nk)??Infinity))continue;
            costs.set(nk,g);parents.set(nk,k);points.set(nk,p);open.push({p,g,f:g+heuristic(p)});
        }
    }
    return null;
}
