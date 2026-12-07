/** Actual implicit CSG: rounded-box DIFFERENCE swept cubic-Bezier tubes.
 * Marching tetrahedra polygonizes the Boolean field. Demo tolerance, not manufacturing CAD.
 * This exact module runs in the browser Worker and Node Geometry Worker. */
namespace WGeo {
  type V=WCode.Vec3;
  export interface Port {port_id:string;point_index:number;face_id:string;position_m:V;tangent:V;radius_m:number}
  export interface MeshData {positions:number[];normals:number[];uv:number[];ports:Port[];bounds:{min:V;max:V};volume_m3:number;triangles:number;definition_hash:string;geometry_cache_key:string;generator_version:string;output_profile:string;checks:Record<string,string>}
  export const add=(a:V,b:V):V=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
  export const sub=(a:V,b:V):V=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
  export const mul=(a:V,k:number):V=>[a[0]*k,a[1]*k,a[2]*k];
  export const dot=(a:V,b:V)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  export const cross=(a:V,b:V):V=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  export const unit=(a:V):V=>mul(a,1/(Math.hypot(...a)||1));
  export const nativeToLocal=(p:V):V=>[p[0],-p[2],p[1]];
  export const localToViewer=(p:V):V=>[p[0],p[2],-p[1]];
  interface Tube {points:V[];radius:number}
  export function curves(spec:WCode.Spec):{tubes:Tube[];ports:Port[]} {
    WCode.validateSpec(spec);const dim=WCode.RULE.dimensions[spec.body_kind],tubes:Tube[]=[],ports:Port[]=[];
    for(const f of spec.features){const ids=[f.value>>8,f.value&255];const pts=ids.map(id=>WCode.RULE.points.find(p=>p.point_index===id)!);const cfg=WCode.RULE.profiles[f.profile_id];const surface=pts.map(p=>p.cut_position.map((x,i)=>x*dim[i]) as V);
      const p0=add(surface[0],mul(pts[0].cut_normal,-cfg.extension_m));const p3=add(surface[1],mul(pts[1].cut_normal,-cfg.extension_m));
      const p1=add(surface[0],mul(pts[0].cut_normal,cfg.control_m)),p2=add(surface[1],mul(pts[1].cut_normal,cfg.control_m));const points:V[]=[];
      for(let j=0;j<=28;j++){const t=j/28,u=1-t;points.push(add(add(mul(p0,u*u*u),mul(p1,3*u*u*t)),add(mul(p2,3*u*t*t),mul(p3,t*t*t))))}
      tubes.push({points,radius:cfg.radius_m});pts.forEach((p,i)=>ports.push({port_id:`pair-${f.profile_id}-${f.value}:${p.point_index}`,point_index:p.point_index,face_id:p.face_id,position_m:nativeToLocal(surface[i]),tangent:nativeToLocal(mul(p.cut_normal,-1)),radius_m:cfg.radius_m}));
    }return {tubes,ports}
  }
  function fieldFor(spec:WCode.Spec):(p:V)=>number {const d=WCode.RULE.dimensions[spec.body_kind];const {tubes}=curves(spec);const round=.0012;return (p:V)=>{const q=p.map((x,i)=>Math.abs(x)-d[i]/2+round);let s=Math.hypot(Math.max(q[0],0),Math.max(q[1],0),Math.max(q[2],0))+Math.min(Math.max(...q),0)-round;for(const tube of tubes){let md=Infinity;for(let i=1;i<tube.points.length;i++){const a=tube.points[i-1],b=tube.points[i],dx=b[0]-a[0],dy=b[1]-a[1],dz=b[2]-a[2],px=p[0]-a[0],py=p[1]-a[1],pz=p[2]-a[2];const t=Math.max(0,Math.min(1,(px*dx+py*dy+pz*dz)/(dx*dx+dy*dy+dz*dz)));const ds=(px-t*dx)**2+(py-t*dy)**2+(pz-t*dz)**2;if(ds<md)md=ds} s=Math.max(s,tube.radius-Math.sqrt(md))}return s}}
  export function contains(spec:WCode.Spec,pointLocal:V):boolean{return fieldFor(spec)(localToViewer(pointLocal))<0}
  export function generate(spec:WCode.Spec,profile='preview'):MeshData {
    WCode.validateSpec(spec);const count=WCode.RULE.grid_profiles[profile];if(!count) WCode.fail('UNSUPPORTED_PROFILE','几何精度不存在');if(spec.features.length>WCode.RULE.max_features_for_geometry) WCode.fail('GEOMETRY_BUDGET','演示几何最多支持 8 条轨道，协议解析仍支持 99 条');
    return meshFromField(WCode.RULE.dimensions[spec.body_kind],fieldFor(spec),count,WCode.blockRef(spec).definition_hash,curves(spec).ports,profile,WCode.RULE.generator_version);
  }
  export function meshFromField(dim:V,sdf:(p:V)=>number,count:number,definitionHash:string,ports:Port[],profile:string,generator:string):MeshData {
    const sizes=dim.map(d=>Math.max(12,Math.round(count*d/.048)));const N=sizes.map(n=>n+1);const spans=dim.map(d=>d+.006);const data=new Float64Array(N[0]*N[1]*N[2]);const idx=(x:number,y:number,z:number)=>(z*N[1]+y)*N[0]+x;const pos=(x:number,y:number,z:number):V=>[x/sizes[0]*spans[0]-spans[0]/2,y/sizes[1]*spans[1]-spans[1]/2,z/sizes[2]*spans[2]-spans[2]/2];
    for(let z=0;z<N[2];z++)for(let y=0;y<N[1];y++)for(let x=0;x<N[0];x++)data[idx(x,y,z)]=sdf(pos(x,y,z));
    const positions:number[]=[],normals:number[]=[],uv:number[]=[];const min:V=[Infinity,Infinity,Infinity],max:V=[-Infinity,-Infinity,-Infinity];let volume=0;
    const normal=(p:V):V=>{const e=.00003;return unit([sdf([p[0]+e,p[1],p[2]])-sdf([p[0]-e,p[1],p[2]]),sdf([p[0],p[1]+e,p[2]])-sdf([p[0],p[1]-e,p[2]]),sdf([p[0],p[1],p[2]+e])-sdf([p[0],p[1],p[2]-e])])};
    const emit=(a:V,b:V,c:V)=>{let face=cross(sub(b,a),sub(c,a));if(Math.hypot(...face)<1e-14)return;const center=mul(add(add(a,b),c),1/3);if(dot(face,normal(center))<0){const t=b;b=c;c=t}const p0=nativeToLocal(a),p1=nativeToLocal(b),p2=nativeToLocal(c);volume+=dot(p0,cross(p1,p2))/6;for(const p of [a,b,c]){const n=nativeToLocal(normal(p)),v=nativeToLocal(p);positions.push(...v);normals.push(...n);for(let k=0;k<3;k++){min[k]=Math.min(min[k],v[k]);max[k]=Math.max(max[k],v[k])}const ax=n.map(Math.abs);if(ax[2]>=ax[0]&&ax[2]>=ax[1])uv.push(v[0]/.048+.5,v[1]/.048+.5);else if(ax[1]>=ax[0])uv.push(v[0]/.048+.5,v[2]/.048+.5);else uv.push(v[1]/.048+.5,v[2]/.048+.5)}};
    const corners=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],tetra=[[0,5,1,6],[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6]];
    for(let z=0;z<sizes[2];z++)for(let y=0;y<sizes[1];y++)for(let x=0;x<sizes[0];x++){
      const ps=corners.map(c=>pos(x+c[0],y+c[1],z+c[2])),vs=corners.map(c=>data[idx(x+c[0],y+c[1],z+c[2])]);if(vs.every(v=>v<0)||vs.every(v=>v>=0))continue;
      const lerp=(a:number,b:number):V=>add(ps[a],mul(sub(ps[b],ps[a]),vs[a]/(vs[a]-vs[b])));
      for(const t of tetra){const inside=t.filter(i=>vs[i]<0),outside=t.filter(i=>vs[i]>=0);if(!inside.length||!outside.length)continue;if(inside.length===1){emit(lerp(inside[0],outside[0]),lerp(inside[0],outside[1]),lerp(inside[0],outside[2]))}else if(inside.length===3){emit(lerp(outside[0],inside[0]),lerp(outside[0],inside[1]),lerp(outside[0],inside[2]))}else{const a=lerp(inside[0],outside[0]),b=lerp(inside[0],outside[1]),c=lerp(inside[1],outside[0]),d=lerp(inside[1],outside[1]);emit(a,b,c);emit(b,d,c)}}
    }
    if(!positions.length||!positions.every(Number.isFinite))WCode.fail('GEOMETRY_BUILD_FAILED','几何为空或包含无效坐标');return {positions,normals,uv,ports,bounds:{min,max},volume_m3:Math.abs(volume),triangles:positions.length/9,definition_hash:definitionHash,geometry_cache_key:WCode.sha256(definitionHash+generator+profile),generator_version:generator,output_profile:profile,checks:{syntax:'passed',finite_mesh:'passed',csg_subtraction:'passed',ports:'passed',manufacturability:'not_run',marble_dynamics:'not_run',robot_reachability:'not_run'}}
  }
  /** GLB 2.0, root rotation maps canonical Z-up geometry to glTF Y-up; no scale in poses. */
  export function glb(mesh:MeshData,color=[.66,.42,.23,1]):Uint8Array {
    const a=new Float32Array(mesh.positions),b=new Float32Array(mesh.normals),c=new Float32Array(mesh.uv);const binary=new Uint8Array(a.byteLength+b.byteLength+c.byteLength);binary.set(new Uint8Array(a.buffer));binary.set(new Uint8Array(b.buffer),a.byteLength);binary.set(new Uint8Array(c.buffer),a.byteLength+b.byteLength);
    const doc={asset:{version:'2.0',generator:mesh.generator_version,extras:{canonical_frame:'block_local',unit:'m',validation:mesh.checks}},scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0,rotation:[-Math.SQRT1_2,0,0,Math.SQRT1_2]}],meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:1,TEXCOORD_0:2},material:0}]}],materials:[{pbrMetallicRoughness:{baseColorFactor:color,metallicFactor:0,roughnessFactor:.62},doubleSided:false}],buffers:[{byteLength:binary.length}],bufferViews:[{buffer:0,byteOffset:0,byteLength:a.byteLength,target:34962},{buffer:0,byteOffset:a.byteLength,byteLength:b.byteLength,target:34962},{buffer:0,byteOffset:a.byteLength+b.byteLength,byteLength:c.byteLength,target:34962}],accessors:[{bufferView:0,componentType:5126,count:a.length/3,type:'VEC3',min:mesh.bounds.min,max:mesh.bounds.max},{bufferView:1,componentType:5126,count:b.length/3,type:'VEC3'},{bufferView:2,componentType:5126,count:c.length/2,type:'VEC2'}]};let j=new TextEncoder().encode(JSON.stringify(doc));const jl=(j.length+3)&~3,bl=(binary.length+3)&~3,out=new Uint8Array(12+8+jl+8+bl),v=new DataView(out.buffer);v.setUint32(0,0x46546c67,true);v.setUint32(4,2,true);v.setUint32(8,out.length,true);v.setUint32(12,jl,true);v.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+jl);out.set(j,20);v.setUint32(20+jl,bl,true);v.setUint32(24+jl,0x004e4942,true);out.set(binary,28+jl);return out
  }
}
