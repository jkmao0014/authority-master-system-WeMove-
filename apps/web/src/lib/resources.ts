namespace WUI {
 export function gnnPhysicsSignature(model:any):string {
  return WCode.sha256(WCode.canonical({engine:model.rendered?.nativeEngineSHA256,
   catalog:model.catalogModelHashes,ball:model.rendered?.profile?.ball,
   numerics:model.rendered?.numericalSettings,gravity_mps2:9.81}));
 }
 export function verifiedKitResult(index:any,kit:any,model:any,projectId:string,now=Date.now()):any|null {
  if(!index||!kit||!model||index.version!=='twelve-kit-local-refinement-v1')return null;
  if(!Number.isFinite(Date.parse(index.expiresAt))||Date.parse(index.expiresAt)<=now)return null;
  if(index.physicsSignature!==gnnPhysicsSignature(model)||!Array.isArray(index.kits))return null;
  return index.kits.find((row:any)=>row.kitId===kit.id&&row.kitVersion===kit.version
   &&row.kitSHA256===kit.sha256&&row.projectId===projectId&&row.stepStable===true
   &&Number.isFinite(row.time_s)&&row.time_s>0&&Number.isFinite(row.relativeSpread)
   &&row.relativeSpread<=.05&&row.resourceId&&row.schemeSHA256)||null;
 }
 export function coalescePollingRefresh(load:()=>Promise<void>):(force?:boolean)=>Promise<void> {
  let pending:Promise<void>|null=null;
  let reloadRequested=false;
  return function refresh(force=true):Promise<void> {
   if(pending){
    if(force)reloadRequested=true;
    return pending;
   }
   const run=async()=>{
    do{
     reloadRequested=false;
     await load();
    }while(reloadRequested);
   };
   pending=run().finally(()=>{pending=null});
   return pending;
  };
 }
 export function embedded(path:string):Uint8Array|null {const b=window.WEMOVE_RESOURCES?.[path];if(!b)return null;return Uint8Array.from(atob(b.startsWith('gzip:')?b.slice(5):b),c=>c.charCodeAt(0))}
 export function assetURL(path:string):string {const b=window.WEMOVE_RESOURCES?.[path];return b?'data:'+(path.endsWith('.png')?'image/png':'application/octet-stream')+';base64,'+b:path}
 export async function resourceBytes(path:string):Promise<Uint8Array>{const b=embedded(path);if(b){if(window.WEMOVE_RESOURCES?.[path]?.startsWith('gzip:')){const stream=new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'));return new Uint8Array(await new Response(stream).arrayBuffer())}return b;}const r=await fetch(path);if(!r.ok)throw Error('资源读取失败：'+path);return new Uint8Array(await r.arrayBuffer())}
 export function sourceOrDemo(code:string){return code.slice(2,8)===WSource.DATA.rule_pack_id?WSource.geometry(WSource.decode(code)):WGeo.generate(WCode.decode(code))}
 export function pointsFor(code:string):{index:number;position:WCode.Vec3}[]{if(code.startsWith('ball:'))return [];if(code.startsWith('catalog:'))return WTrack.model(code.slice(8)).ports.map((p,index)=>({index,position:p.position_m}));if(code.slice(2,8)===WSource.DATA.rule_pack_id)return WSource.displayPoints(WSource.decode(code));const spec=WCode.decode(code),d=WCode.RULE.dimensions[spec.body_kind];return WCode.RULE.points.map(p=>({index:p.point_index,position:WGeo.nativeToLocal(p.display_position.map((v,k)=>v*d[k]) as WCode.Vec3)}))}
 const catalogCache=new Map<string,Promise<WGeo.MeshData>>();
 export function catalogMesh(id:string):Promise<WGeo.MeshData>{const cached=catalogCache.get(id);if(cached)return cached;const value=(async()=>{const m=WTrack.model(id),bytes=await resourceBytes(m.mesh_url),a=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4),positions:number[]=[],normals:number[]=[],uv:number[]=[];for(let i=0;i<a.length;i+=6){positions.push(a[i],a[i+1],a[i+2]);normals.push(a[i+3],a[i+4],a[i+5]);uv.push(a[i]/.048+.5,a[i+1]/.048+.5)}return {positions,normals,uv,ports:m.ports.map((p,index)=>({port_id:p.id,point_index:index,face_id:p.id.split(':')[0],position_m:p.position_m,tangent:p.normal,radius_m:p.clearance_m})),bounds:{min:m.dimensions_m.map(v=>-v/2) as WCode.Vec3,max:m.dimensions_m.map(v=>v/2) as WCode.Vec3},volume_m3:0,triangles:positions.length/9,definition_hash:m.sha256,geometry_cache_key:m.mesh_sha256,generator_version:'source-glb@1',output_profile:'source',checks:{source_mesh:'loaded',manufacturability:'not_run',marble_dynamics:'not_run'}}})();catalogCache.set(id,value);value.catch(()=>catalogCache.delete(id));return value}
 const sphereCache=new Map<number,WGeo.MeshData>();
 export function ballMesh(radius:number):WGeo.MeshData {const existing=sphereCache.get(radius);if(existing)return existing;const positions:number[]=[],normals:number[]=[],uv:number[]=[];const point=(a:number,b:number):WCode.Vec3=>[Math.sin(a)*Math.cos(b),Math.sin(a)*Math.sin(b),Math.cos(a)];for(let j=0;j<12;j++)for(let i=0;i<20;i++){const a=point(j*Math.PI/12,i*Math.PI/10),b=point((j+1)*Math.PI/12,i*Math.PI/10),c=point((j+1)*Math.PI/12,(i+1)*Math.PI/10),d=point(j*Math.PI/12,(i+1)*Math.PI/10);for(const p of [a,b,c,a,c,d]){positions.push(...p.map(v=>v*radius));normals.push(...p);uv.push(0,0)}}const m:WGeo.MeshData={positions,normals,uv,ports:[],bounds:{min:[-radius,-radius,-radius],max:[radius,radius,radius]},volume_m3:4/3*Math.PI*radius**3,triangles:positions.length/9,definition_hash:'ball-'+radius,geometry_cache_key:'ball-'+radius,generator_version:'sphere@1',output_profile:'preview',checks:{}};sphereCache.set(radius,m);return m}
 export interface PhysicsFrame {t:number;p:WCode.Vec3;q:WTrack.Q}
 export interface PhysicsResult {schema_version:string;engine:string;execution_mode:string;status:string;reached:boolean;reason:string;elapsed_s:number;trajectory:PhysicsFrame[];touched_instances:string[];required_instances:string[];scheme_hash?:string;[key:string]:unknown}
 type Simulator=(scheme:WTrack.Scheme,meshes:unknown[],endpoints:unknown,progress?:(n:number)=>void)=>Promise<PhysicsResult>;
 let simulationModule:Promise<{simulate:Simulator}>|null=null;
 export async function physicsModule(){if(!simulationModule){const dynamicImport=new Function('url','return import(url)') as (url:string)=>Promise<{simulate:Simulator}>;simulationModule=(async()=>{if(!window.WEMOVE_RESOURCES)return dynamicImport(new URL('vendor/marble-sim.mjs?v=unified-numerics-v1',location.href).href);const rapierURL=URL.createObjectURL(new Blob([await resourceBytes('vendor/rapier.mjs') as BlobPart],{type:'text/javascript'}));const text=new TextDecoder().decode(await resourceBytes('vendor/marble-sim.mjs')).replace("'./rapier.mjs'",JSON.stringify(rapierURL));return dynamicImport(URL.createObjectURL(new Blob([text],{type:'text/javascript'})))})();}return simulationModule}
 export function trackItems(s:WTrack.Scheme):ViewItem[]{return s.instances.map(i=>{const d=s.definitions[i.definition_ref];return {id:i.id,code:d.kind==='catalog'?'catalog:'+d.model_id:d.geometry_code!,position:i.position_m,quaternion:i.quaternion_xyzw,color:colors[i.material||'oak']||colors.oak,hidden:i.hidden}})}
}
