'use strict';
const http=require('node:http'),fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const root=path.resolve(__dirname,'../..');const {WCode,WGeo}=require(path.join(root,'packages/compiled/core.cjs'));
const cache=path.resolve(process.env.GEOMETRY_CACHE||path.join(root,'.local-data/geometry'));fs.mkdirSync(cache,{recursive:true});
if(!isMainThread){try{const mesh=WGeo.generate(WCode.decode(workerData.code),workerData.profile);const bytes=WGeo.glb(mesh);const file=path.join(cache,mesh.geometry_cache_key+'.glb');fs.writeFileSync(file+'.tmp',bytes);fs.renameSync(file+'.tmp',file);const {positions,normals,uv,...metadata}=mesh;const manifest={...metadata,sha256:crypto.createHash('sha256').update(bytes).digest('hex'),size_bytes:bytes.length,uv_version:'triplanar@1',canonical_frame:'block_local',unit:'m',source_kind:'procedural_demo',execution_scope:'demo_only',model_url:'/models/'+mesh.geometry_cache_key+'.glb'};fs.writeFileSync(path.join(cache,mesh.geometry_cache_key+'.json'),JSON.stringify(manifest));parentPort.postMessage({ok:true,data:manifest})}catch(e){parentPort.postMessage({ok:false,error:{code:e.code||'GEOMETRY_BUILD_FAILED',message:e.message}})}}
else {
 const pending=new Map();const token=process.env.SERVICE_TOKEN||'';const send=(res,status,data)=>{res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify(data))};
 http.createServer(async(req,res)=>{
  if(req.url==='/health')return send(res,200,{status:'ok',generator:WCode.RULE.generator_version,pending:pending.size,execution_scope:'demo_only'});
  if(token&&req.headers['x-service-token']!==token)return send(res,401,{error:{code:'UNAUTHORIZED'}});
  if(req.method==='GET'&&/^\/models\/[a-f0-9]{64}\.glb$/.test(req.url)){const file=path.join(cache,path.basename(req.url));if(!fs.existsSync(file))return send(res,404,{error:'missing'});res.writeHead(200,{'Content-Type':'model/gltf-binary'});return fs.createReadStream(file).pipe(res)}
  if(req.url!=='/generate'||req.method!=='POST')return send(res,404,{error:'not_found'});
  try {
   let text='';for await(const part of req){text+=part;if(text.length>8192){send(res,413,{error:'too_large'});return}}
   const body=JSON.parse(text),spec=WCode.decode(body.geometry_code),profile=body.output_profile||'standard';if(!WCode.RULE.grid_profiles[profile])throw new WCode.CodeError('UNSUPPORTED_PROFILE','Invalid output profile');const key=WCode.sha256(WCode.blockRef(spec).definition_hash+WCode.RULE.generator_version+profile),manifestFile=path.join(cache,key+'.json');
   if(fs.existsSync(manifestFile)&&fs.existsSync(path.join(cache,key+'.glb')))return send(res,200,{...JSON.parse(fs.readFileSync(manifestFile)),cache_hit:true});
   if(!pending.has(key)){if(pending.size>=2)return send(res,429,{error:'geometry_capacity'});const promise=new Promise((resolve,reject)=>{const worker=new Worker(__filename,{workerData:{code:body.geometry_code,profile},resourceLimits:{maxOldGenerationSizeMb:512}});const timer=setTimeout(()=>{worker.terminate();reject(new Error('Geometry timeout'))},30000);worker.once('message',m=>{clearTimeout(timer);m.ok?resolve(m.data):reject(Object.assign(new Error(m.error.message),{code:m.error.code}));worker.terminate()});worker.once('error',e=>{clearTimeout(timer);reject(e)})}).finally(()=>pending.delete(key));pending.set(key,promise)}
   const result=await pending.get(key);send(res,200,{...result,cache_hit:false});
  }catch(e){send(res,422,{error:{code:e.code||'GEOMETRY_BUILD_FAILED',message:e.message}})}
 }).listen(Number(process.env.GEOMETRY_PORT||8011),process.env.GEOMETRY_HOST||'127.0.0.1',()=>console.log(JSON.stringify({service:'geometry',port:process.env.GEOMETRY_PORT||8011,rule:WCode.RULE.code})));
}
