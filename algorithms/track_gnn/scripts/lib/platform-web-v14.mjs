// New full-pose search and observer; old saved rounds retain their versioned adapters.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {platformWebApi as legacy} from './platform-web-v13.mjs';
import {loadWebRound} from './platform-web-v3.mjs';
import {pose3dModel,MODEL_ID} from './rendered-pose3d-model-v8.mjs';
import {validatePose3dInput} from './rendered-pose3d-web-search-v7.mjs';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
let designBusy=false,compareBusy=false;
function worker(script,body,signal,directory,timeout){return new Promise((yes,no)=>{
 const child=spawn(process.execPath,[script],{cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe']});let output='',errors='',done=false;
 const abort=()=>finish(Error('三维GNN操作已取消')),timer=setTimeout(()=>finish(Error('三维搜索或仿真超时，请减小预算；此次不标记失败样本')),timeout);
 function finish(error){if(done)return;done=true;clearTimeout(timer);signal.removeEventListener('abort',abort);if(error){child.kill();no(error);}else try{yes(JSON.parse(output));}catch(e){no(Error('三维GNN输出无效:'+e.message));}}
 signal.addEventListener('abort',abort,{once:true});child.on('error',finish);child.stdin.on('error',finish);child.stderr.on('data',b=>{errors=(errors+b).slice(-5000);if(directory)writeFileSync(resolve(root,directory,'progress.jsonl'),errors);});
 child.stdout.on('data',b=>{output+=b;if(output.length>12000000)finish(Error('三维GNN输出超出限制'));});
 child.on('close',code=>finish(code?Error(errors||'三维GNN计算进程退出'):null));child.stdin.end(JSON.stringify(body));if(signal.aborted)abort();
});}
export async function platformWebApi(req,res,url,helpers,options={}){
 const modelProvider=options.modelProvider??pose3dModel,modelId=options.modelId??MODEL_ID,
  fallback=options.fallback??legacy,designScript=options.designScript??'scripts/run-rendered-pose3d-design-v8.mjs',version=options.version??'v14';
 if(!url.pathname.startsWith('/api/platform-gnn/'))return false;
 if(req.method==='GET'&&url.pathname==='/api/platform-gnn/model')return fallback(req,res,url,{...helpers,jsonResponse:(r,s,v)=>{
  if(s===200)v={...v,rendered:{...v.rendered,...modelProvider(),legacyModelId:v.rendered.modelId},renderedProfile:modelProvider().profile};helpers.jsonResponse(r,s,v);}});
 if(req.method!=='POST'||!['/design','/scheme','/compare'].some(s=>url.pathname.endsWith(s)))return fallback(req,res,url,helpers);
 try{
  assert(String(req.headers['content-type']??'').startsWith('application/json'),'仅接受JSON请求');assert(!req.headers.origin||req.headers.origin===`http://${req.headers.host}`,'仅接受同源请求');
  const body=await helpers.readJsonBody(req,16384),action=url.pathname.split('/').at(-1),round=action==='design'?null:loadWebRound(body.searchId),
   current=action==='design'?body.geometryFamily==='rendered':round.modelId===modelId;
  if(!current)return fallback(req,res,url,{...helpers,readJsonBody:async()=>body});
  const abort=new AbortController();res.on('close',()=>{if(!res.writableEnded)abort.abort();});let value;
  if(action==='design'){
   if(designBusy)throw Error('三维GNN设计正在运行');const{arm='stepwise-paired',...input}=body;assert.equal(arm,options.arm??'stepwise-paired');validatePose3dInput(input);
   designBusy=true;try{const searchId=randomUUID(),directory='output/platform-web/'+version+'/designs/'+searchId;mkdirSync(resolve(root,directory),{recursive:true});
    const result=await worker(designScript,{input,directory},abort.signal,directory,options.designTimeout?.(input)??(input.budget>64?720000:180000));
    value={searchId,arm,...result};const base=resolve(root,'output/platform-web/v1/designs');mkdirSync(base,{recursive:true});
    writeFileSync(resolve(base,searchId+'.json'),JSON.stringify({...value,input,evidenceDirectory:directory,traceSHA256:sha(readFileSync(resolve(root,directory,'search-evidence.json.gz')))}),{flag:'wx'});
   }finally{designBusy=false;}
  }else if(action==='scheme'){
   assert.deepEqual(Object.keys(body).sort(),['candidateId','searchId']);const entry=round.entries.find(e=>e.candidateId===body.candidateId);assert(entry,'候选不存在');value=entry.static.scheme;
  }else{
   assert.deepEqual(Object.keys(body),['searchId']);if(compareBusy)throw Error('三维候选仿真正在运行');compareBusy=true;
   try{value=await worker(options.compareScript??'scripts/run-rendered-pose3d-compare-v8.mjs',body,abort.signal,null,720000);}finally{compareBusy=false;}
  }
  if(!res.destroyed)helpers.jsonResponse(res,200,value);
 }catch(e){if(!res.destroyed)helpers.jsonResponse(res,400,{error:e.message});}return true;
}
