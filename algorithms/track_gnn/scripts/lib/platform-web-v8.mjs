// New rounds use shared numerical settings; historical v7 rounds keep their engine.
// Historical rounds delegate to v6, retaining their original versioned adapters.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {platformWebApi as legacy} from './platform-web-v7.mjs';
import {loadWebRound} from './platform-web-v3.mjs';
import{numericsDeployment as liveDeployment,liveNumericsRuntime as liveRuntime,NUMERICS_VERSION as COMPLETION_VERSION}from'./rendered-live-numerics-v1.mjs';
import{designLiveRendered,LIVE_MODEL}from'./rendered-live-v1.mjs';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
let designBusy=false,compareBusy=false;
function compare(body,signal){return new Promise((accept,reject)=>{const child=spawn(process.execPath,['scripts/compare-rendered-numerics-v1.mjs'],{cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe']});let text='',errors='',done=false;const finish=e=>{if(done)return;done=true;clearTimeout(timer);signal.removeEventListener('abort',abort);if(e){child.kill();reject(e);}else try{accept(JSON.parse(text));}catch(e){reject(e);}},abort=()=>finish(Error('仿真已取消')),timer=setTimeout(()=>finish(Error('仿真超时，未生成失败标签')),720000);signal.addEventListener('abort',abort,{once:true});child.on('error',finish);child.stdin.on('error',finish);child.stderr.on('data',b=>errors=(errors+b).slice(-4000));child.stdout.on('data',b=>{text+=b;if(text.length>12000000)finish(Error('仿真输出超限'));});child.on('close',code=>finish(code?Error(errors):null));child.stdin.end(JSON.stringify(body));if(signal.aborted)abort();});}
export async function platformWebApi(req,res,url,helpers){
 if(!url.pathname.startsWith('/api/platform-gnn/'))return false;
 if(req.method==='GET'&&url.pathname.endsWith('/model'))return legacy(req,res,url,{...helpers,jsonResponse:(r,status,value)=>{if(status===200){const model=liveDeployment();value={...value,rendered:{...value.rendered,...model,modelsByStage:model.models,models:13,online:true},renderedProfile:model.profile};}helpers.jsonResponse(r,status,value);}});
 if(req.method!=='POST'||!['/design','/scheme','/compare'].some(s=>url.pathname.endsWith(s)))return legacy(req,res,url,helpers);
 try{
  assert(String(req.headers['content-type']??'').startsWith('application/json'),'仅接受JSON请求');assert(!req.headers.origin||req.headers.origin===`http://${req.headers.host}`,'仅接受同源请求');const body=await helpers.readJsonBody(req,16384),action=url.pathname.split('/').at(-1),round=action==='design'?null:loadWebRound(body.searchId),current=action==='design'?body.geometryFamily==='rendered':round.completionVersion===COMPLETION_VERSION;
  if(!current)return legacy(req,res,url,{...helpers,readJsonBody:async()=>body});const abort=new AbortController();res.on('close',()=>{if(!res.writableEnded)abort.abort();});let value;
  if(action==='design'){if(designBusy)throw Error('候选设计正在运行');designBusy=true;try{const{arm='stepwise-paired',...input}=body;assert(['stepwise-paired','stepwise-base'].includes(arm));const rt=await liveRuntime(),result=await designLiveRendered(input,rt,{signal:abort.signal}),searchId=randomUUID(),base=resolve(root,'output/platform-web/v1/designs');mkdirSync(base,{recursive:true});const{trials,crossFrames,...rest}=result,trace=resolve(base,searchId+'-trace.json');writeFileSync(trace,JSON.stringify({searchId,arm,input,geometryFamily:'rendered',modelId:LIVE_MODEL,trials,crossFrames}),{flag:'wx'});value={searchId,arm,geometryFamily:'rendered',...rest,completionVersion:COMPLETION_VERSION};writeFileSync(resolve(base,searchId+'.json'),JSON.stringify({...value,input,traceSHA256:sha(readFileSync(trace))}),{flag:'wx'});}finally{designBusy=false;}}
  else if(action==='scheme'){assert.equal(Object.keys(body).sort().join(','),'candidateId,searchId');const entry=round.entries.find(e=>e.candidateId===body.candidateId);assert(entry,'候选不存在');value=(await liveRuntime()).contextForCandidate(entry.static).scheme;value.description='第二轮逐步GNN搜索＋第三轮候选评分；重力9.81、初速度0.85 m/s；16块库存，求解步长1/3840秒；网格接缝处理已开启，MK盆底接触完成；GNN尚未在新环境重训，真实效果需仿真复核。';}
  else{assert.equal(Object.keys(body).join(','),'searchId');if(compareBusy)throw Error('仿真正在运行');compareBusy=true;try{value=await compare(body,abort.signal);}finally{compareBusy=false;}}
  if(!res.destroyed)helpers.jsonResponse(res,200,value);
 }catch(e){if(!res.destroyed)helpers.jsonResponse(res,400,{error:e.message});}return true;
}
