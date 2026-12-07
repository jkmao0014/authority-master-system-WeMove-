import {readFileSync,existsSync,mkdirSync,writeFileSync} from 'node:fs';
import {resolve,dirname,sep} from 'node:path';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
import {createUnifiedPlatformSimulation} from './platform-simulation-v2.mjs';
import {staticTrainingInput} from './platform-dataset-labels.mjs';
import {generateOnlineCandidates} from './platform-online-generation-v2.mjs';
import {loadDesignGeometry} from './physical-gnn-design.mjs';
import {stepwiseDeployment,designStepwise,ARMS as STEPWISE_ARMS} from './platform-web-stepwise-v3.mjs';
const read=f=>JSON.parse(readFileSync(f)),base=resolve(root,'output/platform-web/v1');
let index,runtime,designBusy=false,simulationBusy=false;
const getRuntime=()=>runtime??=(createUnifiedPlatformSimulation());
function deployment(){const b=read(resolve(root,'assets/data/platform-web/v1/model.json'));
 for(const list of [...Object.values(b.checkpoints),[b.timeModel]])for(const p of list)if(sha(readFileSync(resolve(root,p.file)))!==p.SHA256)throw Error('模型权重校验失败');
 return {...b,defaultArm:STEPWISE_ARMS[0],arms:[...STEPWISE_ARMS,...b.arms],stepwise:stepwiseDeployment(),assetHashes:read(resolve(root,'assets/vendor/wemove-physics/v2/manifest.json')).modelSources};}
function dataset(){if(!index){index=read(resolve(base,'dataset-index.json'));if(index.rows.length!==2546||index.rows.some(r=>!['fit','internal'].includes(r.role)))throw Error('数据角色或数量不符');}return index;}
function checkedFile(file,hash){const p=resolve(file);if(!p.startsWith(root+sep))throw Error('证据路径越界');const b=readFileSync(p);if(sha(b)!==hash)throw Error('证据哈希不一致');return JSON.parse(b);}
export function recordView(record,label){
 const trace=record.trace;if(!Array.isArray(trace)||!trace.length)throw Error('真实逐步轨迹缺失');
 return {label,environmentHash:record.environmentHash,simulation:record.simulation,observation:record.observation,
  points:trace.map(f=>({time:f.t,x:f.p[0]/.048,y:f.p[2]/.048,z:-f.p[1]/.048,speed:Math.hypot(...f.v)}))};
}
function safeIndex(){return dataset().rows.map(({inputFile,inputSHA256,recordFile,recordSHA256,...r})=>r);}
function sample(id){const row=dataset().rows.find(r=>r.candidateId===id);if(!row)throw Error('样本不存在；本入口只展示拟合与内部开发样本');
 const input=checkedFile(row.inputFile,row.inputSHA256),raw=checkedFile(row.recordFile,row.recordSHA256),record=raw.payload?.record??raw.record??raw;
 if(input.candidateId!==id||record.candidateId!==id||record.environmentHash!==deployment().environmentHash)throw Error('样本或物理环境身份不一致');
 const {inputFile,inputSHA256,recordFile,recordSHA256,...metadata}=row;
 return {metadata,static:input.static,physical:recordView(record,row.label)};}
function worker(script,payload,{signal,timeout=120000}={}){return new Promise((accept,reject)=>{
 const python=resolve(root,'.venv-p98/Scripts/python.exe'),child=spawn(script.endsWith('.py')?python:process.execPath,script.endsWith('.py')?['-X','utf8',script]:[script],
  {cwd:root,windowsHide:true,env:{...process.env,PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
 let text='',errors='',settled=false;const finish=error=>{if(settled)return;settled=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);
  if(error){child.kill();reject(error);return;}try{accept(JSON.parse(text));}catch(e){reject(Error('推理/仿真返回无效：'+e.message));}};
 const abort=()=>finish(Error('操作已取消'));const timer=setTimeout(()=>finish(Error('操作超时，未生成失败标签')),timeout);
 signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted){abort();return;}
 child.stdout.on('data',b=>{text+=b;if(text.length>12000000)finish(Error('输出超限'));});child.stderr.on('data',b=>errors=(errors+b).slice(-5000));
 child.on('error',finish);child.stdin.on('error',finish);child.on('close',code=>finish(code?Error(errors):null));child.stdin.end(JSON.stringify(payload));
});}
function designPath(searchId){if(!/^[a-f0-9-]{36}$/.test(searchId))throw Error('搜索ID无效');return resolve(base,'designs',searchId+'.json');}
export function loadWebRound(searchId){return read(designPath(searchId));}
export function loadWebDesign(searchId,candidateId){const saved=read(designPath(searchId)),entry=saved.entries.find(r=>r.candidateId===candidateId);if(!entry)throw Error('候选不存在');return entry;}
async function design(body,signal){
 const {arm=STEPWISE_ARMS[0],...input}=body,bundle=deployment();if(!bundle.arms.includes(arm))throw Error('模型选项无效');
 if(STEPWISE_ARMS.includes(arm)){
  const rt=await getRuntime(),value=await designStepwise(input,arm,rt,{signal}),searchId=randomUUID(),file=designPath(searchId);
  mkdirSync(dirname(file),{recursive:true});
  const traceFile=resolve(dirname(file),searchId+'-trace.json');
  writeFileSync(traceFile,JSON.stringify({searchId,arm,input,model:bundle.stepwise,environmentHash:rt.environmentHash,trials:value.trials})+'\n',{flag:'wx'});
  const {trials,...result}=value;
  writeFileSync(file,JSON.stringify({searchId,arm,input,...result,traceSHA256:sha(readFileSync(traceFile))})+'\n',{flag:'wx'});
  return {searchId,arm,...result};
 }
 const rt=await getRuntime(),generation=generateOnlineCandidates(input,loadDesignGeometry(root),{signal,profile:rt.profile});if(rt.environmentHash!==bundle.environmentHash)throw Error('引擎与模型物理环境不一致');
 const rows=generation.entries.map(({row})=>{const source=structuredClone(row.static);source.physics={...source.physics,cellSize:48,gateHorizontalTolerance:.25,gateHeightTolerance:.16,speedThreshold:.025};
  return {candidateId:row.candidateId,componentId:'web',resourceTaskId:'web',environmentHash:rt.environmentHash,static:staticTrainingInput(source,rt,row.candidateId).static};});
 const result=rows.length?await worker('ml/predict_platform_web_v1.py',{rows,arm},{signal}):{predictions:[]};
 if(result.predictions.length!==rows.length)throw Error('预测条数不符');
 const searchId=randomUUID(),entries=rows.map((r,i)=>({...r,prediction:result.predictions[i]}));
 if(entries.some(e=>e.candidateId!==e.prediction.candidateId))throw Error('预测身份不符');
 const eligible=entries.filter(e=>e.prediction.captureProbability>=.5),hasEligible=eligible.length>0;
 entries.sort((a,b)=>{const pa=a.prediction,pb=b.prediction;
  if(hasEligible){const qa=pa.captureProbability>=.5,qb=pb.captureProbability>=.5;if(qa!==qb)return qb-qa;if(qa)return Math.max(pb.predictedSuccessfulTime_s,0)-Math.max(pa.predictedSuccessfulTime_s,0)||a.candidateId.localeCompare(b.candidateId);}
  return pb.captureProbability-pa.captureProbability||a.candidateId.localeCompare(b.candidateId);});
 const file=designPath(searchId);mkdirSync(dirname(file),{recursive:true});writeFileSync(file,JSON.stringify({searchId,arm,environmentHash:bundle.environmentHash,entries})+'\n',{flag:'wx'});
 return {searchId,arm,entries,diagnostics:generation.diagnostics,modelId:bundle.modelId,environmentHash:bundle.environmentHash};
}
export async function platformWebApi(request,response,url,{jsonResponse,readJsonBody}){
 if(!url.pathname.startsWith('/api/platform-gnn/'))return false;
 try{
  const path=url.pathname;
  if(request.method==='GET'){
   if(path.endsWith('/model')){const b=deployment();jsonResponse(response,200,{...b,sourcePins:undefined,checkpoints:undefined,timeModel:undefined,timeVocabulary:undefined,timeNormalizer:undefined});}
   else if(path.endsWith('/dataset')){if(url.searchParams.has('role')&&!['fit','internal'].includes(url.searchParams.get('role')))throw Error('本入口只开放拟合与内部开发数据');jsonResponse(response,200,{rows:safeIndex(),fit:2045,internal:501,testSealed:95});}
   else if(path.endsWith('/sample'))jsonResponse(response,200,sample(url.searchParams.get('id')));
   else throw Error('未知读取入口');return true;
  }
  if(request.method!=='POST'){jsonResponse(response,405,{error:'不支持此方法'});return true;}
  if(!String(request.headers['content-type']??'').startsWith('application/json')||request.headers.origin&&request.headers.origin!==`http://${request.headers.host}`)throw Error('仅接受同源JSON请求');
  const body=await readJsonBody(request,16384),abort=new AbortController();response.on('close',()=>{if(!response.writableEnded)abort.abort();});
  let value;
  if(path.endsWith('/design')){if(designBusy)throw Error('候选设计正在运行');designBusy=true;try{value=await design(body,abort.signal);}finally{designBusy=false;}}
  else if(path.endsWith('/scheme')){const e=loadWebDesign(body.searchId,body.candidateId),rt=await getRuntime();value=rt.contextForCandidate(e.static,{candidateId:e.candidateId}).scheme;}
  else if(path.endsWith('/compare')){if(simulationBusy)throw Error('仿真正在运行');simulationBusy=true;try{if(Object.keys(body).length!==1||!body.searchId)throw Error('请只提供搜索ID');value=await worker('scripts/compare-automatic-count-v1.mjs',body,{signal:abort.signal,timeout:180000});}finally{simulationBusy=false;}}
  else if(path.endsWith('/verify')){if(simulationBusy)throw Error('仿真正在运行');simulationBusy=true;try{value=await worker('scripts/platform-web-simulate-v1.mjs',body,{signal:abort.signal,timeout:180000});}finally{simulationBusy=false;}}
  else throw Error('未知写入入口');if(!response.destroyed)jsonResponse(response,200,value);
 }catch(error){if(!response.destroyed)jsonResponse(response,400,{error:error.message});}return true;
}
