import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
export const MODEL_ID='rendered-kit16-fullpose-v1-empty-scene-v1';
export const MODEL_DIRECTORY='ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048';
let metadata;
// These are historical deployment-context pins captured with the offline dataset,
// not training/inference dependencies. This release intentionally replaces these six
// live entry/UI files; their old and new hashes are recorded in its deployment audit.
const platform='C:\\Users\\jkmao\\Desktop\\模块化Sim2Real平台_完整源码_0.5.0\\wemove-platform';
export const DEPLOYMENT_CONTEXT_FILES=['scripts/serve.mjs','scripts/serve-platform-gnn.mjs',
 ...['apps/web/src/track-ui.js','apps/web/src/track-template.html','apps/web/public/app.js','apps/web/public/index.html'].map(p=>platform+'\\'+p.replaceAll('/','\\'))];
export function pose3dModel(){
 if(metadata)return metadata;
 const read=f=>JSON.parse(readFileSync(resolve(root,MODEL_DIRECTORY,f))),manifest=read('review-manifest.json'),protocol=read('protocol.json');
 for(const[f,h]of Object.entries(manifest.files))assert.equal(sha(readFileSync(resolve(root,MODEL_DIRECTORY,f))),h,'模型文件校验失败:'+f);
 for(const[f,h]of Object.entries(protocol.sourcePins))if(!DEPLOYMENT_CONTEXT_FILES.includes(f))assert.equal(sha(readFileSync(resolve(root,f))),h,'训练环境校验失败:'+f);
 metadata={modelId:MODEL_ID,modelDisplayName:'完整三维逐步GNN · 自动起点与真实支撑',fullPose3d:true,fromEmptyScene:true,online:true,developmentOnly:true,
  modelDirectory:MODEL_DIRECTORY,modelManifestSHA256:sha(readFileSync(resolve(root,MODEL_DIRECTORY,'review-manifest.json'))),
  members:protocol.spec.seeds.length,weightsRetrained:true,transferOnly:false,unknownModelTypes:[],stockTotal:16,supportStock:1,flightEnabled:false,
  deploymentContextTransitions:DEPLOYMENT_CONTEXT_FILES,
  validatedLayers:[],availableLayerSearch:[1,2,3,4],startModels:Array.from({length:11},(_,i)=>(i+2)+'.glb'),defaultStartModel:'auto',defaultMaxLayers:0,defaultBudget:64,
  profile:{ball:{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05}},
  note:'从套装库存枚举起点、完整三维旋转和真实支撑，功能积木可承重并再次走通道；后续动作由三模型平均的GNN评分。12号已编码。模型仅作有限搜索引导，候选需仿真复核；没有独立测试准确率或全局最长保证。'};
 return metadata;
}
export async function pose3dScorer({onFrame=()=>{},onErrorText=()=>{}}={}){
 pose3dModel();
 const child=spawn(resolve(root,'.venv-p98/Scripts/python.exe'),['-u','-X','utf8','ml/serve_rendered_pose3d_offline_v1.py',MODEL_DIRECTORY],
  {cwd:root,windowsHide:true,env:{...process.env,PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
 let seq=0,closing=false,readyYes,readyNo;const pending=new Map(),ready=new Promise((yes,no)=>{readyYes=yes;readyNo=no;});
 const timer=setTimeout(()=>fail(Error('三维GNN加载超时')),120000),rl=createInterface({input:child.stdout});
 function fail(e){clearTimeout(timer);readyNo(e);for(const p of pending.values()){clearTimeout(p.timer);p.no(e);}pending.clear();if(!closing){closing=true;child.kill();}rl.close();}
 child.on('error',fail);child.stdin.on('error',fail);child.on('exit',code=>{if(!closing)fail(Error('三维GNN推理进程提前退出:'+code));});child.stderr.on('data',b=>onErrorText(String(b)));
 rl.on('line',line=>{try{const value=JSON.parse(line);if(value.ready){clearTimeout(timer);readyYes(value);return;}
  const p=pending.get(value.id);assert(p);pending.delete(value.id);clearTimeout(p.timer);if(value.error)p.no(Error(value.error));else{assert.equal(value.results.length,p.items.length);onFrame({id:value.id,items:p.items,results:value.results});p.yes(value.results);}
 }catch(e){fail(e);}});
 try{await ready;}catch(e){fail(e);throw e;}
 return{async score(items){if(!items.length)return[];const results=[];for(let start=0;start<items.length;start+=512){assert(!closing,'推理进程已关闭');const group=items.slice(start,start+512),id=++seq;
   results.push(...await new Promise((yes,no)=>{const timer=setTimeout(()=>fail(Error('三维GNN评分超时')),60000);pending.set(id,{yes,no,timer,items:group});child.stdin.write(JSON.stringify({id,items:group})+'\n');}));}return results;},
  close(){if(closing)return;closing=true;clearTimeout(timer);for(const p of pending.values()){clearTimeout(p.timer);p.no(Error('推理已取消'));}pending.clear();child.stdin.end();child.kill();rl.close();}};
}
