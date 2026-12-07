import {spawn} from 'node:child_process';import {createInterface} from 'node:readline';import {sha} from '../register-ideal-range-tasks-v2.mjs';import {search} from '../ideal-conditional-challenge-v1.mjs';
import {PREFIX_MODELS,searchMultiWeb} from './ideal-multimodel-web.mjs';
import {searchDiverseWeb} from './ideal-diverse-web.mjs';
import {searchDiverseAdaptive} from './ideal-diverse-adaptive-v1.mjs';
import {searchStaticStartWeb} from './ideal-static-start-web-v1.mjs';
import {prefixModes} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
import {searchAutoStart,selectStartPortfolio} from './ideal-auto-start-v1.mjs';
export function validateRankingInput(body){
 const integer=(v,min,max,name)=>{if(!Number.isInteger(v)||v<min||v>max)throw Error(name+'范围'+min+'～'+max);return v;};
 const multi=body?.scope==='multimodel';
 const budgetPolicy=body?.budgetPolicy??'equal';
 if(!['equal','adaptive'].includes(budgetPolicy))throw Error('非法预算分配策略');
 if(budgetPolicy==='adaptive'&&body?.method!=='diverse-rule3')throw Error('长路线优先仅适用于多样性规则搜索');
 if(body?.scope&&!['multimodel','four-model'].includes(body.scope))throw Error('非法能力范围');
 if(multi&&!['geometry','diverse-rule3'].includes(body.method))throw Error('多型号仅支持几何规则，旧GNN不支持新增型号');
 if(body?.method==='diverse-rule3'&&(!multi||body.beamWidth!==8))throw Error('多样性规则搜索要求多型号、束宽8');
 const allowed=multi?PREFIX_MODELS:['2.glb','5.glb','6.glb','MK.glb'];if(!body||!body.inventory||Object.keys(body.inventory).some(k=>!allowed.includes(k)))throw Error('仅支持当前能力范围内的库存型号');
 const customStart=body.startModelName!==undefined||body.startModeId!==undefined;
 const startPolicy=body.startPolicy??'manual';
 if(!['manual','auto-three'].includes(startPolicy))throw Error('非法起点选择策略');
 if(startPolicy==='auto-three'&&(!multi||body.method!=='diverse-rule3'||customStart))throw Error('有限自动起点仅支持多型号多样性规则，不能同时指定手动起点');
 if(customStart&&(!multi||body.method!=='diverse-rule3'))throw Error('自定义起点仅支持多型号多样性规则');
 const startModelName=body.startModelName??'2.glb';
 if(startModelName==='MK.glb'||!prefixModes[startModelName])throw Error('不支持的起始积木');
 const startMode=body.startModeId===undefined?prefixModes[startModelName].find(m=>m.outputDir===0):prefixModes[startModelName].find(m=>m.id===body.startModeId);
 if(!startMode)throw Error('未验证或不属于该型号的起始模式');
 const inventory=Object.fromEntries(allowed.map(k=>[k,integer(body.inventory[k],0,30,k)]));if(inventory['MK.glb']<1||(startPolicy==='auto-three'?selectStartPortfolio(inventory).length===0:inventory[startModelName]<1))throw Error('起点积木型号和MK库存至少各1块');
 const cols=integer(body.cols,3,14,'列数'),rows=integer(body.rows,3,14,'行数'),target=integer(body.target,2,12,'目标长度'),maximum=integer(body.maximum,2,12,'最大长度');
 if(!['exact','at-most','at-least'].includes(body.lengthMode)||!['geometry','gnn','hybrid','diverse-rule3'].includes(body.method))throw Error('非法长度模式或搜索方法');
 const min=body.lengthMode==='at-most'?2:target,max=body.lengthMode==='at-least'?maximum:target;if(min>max)throw Error('最少长度超过最大长度');
 if(Object.entries(inventory).filter(([k])=>k!=='MK.glb').reduce((s,[,v])=>s+v,1)<min)throw Error('库存不足以满足最小长度（包含唯一MK）');
 const task={inventory,workspace:{gridCols:cols,gridRows:rows,gridCount:cols,minLayer:0,maxLayer:2},minRouteLength:min,maxRouteLength:max,startCell:{col:1,row:1,layer:0},startOutputDirection:customStart?startMode.outputDir:0,split:'interactive-development',formalTrainingEligible:false};if(customStart)Object.assign(task,{startModelName,startModeId:startMode.id});task.taskId='interactive-'+sha(JSON.stringify(task)).slice(0,20);task.taskFamilyId=sha(JSON.stringify({inventory,cols,rows,min,max}));
 if(startPolicy==='auto-three'){task.startPolicy=startPolicy;task.taskId='interactive-'+sha(JSON.stringify(task)).slice(0,20);}
 return {task,multi,method:body.method,startPolicy,budgetPolicy,budget:integer(body.budget,40,5000,'预算'),beamWidth:integer(body.beamWidth,2,16,'束宽')};
}
export async function searchRankingWeb(root,body,signal){const c=validateRankingInput(body),searchId='ranking-'+Date.now()+'-'+sha(JSON.stringify(body)).slice(0,8);
 if(c.multi)return {searchId,input:body,task:c.task,result:await (c.startPolicy==='auto-three'?searchAutoStart:c.task.startModelName?searchStaticStartWeb:c.method==='diverse-rule3'?(c.budgetPolicy==='adaptive'?searchDiverseAdaptive:searchDiverseWeb):searchMultiWeb)(c.task,c,signal),modelScope:'多型号静态几何；旧GNN未参与',formalTrainingEligible:false};
 let worker=null,pending=null,readyResolve,readyReject,stopped=false;
 const ready=new Promise((yes,no)=>{readyResolve=yes;readyReject=no;});const abort=()=>{const e=Error('search-cancelled');readyReject(e);pending?.reject(e);worker?.kill();};const timeout=setTimeout(abort,90000);signal?.addEventListener('abort',abort,{once:true});
 try{let score;
  if(c.method!=='geometry'){worker=spawn(process.env.IDEAL_GNN_PYTHON||'py',['-u','ml/ideal_conditional_search_worker.py'],{cwd:root,windowsHide:true});const fail=e=>{readyReject(e);pending?.reject(e);};worker.on('error',fail);worker.stdin.on('error',fail);worker.on('exit',code=>{if(!stopped)fail(Error('worker-exit:'+code));});worker.stderr.on('data',()=>{});createInterface({input:worker.stdout}).on('line',line=>{try{const v=JSON.parse(line);if(v.ready)readyResolve(v);else if(pending){const next=pending;pending=null;v.error?next.reject(Error(v.error)):next.resolve(v);}}catch(e){fail(e);}});await ready;
   score=records=>new Promise((resolve,reject)=>{pending={resolve,reject};worker.stdin.write(JSON.stringify({records})+'\n');});
  }else{readyResolve({});score=()=>{throw Error('geometry-must-not-infer');};}
  if(signal?.aborted)throw Error('search-cancelled');const result=await search(c.task,c.method,c,score);return {searchId,input:body,task:c.task,result,initialization:'系统固定选择2.glb，网格(1,1,0)，出口方向0；本版不搜索全部起点',modelScope:'2/5/6/MK；模型训练6～8块，其他长度仅开发外推',formalTrainingEligible:false};
 }finally{stopped=true;clearTimeout(timeout);signal?.removeEventListener('abort',abort);worker?.kill();}
}
