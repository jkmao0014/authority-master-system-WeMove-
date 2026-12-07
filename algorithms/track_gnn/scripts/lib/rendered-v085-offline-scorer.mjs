import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {PROJECT_ROOT as root} from './platform-simulation.mjs';
export function offlineV085Scorer(directory,expected){return new Promise((accept,reject)=>{
 const child=spawn(resolve(root,'.venv-p98/Scripts/python.exe'),['-u','-X','utf8','ml/score_rendered_v085_offline.py',resolve(root,directory)],{cwd:root,windowsHide:true,env:{...process.env,PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
 let closed=false,ready=false,err='',id=0;const pending=new Map(),initTimer=setTimeout(()=>fail(Error('Offline checkpoint load timeout')),60000);
 function fail(e){clearTimeout(initTimer);reject(e);for(const p of pending.values()){clearTimeout(p.timer);p.reject(e);}pending.clear();if(!closed)child.kill();}
 child.on('error',fail);child.stdin.on('error',fail);child.stderr.on('data',b=>err=(err+b).slice(-5000));child.on('close',code=>{closed=true;clearTimeout(initTimer);if(!ready||pending.size)fail(Error(err||'Offline scorer exited '+code));});
 createInterface({input:child.stdout}).on('line',line=>{try{const m=JSON.parse(line);
  if(m.ready){assert.equal(m.modelId,expected.version);assert.equal(m.manifestSHA256,expected.manifestSHA256);ready=true;clearTimeout(initTimer);accept({
   score:request=>new Promise((resolve,reject)=>{assert(!closed);const key=++id,timer=setTimeout(()=>fail(Error('Offline scoring request timeout')),60000);pending.set(key,{resolve,reject,timer});child.stdin.write(JSON.stringify({id:key,method:'gnn',request})+'\n');}),
   close:()=>new Promise(done=>{if(closed){done();return;}child.once('close',done);child.stdin.end();})});return;
  }
  const p=pending.get(m.id);assert(p);pending.delete(m.id);clearTimeout(p.timer);if(m.error)p.reject(Error(m.error));else{assert.equal(m.modelId,expected.version);p.resolve(m);}
 }catch(e){fail(e);}});
});}
