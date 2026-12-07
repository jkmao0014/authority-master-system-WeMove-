import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {PROJECT_ROOT as root} from './platform-simulation.mjs';
import {MODEL_DIRECTORY} from './platform-web-stepwise-v3.mjs';
const need=(v,m)=>{if(!v)throw Error(m);};
export function scorerProcess(signal){
    return new Promise((accept,reject)=>{
        const child=spawn(resolve(root,'.venv-p98/Scripts/python.exe'),['-u','-X','utf8','ml/step_search_score_v3.py',resolve(root,MODEL_DIRECTORY)],
            {cwd:root,windowsHide:true,env:{...process.env,PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
        let ready=false,closed=false,errors='',id=0;const pending=new Map();
        const fail=error=>{reject(error);for(const p of pending.values())p.reject(error);pending.clear();child.kill();};
        const abort=()=>fail(Error('逐步搜索已取消'));signal?.addEventListener('abort',abort,{once:true});
        const timer=setTimeout(()=>fail(Error('逐步搜索超时，未生成物理标签')),180000);
        const cleanup=()=>{closed=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);};
        child.on('error',e=>{cleanup();fail(e);});child.stdin.on('error',fail);
        child.stderr.on('data',b=>errors=(errors+b).slice(-4000));
        child.on('close',code=>{cleanup();if(!ready||pending.size)fail(Error(errors||'动作评分进程退出 '+code));});
        createInterface({input:child.stdout}).on('line',line=>{try{
            const value=JSON.parse(line);
            if(value.ready){ready=true;accept({score:request=>new Promise((resolve,reject)=>{
                if(closed||signal?.aborted){reject(Error('评分进程已关闭'));return;}const key=++id;pending.set(key,{resolve,reject});child.stdin.write(JSON.stringify({id:key,method:'gnn',request})+'\n');}),
                close:()=>new Promise(done=>{if(closed){done();return;}child.once('close',done);child.stdin.end();})});return;}
            const p=pending.get(value.id);need(p,'评分响应身份不匹配');pending.delete(value.id);value.error?p.reject(Error(value.error)):p.resolve(value);
        }catch(e){fail(e);}});
        if(signal?.aborted)abort();
    });
}
