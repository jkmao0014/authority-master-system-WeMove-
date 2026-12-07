import {spawn} from 'node:child_process';
import {resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {PROJECT_ROOT as root} from './platform-simulation.mjs';
export function kitScorerProcess(signal,directory){return new Promise((accept,reject)=>{
    const child=spawn(resolve(root,'.venv-p98/Scripts/python.exe'),['-u','-X','utf8','ml/score_rendered_kit_v1.py',resolve(root,directory)],
        {cwd:root,windowsHide:true,env:{...process.env,PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
    let ready=false,closed=false,errorText='',id=0;const pending=new Map();
    const fail=error=>{reject(error);for(const p of pending.values())p.reject(error);pending.clear();child.kill();};
    const abort=()=>fail(Error('套装GNN搜索已取消')),timer=setTimeout(()=>fail(Error('套装GNN搜索超时')),180000);
    const cleanup=()=>{closed=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);};
    signal?.addEventListener('abort',abort,{once:true});child.on('error',e=>{cleanup();fail(e);});child.stdin.on('error',fail);
    child.stderr.on('data',b=>errorText=(errorText+b).slice(-4000));child.on('close',code=>{cleanup();if(!ready||pending.size)fail(Error(errorText||'套装评分进程退出 '+code));});
    createInterface({input:child.stdout}).on('line',line=>{try{const value=JSON.parse(line);
        if(value.ready){ready=true;accept({score:request=>new Promise((resolve,reject)=>{if(closed||signal?.aborted){reject(Error('套装评分进程已关闭'));return;}
            const key=++id;pending.set(key,{resolve,reject});child.stdin.write(JSON.stringify({id:key,method:'gnn',request})+'\n');}),
            close:()=>new Promise(done=>{if(closed){done();return;}child.once('close',done);child.stdin.end();})});return;}
        const p=pending.get(value.id);if(!p)throw Error('套装评分响应身份不匹配');pending.delete(value.id);value.error?p.reject(Error(value.error)):p.resolve(value);
    }catch(e){fail(e);}});
    if(signal?.aborted)abort();
});}
