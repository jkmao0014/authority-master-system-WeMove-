import {spawn} from 'node:child_process';
import {loadDesignTrial,readTrial,trialResponse,saveInterruptedTrial} from './interactive-design-store.mjs';

export async function verifyDesignCandidate(payload,{root,signal}={}){
    if(!payload||Object.keys(payload).sort().join(',')!=='candidateId,searchId')throw Error('仅接受当前searchId和candidateId，不能提交或修改物理参数');
    const t=loadDesignTrial(root,payload.searchId,payload.candidateId),existing=await readTrial(t);
    if(existing)return trialResponse(t,existing,true);
    if(signal?.aborted)throw Error('物理验证已取消');
    return new Promise((accept,reject)=>{
        let errorText='',stopReason=null,closed=false;
        const child=spawn(process.execPath,['scripts/run-interactive-design-physics.mjs',payload.searchId,payload.candidateId],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
        const abort=()=>{stopReason='物理验证已中断；不生成成功或普通失败标签';child.kill();};
        const timer=setTimeout(()=>{stopReason='物理验证超过180秒墙钟限制；不是物理timeout标签';child.kill();},180000);
        signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted)abort();
        child.stdout.on('data',()=>{});child.stderr.on('data',b=>{errorText=(errorText+b).slice(-5000);});
        const cleanup=()=>{clearTimeout(timer);signal?.removeEventListener('abort',abort);};
        child.on('error',error=>{closed=true;cleanup();reject(error);});
        child.on('close',async code=>{if(closed)return;closed=true;cleanup();
            try{
                if(stopReason){await saveInterruptedTrial(t,stopReason);throw Error(stopReason);}
                if(code!==0)throw Error('物理验证执行失败：'+errorText.slice(-1600));
                const record=await readTrial(t);if(!record)throw Error('物理验证未产生可核验结果');
                accept(trialResponse(t,record,false));
            }catch(error){reject(error);}
        });
    });
}
