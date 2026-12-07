// Rendered-kit extension. Legacy fixed artifacts and v3 behavior remain intact.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {platformWebApi as legacy,loadWebRound} from './platform-web-v3.mjs';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {createRenderedSimulation} from './rendered-simulation-v1.mjs';
import {designRendered} from './rendered-search-v2.mjs';
import {renderedKitDeployment} from './rendered-kit-deployment-v1.mjs';
let runtime,designBusy=false,compareBusy=false;
const rt=()=>runtime??=createRenderedSimulation();
function compareWorker(body,signal){return new Promise((accept,reject)=>{
    const child=spawn(process.execPath,['scripts/compare-rendered-web-v1.mjs'],{cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe']});
    let text='',errors='',done=false;const finish=error=>{if(done)return;done=true;clearTimeout(timer);signal.removeEventListener('abort',abort);if(error){child.kill();reject(error);}else{try{accept(JSON.parse(text));}catch(e){reject(e);}}};
    const abort=()=>finish(Error('仿真已取消')),timer=setTimeout(()=>finish(Error('渲染版仿真超时，未生成失败标签')),180000);
    signal.addEventListener('abort',abort,{once:true});child.on('error',finish);child.stdin.on('error',finish);
    child.stdout.on('data',b=>{text+=b;if(text.length>12000000)finish(Error('仿真输出超限'));});child.stderr.on('data',b=>errors=(errors+b).slice(-5000));child.on('close',code=>finish(code?Error(errors):null));child.stdin.end(JSON.stringify(body));if(signal.aborted)abort();
});}
export async function platformWebApi(request,response,url,helpers){
    if(!url.pathname.startsWith('/api/platform-gnn/'))return false;
    if(request.method==='GET'&&url.pathname.endsWith('/model'))return legacy(request,response,url,{...helpers,jsonResponse:(res,status,value)=>{
        if(status===200){const data=renderedCatalog(),model=renderedKitDeployment();value={...value,geometryFamilies:['edited','rendered'],catalogModelHashes:data.manifest.models,
            rendered:{version:'rendered-kit-support-v2',channelProofSHA256:data.proof.proofSHA256,models:13,weightsRetrained:!model.transferOnly,transferOnly:model.transferOnly,
                modelId:model.modelId,modelDisplayName:model.displayName,stockTotal:model.stockTotal,unknownModelTypes:model.unknownModelTypes,
                note:model.directory?'按16块渲染套装重训，12号有独立型号和库存特征；支撑仅1块，不含飞行，仍需物理复核。':'旧GNN迁移排序，12号为UNK，需仿真复核。'}};}
        helpers.jsonResponse(res,status,value);
    }});
    if(request.method!=='POST'||!['/design','/scheme','/compare'].some(p=>url.pathname.endsWith(p)))return legacy(request,response,url,helpers);
    try{
        if(!String(request.headers['content-type']??'').startsWith('application/json')||request.headers.origin&&request.headers.origin!==`http://${request.headers.host}`)throw Error('仅接受同源JSON请求');
        const body=await helpers.readJsonBody(request,16384),action=url.pathname.split('/').at(-1),abort=new AbortController();
        response.on('close',()=>{if(!response.writableEnded)abort.abort();});
        const rendered=action==='design'?body.geometryFamily==='rendered':loadWebRound(body.searchId).geometryFamily==='rendered';
        if(!rendered)return legacy(request,response,url,{...helpers,readJsonBody:async()=>body});
        let value;
        if(action==='design'){
            if(designBusy)throw Error('候选设计正在运行');designBusy=true;
            try{const{arm='stepwise-paired',...input}=body,engine=await rt(),result=await designRendered(input,arm,engine,{signal:abort.signal}),searchId=randomUUID();
                const base=resolve(root,'output/platform-web/v1/designs');mkdirSync(base,{recursive:true});
                const traceFile=resolve(base,searchId+'-trace.json');writeFileSync(traceFile,JSON.stringify({searchId,arm,input,geometryFamily:'rendered',trials:result.trials})+'\n',{flag:'wx'});
                const{trials,...rest}=result;value={searchId,arm,geometryFamily:'rendered',...rest};
                writeFileSync(resolve(base,searchId+'.json'),JSON.stringify({...value,input,traceSHA256:sha(readFileSync(traceFile))})+'\n',{flag:'wx'});
            }finally{designBusy=false;}
        }else if(action==='scheme'){
            if(Object.keys(body).sort().join(',')!=='candidateId,searchId')throw Error('请只提供搜索ID和候选ID');
            const entry=loadWebRound(body.searchId).entries.find(e=>e.candidateId===body.candidateId);if(!entry)throw Error('候选不存在');value=(await rt()).contextForCandidate(entry.static).scheme;
            if(entry.prediction.modelId==='rendered-kit16-gnn-v1')value.description='使用套装原始渲染版网格；按16块库存（含1块支撑）重训的逐步GNN设计，不含飞行转接，需物理复核。';
        }else{
            if(compareBusy)throw Error('仿真正在运行');if(Object.keys(body).join(',')!=='searchId')throw Error('请只提供搜索ID');compareBusy=true;
            try{value=await compareWorker(body,abort.signal);}finally{compareBusy=false;}
        }
        if(!response.destroyed)helpers.jsonResponse(response,200,value);
    }catch(error){if(!response.destroyed)helpers.jsonResponse(response,400,{error:error.message});}
    return true;
}
