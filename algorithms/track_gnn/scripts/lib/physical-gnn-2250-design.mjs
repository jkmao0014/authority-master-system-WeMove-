import {spawn} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {randomUUID} from 'node:crypto';
import {VERSION,sha,loadDesignGeometry} from './physical-gnn-design.mjs';
import {generateSynchronizedCandidates,GENERATOR_VERSION} from './synchronized-web-generation.mjs';
import {DIAGNOSTIC_PHYSICS} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export function deploymentInfo(root){
    const bytes=readFileSync(resolve(root,'assets/data/motion-design/physical_gnn_2250_v1.json'));
    const config=JSON.parse(bytes);
    for(const [file,hash] of Object.entries(config.files))if(sha(readFileSync(resolve(root,file)))!==hash)throw Error('2250模型冻结文件校验失败：'+file);
    return{...Object.fromEntries(['version','name','modelId','trainingRoutes','members','policy','evidence','independentlyValidated'].map(k=>[k,config[k]])),inputConfigSHA256:sha(bytes),generatorVersion:GENERATOR_VERSION};
}
export function run2250Inference(rows,{root,python,signal}){
    return new Promise((accept,reject)=>{
        // Dedicated runtime; do not inject the legacy C:\pt312 module directory.
        const child=spawn(python??resolve(root,'.venv-p98/Scripts/python.exe'),['ml/interactive_physical_gnn_2250.py'],{
            cwd:root,windowsHide:true,env:{...process.env,PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
        let output='',errors='',settled=false;
        const finish=error=>{if(settled)return;settled=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);
            if(error){child.kill();reject(error);return;}
            try{const value=JSON.parse(output);if(value.model?.modelId!=='joint-corpus-b9017a20-expanded-compatible-2250'||value.model.members?.length!==3)throw Error('2250模型身份不匹配');accept(value);}catch(e){reject(e);}};
        const abort=()=>finish(Error('搜索已取消'));
        const timer=setTimeout(()=>finish(Error('2250模型推理超时；未回退旧模型')),60000);
        signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted){abort();return;}
        child.stdout.on('data',b=>{output+=b;if(output.length>4e6)finish(Error('推理输出超限'));});
        child.stderr.on('data',b=>errors=(errors+b).slice(-3000));
        child.on('error',finish);child.stdin.on('error',finish);child.on('close',code=>code?finish(Error('2250模型推理失败：'+errors.slice(-1500))):finish());
        child.stdin.end(JSON.stringify({version:VERSION,rows}));
    });
}
export async function design2250(raw,{root,python,signal,infer=run2250Inference,onPrepared}={}){
    const started=Date.now(),info=deploymentInfo(root),generation=generateSynchronizedCandidates(raw,loadDesignGeometry(root),{signal}),searchId=randomUUID();
    const scored=generation.entries.length?await infer(generation.entries.map(e=>e.row),{root,python,signal}):null;
    const predictions=new Map((scored?.predictions??[]).map(p=>[p.candidateId,p]));
    if(predictions.size!==generation.entries.length||scored&&scored.predictions.length!==predictions.size)throw Error('GNN候选与预测数量不一致');
    const candidates=generation.entries.map(({row,candidate,contractSummary,generationContext})=>{
        const prediction=predictions.get(candidate.candidateId);
        if(!prediction||![prediction.captureProbability,prediction.successfulEffectiveMotionTime,prediction.selectionValue].every(Number.isFinite)||prediction.captureProbability<0||prediction.captureProbability>1)throw Error('GNN预测缺失或数值非法');
        const counts={};for(const v of row.static.visits)counts[v.instanceId]=(counts[v.instanceId]??0)+1;
        const transfers=row.static.transitions.filter(t=>t.requireAirborneThenReceiverContact).map(t=>({fromIndex:t.fromIndex,toIndex:t.toIndex,
            fromModel:row.static.visits[t.fromIndex].modelName,toModel:row.static.visits[t.toIndex].modelName,type:t.type}));
        return{candidateId:candidate.candidateId,searchId,entities:row.static.entities,workspace:row.static.workspace,visits:row.static.visits,transitions:row.static.transitions,
            prediction,functionalCount:contractSummary.functionalEntities,visitCount:row.static.visits.length,supportCount:row.static.entities.filter(e=>e.modelName==='1.glb').length,
            layerCount:new Set(row.static.entities.filter(e=>e.modelName!=='1.glb').map(e=>e.layer)).size,
            startingLayer:row.static.visits[0].baseLayer,startingHeight:row.static.initialPosition.y,
            plannedReusedEntities:contractSummary.plannedReusedEntities,reusedEntityCount:Object.values(counts).filter(n=>n>1).length,
            reusedVisitIndices:row.static.visits.filter(v=>row.static.visits.slice(0,v.index).some(w=>w.instanceId===v.instanceId)).map(v=>v.index),
            transferPairs:transfers,generationContext,geometryStatus:transfers.length?'contact-verified-transfer-pending':'geometry-verified',
            rapierStatus:'not-run',realityStatus:'not-tested',captured:null,formalTrainingEligible:false};
    }).sort((a,b)=>b.prediction.selectionValue-a.prediction.selectionValue||a.candidateId.localeCompare(b.candidateId));
    const assetHashes=Object.fromEntries([...new Set(candidates.flatMap(c=>c.entities.map(e=>e.modelName)))].map(m=>[m,sha(readFileSync(resolve(root,'assets/models/edited',m)))]));
    const result={version:VERSION,searchId,input:generation.input,candidates,diagnostics:generation.diagnostics,model:scored?.model??null,
        physics:DIAGNOSTIC_PHYSICS,assetHashes,elapsedMs:Date.now()-started,ranking:info.policy,
        deployment:{modelId:info.modelId,inputConfigSHA256:info.inputConfigSHA256,trainingRoutes:2250,memberCount:3},
        noRouteIsNotProofOfInfeasibility:true,trainingRuns:0,physicalTrials:0,testOpened:false,formalTrainingEligible:false};
    if(onPrepared)await onPrepared({result,entries:generation.entries});
    return result;
}
