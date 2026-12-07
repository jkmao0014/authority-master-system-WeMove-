import {writeFileSync,existsSync,mkdirSync,realpathSync} from 'node:fs';
import {resolve,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {loadDesignTrial,readTrial,saveTrial,trialResponse,immutableJson} from './lib/interactive-design-store.mjs';
import {runInteractiveTrial,interactiveExecutionError} from './lib/interactive-design-rapier.mjs';

export async function runStoredDesignTrial(root,searchId,candidateId){
    const t=loadDesignTrial(root,searchId,candidateId),existing=await readTrial(t);
    if(existing)return trialResponse(t,existing,true);
    mkdirSync(t.directory,{recursive:true});
    const claim=resolve(t.directory,'claim.json');
    if(existsSync(claim))throw Error('本条物理试验已启动但尚无完整结果；请检查中断记录，不会自动重复运行');
    writeFileSync(claim,JSON.stringify({candidateId,physicalContextHash:t.physicalContextHash,startedAtUtc:new Date().toISOString(),trialIndex:0})+'\n',{flag:'wx'});
    let record;
    try{record=await runInteractiveTrial(t.candidate,t.options);}catch(error){record=interactiveExecutionError(t.candidate,t.options,error);}
    saveTrial(t,record);
    immutableJson(resolve(t.directory,'completed.json'),{candidateId,physicalContextHash:t.physicalContextHash,runStatus:record.runStatus,finishedAtUtc:new Date().toISOString()});
    return trialResponse(t,record,false);
}
// Node resolves import.meta.url through junctions/symlinks on Windows. argv[1]
// may still name the Desktop alias. Compare physical paths, not URL spellings;
// otherwise the worker exits successfully without executing any verification.
export function isDirectPhysicsEntry(moduleUrl,entry=process.argv[1]){
    if(!entry)return false;
    try{
        const actual=realpathSync.native(fileURLToPath(moduleUrl)),requested=realpathSync.native(resolve(entry));
        return process.platform==='win32'?actual.toLowerCase()===requested.toLowerCase():actual===requested;
    }catch(error){if(['ENOENT','ENOTDIR'].includes(error.code))return false;throw error;}
}
if(isDirectPhysicsEntry(import.meta.url)){
    const root=resolve(dirname(fileURLToPath(import.meta.url)),'..');
    try{
        if(process.argv.length!==4)throw Error('usage: node scripts/run-interactive-design-physics.mjs <searchId> <candidateId>');
        const r=await runStoredDesignTrial(root,process.argv[2],process.argv[3]);
        // Record remains on disk. Parent reads and verifies it, avoiding stdout trajectory truncation.
        console.log(JSON.stringify({searchId:r.searchId,candidateId:r.candidateId,physicalContextHash:r.physicalContextHash,reused:r.reused}));
    }catch(error){console.error(error.stack);process.exitCode=1;}
}
