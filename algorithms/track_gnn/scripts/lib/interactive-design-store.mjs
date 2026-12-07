import {readFileSync,writeFileSync,mkdirSync,existsSync,renameSync} from 'node:fs';
import {resolve,dirname,relative} from 'node:path';
import {randomUUID} from 'node:crypto';
import {sha,loadDesignGeometry} from './physical-gnn-design.mjs';
import {createHorizonContract,DIAGNOSTIC_PHYSICS} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import {interactiveExecutionError,validateInteractiveRecord} from './interactive-design-rapier.mjs';
import {initializeChannelRapier} from './physical-channel-rapier.mjs';
export const STORE_VERSION='interactive-design-physics-store-v1';
const need=(x,m)=>{if(!x)throw Error(m);};
export const stable=v=>Array.isArray(v)?'['+v.map(stable).join(',')+']':v&&typeof v==='object'?'{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+':'+stable(v[k])).join(',')+'}':JSON.stringify(v);
export function immutableJson(file,value){
    mkdirSync(dirname(file),{recursive:true});const bytes=JSON.stringify(value)+'\n';
    if(existsSync(file)){need(readFileSync(file,'utf8')===bytes,'不可覆盖已有记录:'+file);return;}
    writeFileSync(file,bytes,{flag:'wx'});
}
export function checkedModelAssets(root){
    const file=resolve(root,'assets/data/motion-design/interactive_physical_gnn_v1.json'),bytes=readFileSync(file),pins=JSON.parse(bytes);
    for(const[f,h]of Object.entries(pins.files))need(sha(readFileSync(resolve(root,f)))===h,'冻结模型或资产发生变化:'+f);
    return sha(bytes);
}
export function runtimeHashes(root){
    const found=new Map();
    function visit(file){if(found.has(file))return;const bytes=readFileSync(file);found.set(file,sha(bytes));
        if(/\.(mjs|js)$/.test(file))for(const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g))visit(resolve(dirname(file),m[1]));}
    visit(resolve(root,'scripts/lib/interactive-design-rapier.mjs'));
    return Object.fromEntries([...found].map(([f,h])=>[relative(root,f).replaceAll('\\','/'),h]).sort(([a],[b])=>a.localeCompare(b)));
}
export function storePaths(root,searchId,candidateId){
    need(/^[a-f0-9]{8}-[a-f0-9-]{27}$/.test(searchId),'searchId非法');
    if(candidateId!==undefined)need(/^interactive-[a-f0-9]{24}$/.test(candidateId),'candidateId非法');
    return{base:resolve(root,'output/interactive-design-physics/v1'),round:resolve(root,'output/interactive-design-physics/v1/rounds',searchId,'round.json')};
}
export function saveDesignRound(root,{result,entries}){
    const paths=storePaths(root,result.searchId),byId=new Map(entries.map(e=>[e.candidate.candidateId,e]));
    need(result.candidates.length===byId.size&&result.candidates.every(c=>byId.has(c.candidateId)&&c.searchId===result.searchId),'保存候选与预测不一致');
    const snapshot={version:STORE_VERSION,result,entries,modelConfigSHA256:checkedModelAssets(root),runtimeHashes:runtimeHashes(root),
        physics:DIAGNOSTIC_PHYSICS,createdAtUtc:new Date().toISOString(),formalTrainingEligible:false};
    immutableJson(paths.round,snapshot);return paths.round;
}
export function loadDesignTrial(root,searchId,candidateId){
    const paths=storePaths(root,searchId,candidateId);need(existsSync(paths.round),'本轮设计记录不存在，请重新生成');
    const snapshot=JSON.parse(readFileSync(paths.round));
    need(snapshot.version===STORE_VERSION&&snapshot.result.searchId===searchId&&snapshot.formalTrainingEligible===false,'设计记录上下文不一致');
    need(snapshot.modelConfigSHA256===checkedModelAssets(root),'设计后模型或资产上下文已改变');
    const sources=runtimeHashes(root);need(stable(sources)===stable(snapshot.runtimeHashes),'设计后仿真程序上下文已改变，请重新生成');
    const entry=snapshot.entries.find(e=>e.candidate.candidateId===candidateId),shown=snapshot.result.candidates.find(c=>c.candidateId===candidateId);
    need(entry&&shown,'候选不属于当前searchId');
    need(stable(shown.entities)===stable(entry.candidate.graph.entities)&&stable(entry.row.static.physics)===stable(DIAGNOSTIC_PHYSICS),'设计静态数据不一致');
    const geometry=loadDesignGeometry(root);createHorizonContract(entry.candidate,geometry.basinEvidence);
    const assets=Object.fromEntries([...new Set(entry.candidate.graph.entities.map(e=>e.modelName))].sort().map(m=>[m,sha(readFileSync(resolve(root,'assets/models/edited',m)))]));
    for(const[m,h]of Object.entries(assets))need(snapshot.result.assetHashes[m]===h,'设计后GLB上下文改变');
    const sourceContextHash=sha(stable({candidate:entry.candidate,basinEvidence:geometry.basinEvidence,assets}));
    const physicalContextHash=sha(stable({version:STORE_VERSION,sourceContextHash,physics:DIAGNOSTIC_PHYSICS,runtimeHashes:sources}));
    const directory=resolve(paths.base,'records',physicalContextHash),file=resolve(directory,'record.json');
    return{snapshot,entry,candidate:entry.candidate,shown,geometry,physicalContextHash,sourceContextHash,directory,file,
        options:{root,basinEvidence:geometry.basinEvidence,physicalContextHash,sourceContextHash,reservedRole:'interactive-development'}};
}
export async function readTrial(t){
    if(!existsSync(t.file))return null;
    const bytes=readFileSync(t.file),manifest=JSON.parse(readFileSync(resolve(t.directory,'record-manifest.json')));
    need(manifest.recordSHA256===sha(bytes)&&manifest.physicalContextHash===t.physicalContextHash,'物理结果哈希不一致');
    const record=JSON.parse(bytes);await initializeChannelRapier();validateInteractiveRecord(record,t.candidate,t.options);return record;
}
export function saveTrial(t,record){
    // Preserve raw output even if semantic validation fails. Never relabel or delete a failure.
    const bytes=JSON.stringify(record)+'\n';mkdirSync(t.directory,{recursive:true});
    if(existsSync(t.file)){need(readFileSync(t.file,'utf8')===bytes,'已有物理结果不可覆盖');return record;}
    const temporary=resolve(t.directory,'raw-'+randomUUID()+'.tmp');writeFileSync(temporary,bytes,{flag:'wx'});renameSync(temporary,t.file);
    immutableJson(resolve(t.directory,'record-manifest.json'),{physicalContextHash:t.physicalContextHash,candidateId:t.candidate.candidateId,recordSHA256:sha(bytes),formalTrainingEligible:false});
    validateInteractiveRecord(record,t.candidate,t.options);return record;
}
export function trialResponse(t,record,reused){return{version:STORE_VERSION,searchId:t.snapshot.result.searchId,candidateId:t.candidate.candidateId,
    physicalContextHash:t.physicalContextHash,recordSHA256:sha(readFileSync(t.file)),reused,record,formalTrainingEligible:false};}
export async function saveInterruptedTrial(t,message){
    const record=await readTrial(t);if(record)return record;
    return saveTrial(t,interactiveExecutionError(t.candidate,t.options,Error(message)));
}
