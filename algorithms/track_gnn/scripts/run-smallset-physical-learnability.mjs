import {spawn} from 'node:child_process';import {readFileSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as priorSnapshot} from './run-component-supervision-development.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';import {pathToFileURL} from 'node:url';
export const EXPERIMENT='ml/experiments/observed-validation-development/p54z-v1/8400813d9312517b',
    QA='output/component-supervision-development-qa/p54z-v1/2026-10-24T01-20-48-642Z';
export const snapshot=()=>({historical:priorSnapshot(),supervisionModels:treeHashes(resolve(root,EXPERIMENT)),qa:treeHashes(resolve(root,QA))});
const execute=args=>new Promise((done,reject)=>{
    const exe=process.env.P54AA_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
        child=spawn(exe,['ml/train_smallset_physical_learnability.py',...args],{cwd:root,windowsHide:true,
            env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
    let stdout='',stderr='';child.stdout.on('data',b=>{stdout+=b;process.stdout.write(b);});child.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});
    child.on('error',reject);child.on('close',code=>code===0?done(JSON.parse(stdout.trim().split('\n').at(-1))):reject(Error('P54AA Python failed '+code+' '+stderr.slice(-2500))));
});
export async function run(action){
    if(!['--prepare-only','--train','--verify-only'].includes(action))throw Error('usage --prepare-only | --train | --verify-only');
    const before=snapshot(),plan=await execute(['--prepare-only']),directory=resolve(root,plan.output),frozen=resolve(directory,'protected-before.json');
    if(action==='--prepare-only'){
        immutable(frozen,json(before));if(stable(snapshot())!==stable(before))throw Error('P54AA protected history drift during freeze');return plan;
    }
    if(!existsSync(frozen)||stable(read(frozen))!==stable(before))throw Error('P54AA history missing/changed');
    const result=await execute([action,plan.output]);if(stable(snapshot())!==stable(before))throw Error('P54AA old data/models/physics/web mutated');
    const report={version:'physical120-smallset-preservation-p54aa-v1',protocolSHA256:plan.protocolSHA256,
        protectedSnapshotSHA256:digest(json(before)),oldDataLabelsModelsPhysicsAuditsAndWebUnchanged:true,
        newPhysicalRuns:0,testOpened:false,webModelReplaced:false,diagnosticOnly:true,formalTrainingEligible:false};
    immutable(resolve(directory,'preservation-report.json'),json(report));
    immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json'].map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    if(process.argv.length!==3)throw Error('usage --prepare-only | --train | --verify-only');console.log(JSON.stringify(await run(process.argv[2])));
}catch(e){console.error(e.stack);process.exitCode=1;}}
