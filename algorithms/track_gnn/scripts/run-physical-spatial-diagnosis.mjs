import {spawn} from 'node:child_process';import {readFileSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as priorSnapshot} from './run-observed-validation-development.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';import {pathToFileURL} from 'node:url';
export const EXPERIMENT='ml/experiments/observed-validation-development/p54v-v1/511877615fe3c95b',
    QA='output/observed-validation-development-qa/p54v-v1/2026-10-23T16-21-14-183Z';
export const snapshot=()=>({historical:priorSnapshot(),trainedExperiment:treeHashes(resolve(root,EXPERIMENT)),qa:treeHashes(resolve(root,QA))});
const execute=args=>new Promise((done,reject)=>{
    const exe=process.env.P54W_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
        child=spawn(exe,['ml/run_physical_spatial_diagnosis.py',...args],{cwd:root,windowsHide:true,
            env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
    let stdout='',stderr='';child.stdout.on('data',b=>{stdout+=b;process.stdout.write(b);});child.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});
    child.on('error',reject);child.on('close',code=>code===0?done(JSON.parse(stdout.trim().split('\n').at(-1))):reject(Error('P54W Python failed '+code+' '+stderr.slice(-2500))));
});
export async function run(action){
    if(!['--prepare-only','--run','--verify-only'].includes(action))throw Error('usage --prepare-only | --run | --verify-only');
    const before=snapshot(),plan=await execute(['--prepare-only']),directory=resolve(root,plan.output),frozen=resolve(directory,'protected-before.json');
    if(action==='--prepare-only'){
        immutable(frozen,json(before));if(stable(snapshot())!==stable(before))throw Error('P54W source mutation during freeze');return plan;
    }
    if(!existsSync(frozen)||stable(read(frozen))!==stable(before))throw Error('P54W protected data changed or not frozen');
    const result=await execute([action,plan.output]);if(stable(snapshot())!==stable(before))throw Error('P54W historical artifact mutated');
    const report={version:'physical120-spatial-preservation-p54w-v1',protocolSHA256:plan.protocolSHA256,
        protectedSnapshotSHA256:digest(json(before)),oldModelsDataLabelsPhysicsWebAndCurrentCheckpointsUnchanged:true,
        optimizerSteps:0,newPhysicalRuns:0,testOpened:false,formalTrainingEligible:false};
    immutable(resolve(directory,'preservation-report.json'),json(report));
    immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json'].map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    if(process.argv.length!==3)throw Error('usage --prepare-only | --run | --verify-only');console.log(JSON.stringify(await run(process.argv[2])));
}catch(e){console.error(e.stack);process.exitCode=1;}}
