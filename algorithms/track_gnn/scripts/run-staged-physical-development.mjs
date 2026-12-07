import {spawn} from 'node:child_process';import {readFileSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as priorSnapshot} from './run-smallset-physical-learnability.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';import {pathToFileURL} from 'node:url';
export const DIAG='ml/experiments/observed-validation-development/p54aa-v1/ff18a429307a1a2b',QA='output/smallset-physical-learnability-qa/p54aa-v1/2026-10-24T01-35-04-955Z';
export const snapshot=()=>({historical:priorSnapshot(),smallsetDiagnosis:treeHashes(resolve(root,DIAG)),qa:treeHashes(resolve(root,QA))});
const execute=args=>new Promise((done,reject)=>{
    const exe=process.env.P54AB_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
        child=spawn(exe,['ml/train_staged_physical_development.py',...args],{cwd:root,windowsHide:true,
            env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
    let stdout='',stderr='';child.stdout.on('data',b=>{stdout+=b;process.stdout.write(b);});child.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});
    child.on('error',reject);child.on('close',code=>code===0?done(JSON.parse(stdout.trim().split('\n').at(-1))):reject(Error('P54AB Python failed '+code+' '+stderr.slice(-2500))));
});
export async function run(action){
    if(!['--prepare-only','--train','--verify-only'].includes(action))throw Error('usage --prepare-only | --train | --verify-only');
    const before=snapshot(),plan=await execute(['--prepare-only']),directory=resolve(root,plan.output),frozen=resolve(directory,'protected-before.json');
    if(action==='--prepare-only'){
        immutable(frozen,json(before));if(stable(snapshot())!==stable(before))throw Error('P54AB history drift during freeze');return plan;
    }
    if(!existsSync(frozen)||stable(read(frozen))!==stable(before))throw Error('P54AB protected history missing/changed');
    const result=await execute([action,plan.output]);if(stable(snapshot())!==stable(before))throw Error('P54AB old data/models/physics/web mutated');
    const report={version:'physical120-staged-preservation-p54ab-v1',protocolSHA256:plan.protocolSHA256,
        protectedSnapshotSHA256:digest(json(before)),oldDataLabelsPhysicsModelsAuditsAndWebUnchanged:true,
        newPhysicalRuns:0,testOpened:false,webModelReplaced:false,formalTrainingEligible:false};
    immutable(resolve(directory,'preservation-report.json'),json(report));
    immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json'].map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    if(process.argv.length!==3)throw Error('usage --prepare-only | --train | --verify-only');console.log(JSON.stringify(await run(process.argv[2])));
}catch(e){console.error(e.stack);process.exitCode=1;}}
