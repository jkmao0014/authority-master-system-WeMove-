import {spawn} from 'node:child_process';import {readFileSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as priorSnapshot} from './run-staged-physical-development.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';import {pathToFileURL} from 'node:url';
export const EXPERIMENT='ml/experiments/observed-validation-development/p54ab-v1/e714fd3bd980ddb0',QA='output/staged-physical-development-qa/p54ab-v1/2026-10-24T01-50-42-697Z';
export const snapshot=()=>({historical:priorSnapshot(),stagedModels:treeHashes(resolve(root,EXPERIMENT)),qa:treeHashes(resolve(root,QA))});
const execute=args=>new Promise((done,reject)=>{
    const exe=process.env.P54AC_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
        child=spawn(exe,['ml/prepare_hard_ranking_coverage_plan.py',...args],{cwd:root,windowsHide:true,
            env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
    let stdout='',stderr='';child.stdout.on('data',b=>{stdout+=b;process.stdout.write(b);});child.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});
    child.on('error',reject);child.on('close',code=>code===0?done(JSON.parse(stdout.trim().split('\n').at(-1))):reject(Error('P54AC planning failed '+code+' '+stderr.slice(-2500))));
});
export async function run(action,directory){
    if(!['--prepare-only','--verify-only'].includes(action)||action==='--verify-only'&&!directory)throw Error('planning only: --prepare-only | --verify-only DIRECTORY');
    const before=snapshot(),result=await execute(action==='--prepare-only'?[action]:[action,directory]),output=resolve(root,result.output),frozen=resolve(output,'protected-before.json');
    if(action==='--prepare-only')immutable(frozen,json(before));
    if(!existsSync(frozen)||stable(read(frozen))!==stable(before)||stable(snapshot())!==stable(before))throw Error('P54AC protected history missing/changed');
    const report={version:'physical120-coverage-plan-preservation-p54ac-v1',protocolSHA256:result.protocolSHA256,protectedSnapshotSHA256:digest(json(before)),
        oldDataLabelsPhysicsModelsAndWebUnchanged:true,newCandidates:0,newPhysicalTrials:0,optimizerSteps:0,modelEvaluations:0,testOpened:false,formalTrainingEligible:false};
    immutable(resolve(output,'preservation-report.json'),json(report));
    immutable(resolve(output,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json'].map(f=>[f,digest(readFileSync(resolve(output,f)))]))}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const args=process.argv.slice(2);if(!(args.length===1&&args[0]==='--prepare-only'||args.length===2&&args[0]==='--verify-only'))throw Error('planning only: --prepare-only | --verify-only DIRECTORY');
    console.log(JSON.stringify(await run(args[0],args[1])));
}catch(e){console.error(e.stack);process.exitCode=1;}}
