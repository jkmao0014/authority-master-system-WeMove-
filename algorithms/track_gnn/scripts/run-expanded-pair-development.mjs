import {spawn} from 'node:child_process';import {readFileSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';import {pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as previous} from './run-expanded-pair-supervision.mjs';import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';import {stable} from './lib/extended-scope-data-protocol.mjs';
export const INTERFACE='output/expanded-pair-supervision/p54ad-v1/599ed7a42f5e8ed2',QA='output/expanded-pair-supervision-qa/p54ad-v1/2026-10-24T02-49-25-358Z';
export const snapshot=()=>({history:previous(),interface:treeHashes(resolve(root,INTERFACE)),qa:treeHashes(resolve(root,QA))});
const execute=args=>new Promise((done,reject)=>{
    const child=spawn(process.env.P54AE_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
        ['ml/train_expanded_pair_development.py',...args],{cwd:root,windowsHide:true,env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
    let stdout='',stderr='';child.stdout.on('data',b=>stdout+=b);child.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});child.on('error',reject);
    child.on('close',code=>{if(code!==0)return reject(Error('P54AE Python failed '+code+' '+stderr.slice(-3000)));try{done(JSON.parse(stdout.trim().split('\n').at(-1)));}catch(e){reject(e);}});
});
export async function run(action){
    if(!['--prepare-only','--train','--verify-only'].includes(action))throw Error('usage --prepare-only | --train | --verify-only');
    const before=snapshot(),plan=await execute(['--prepare-only']),directory=resolve(root,plan.output),file=resolve(directory,'protected-before.json');
    if(action==='--prepare-only'){immutable(file,json(before));if(stable(before)!==stable(snapshot()))throw Error('P54AE history drift during freeze');return plan;}
    if(!existsSync(file)||stable(read(file))!==stable(before))throw Error('P54AE protected history changed');
    const result=await execute([action,plan.output]);if(stable(before)!==stable(snapshot()))throw Error('P54AE old data/physics/models/web mutated');
    immutable(resolve(directory,'preservation-report.json'),json({version:'physical120-expanded-pair-preservation-p54ae-v1',protocolSHA256:plan.protocolSHA256,
        protectedSnapshotSHA256:digest(json(before)),oldDataLabelsPhysicsModelsAndWebUnchanged:true,newPhysicalRuns:0,testOpened:false,webModelReplaced:false,formalTrainingEligible:false}));
    immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json'].map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{if(process.argv.length!==3)throw Error('usage --prepare-only | --train | --verify-only');console.log(JSON.stringify(await run(process.argv[2])));}catch(e){console.error(e.stack);process.exitCode=1;}}
