import {spawn} from 'node:child_process';import {readFileSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';import {pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as previous} from './run-hard-ranking-coverage-plan.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';import {stable} from './lib/extended-scope-data-protocol.mjs';
export const PLAN='output/hard-ranking-coverage-plan/p54ac-v1/6c95f353c362bb8d',QA='output/hard-ranking-coverage-plan-qa/p54ac-v1/2026-10-24T02-36-40-474Z';
export const snapshot=()=>({history:previous(),plan:treeHashes(resolve(root,PLAN)),qa:treeHashes(resolve(root,QA))});
export async function run(args){
    if(!(args.length===1&&args[0]==='--prepare-only'||args.length===2&&args[0]==='--verify-only'))throw Error('interface only: --prepare-only | --verify-only DIRECTORY');
    const before=snapshot(),result=await new Promise((done,reject)=>{
        const p=spawn(process.env.P54AD_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
            ['ml/prepare_expanded_pair_supervision.py',...args],{cwd:root,windowsHide:true,env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
        let stdout='',stderr='';p.stdout.on('data',b=>stdout+=b);p.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});p.on('error',reject);
        p.on('close',c=>{if(c!==0)return reject(Error('P54AD interface preparation failed '+stderr));try{done(JSON.parse(stdout.trim().split('\n').at(-1)));}catch(e){reject(e);}});
    }),out=resolve(root,result.output),file=resolve(out,'protected-before.json');
    if(args[0]==='--prepare-only')immutable(file,json(before));
    if(!existsSync(file)||stable(read(file))!==stable(before)||stable(before)!==stable(snapshot()))throw Error('P54AD protected history changed');
    immutable(resolve(out,'preservation-report.json'),json({version:'physical120-expanded-pair-preservation-p54ad-v1',protocolSHA256:result.protocolSHA256,
        protectedSnapshotSHA256:digest(json(before)),oldDataModelsPhysicsLabelsAndWebUnchanged:true,newTrainingRuns:0,newPhysicalTrials:0,optimizerSteps:0,formalTrainingEligible:false}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{console.log(JSON.stringify(await run(process.argv.slice(2))));}catch(e){console.error(e.stack);process.exitCode=1;}}
