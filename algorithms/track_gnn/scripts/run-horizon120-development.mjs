import { spawn } from 'node:child_process';
import { readFileSync,existsSync,mkdirSync } from 'node:fs';
import { resolve,relative,delimiter } from 'node:path';
import { root } from './run-balanced-physical-batch.mjs';
import { observedSourceProtectedSnapshot } from './prepare-horizon120-observed-source.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { json,digest,immutable,read } from './lib/physical-pilot-files.mjs';
import { stable } from './lib/horizon120-data-protocol.mjs';

const PYTHON=process.env.P54D_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const SOURCE='output/horizon120-observed-source/p54c-v1/949872d1c33dcf10';
const GRAPH='ml/data/horizon120-observed-graph/p54c-v1/6c508967c02659ba';
const QA='output/horizon120-observed-qa/p54c-v1/2026-10-23T00-31-18-635Z';
const env={...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)};
const execute=args=>new Promise((done,reject)=>{
    const child=spawn(PYTHON,['ml/train_horizon120_development.py',...args],{cwd:root,env,windowsHide:true});let stdout='',stderr='';
    child.stdout.on('data',b=>{stdout+=b.toString('utf8');process.stdout.write(b);});
    child.stderr.on('data',b=>{stderr+=b.toString('utf8');process.stderr.write(b);});
    child.on('error',reject);child.on('close',code=>code===0?done({stdout,stderr}):reject(Error('P54D Python failed '+code)));
});
const snapshot=()=>({historical:observedSourceProtectedSnapshot(),source:treeHashes(resolve(root,SOURCE)),
    graphs:treeHashes(resolve(root,GRAPH)),qa:treeHashes(resolve(root,QA))});

try{
    const args=process.argv.slice(2);
    if(args.length!==1||!['--prepare-only','--train','--verify-only'].includes(args[0]))throw Error('usage: --prepare-only | --train | --verify-only');
    const before=snapshot(),prepared=await execute(['--prepare-only']);
    const plan=JSON.parse(prepared.stdout.trim().split('\n').at(-1)),directory=resolve(root,plan.output);
    if(args[0]==='--prepare-only'){
        immutable(resolve(directory,'protected-before.json'),json(before));
    }else{
        const frozen=read(resolve(directory,'protected-before.json'));
        if(stable(before)!==stable(frozen))throw Error('P54D protected sources changed since freezing; refuse training');
        const finished=await execute([args[0]==='--train'?'--train':'--verify-only',plan.output]);
        if(stable(snapshot())!==stable(before))throw Error('P54D protected sources changed during training');
        const report={version:'horizon120-training-preservation-p54d-v1',protocolSHA256:plan.protocolSHA256,
            protectedSnapshotSHA256:digest(json(before)),historicalDataModelsLabelsSplitsSealedEnvelopesUnchanged:true,
            p54cSourcesGraphsAndQaUnchanged:true,testLabelDecryptions:0,newRapierRuns:0,webModelReplaced:false,formalTrainingEligible:false};
        immutable(resolve(directory,'preservation-report.json'),json(report));
        immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json']
            .map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
        console.log(JSON.stringify({preservationPassed:true,output:relative(root,directory).replaceAll('\\','/'),
            optimizerStepsThisInvocation:JSON.parse(finished.stdout.trim().split('\n').at(-1)).optimizerStepsThisInvocation}));
    }
}catch(error){console.error(error.stack);process.exitCode=1;}
