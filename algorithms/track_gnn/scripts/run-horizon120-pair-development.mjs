import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve,delimiter } from 'node:path';
import { root } from './run-balanced-physical-batch.mjs';
import { observedSourceProtectedSnapshot } from './prepare-horizon120-observed-source.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { json,digest,immutable,read } from './lib/physical-pilot-files.mjs';
import { stable } from './lib/horizon120-data-protocol.mjs';

const python=process.env.P54E_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const env={...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)};
const snapshot=()=>({historical:observedSourceProtectedSnapshot(),
    source:treeHashes(resolve(root,'output/horizon120-observed-source/p54c-v1/949872d1c33dcf10')),
    graphs:treeHashes(resolve(root,'ml/data/horizon120-observed-graph/p54c-v1/6c508967c02659ba')),
    baseline:treeHashes(resolve(root,'ml/experiments/horizon120-development/p54d-v1/e87280997cad40e2')),
    baselineQa:treeHashes(resolve(root,'output/horizon120-training-qa/p54d-v1/2026-10-23T00-51-29-686Z')),
    baselineAnalysis:treeHashes(resolve(root,'output/horizon120-training-analysis/p54d-v1/f54c5abe987effb0'))});
const execute=args=>new Promise((done,reject)=>{
    const child=spawn(python,['ml/train_horizon120_pair_development.py',...args],{cwd:root,env,windowsHide:true});let stdout='';
    child.stdout.on('data',b=>{stdout+=b.toString('utf8');process.stdout.write(b);});
    child.stderr.on('data',b=>process.stderr.write(b));child.on('error',reject);
    child.on('close',code=>code===0?done(JSON.parse(stdout.trim().split('\n').at(-1))):reject(Error('P54E Python failed '+code)));
});
try{
    const args=process.argv.slice(2);
    if(args.length!==1||!['--prepare-only','--train','--verify-only'].includes(args[0]))throw Error('usage --prepare-only | --train | --verify-only');
    const before=snapshot(),prepared=await execute(['--prepare-only']),directory=resolve(root,prepared.output);
    if(args[0]==='--prepare-only')immutable(resolve(directory,'protected-before.json'),json(before));
    else{
        if(stable(before)!==stable(read(resolve(directory,'protected-before.json'))))throw Error('P54E protected inputs differ from preregistration');
        const result=await execute([args[0]==='--train'?'--train':'--verify-only',prepared.output]);
        if(stable(snapshot())!==stable(before))throw Error('P54E historical inputs mutated');
        immutable(resolve(directory,'preservation-report.json'),json({version:'horizon120-pair-preservation-p54e-v1',
            protocolSHA256:prepared.protocolSHA256,protectedSnapshotSHA256:digest(json(before)),
            historicalDataLabelsSplitsModelsSealedRecordsAndP54DUnchanged:true,testOpened:false,newRapierRuns:0,webModelReplaced:false,formalTrainingEligible:false}));
        immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json']
            .map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
        console.log(JSON.stringify({preservationPassed:true,output:prepared.output,optimizerStepsThisInvocation:result.optimizerStepsThisInvocation}));
    }
}catch(error){console.error(error.stack);process.exitCode=1;}
