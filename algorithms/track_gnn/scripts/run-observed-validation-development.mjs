// P54-V: preserve all old models/data; new six-run protocol only, no web deployment.
import {spawn} from 'node:child_process';import {readFileSync,readdirSync,existsSync} from 'node:fs';import {resolve,delimiter} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';import {protectedSnapshot as priorProtected} from './prepare-observed-validation-graph.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';import {pathToFileURL} from 'node:url';
export const SOURCE='output/observed-validation-graph-source/p54u-v1/11916e4441433f5a',
    GRAPH='ml/data/observed-validation-graph/p54u-v1/9c65047325a2f4d3',QA='output/observed-validation-graph-qa/p54u-v1/2026-10-23T16-02-10-732Z';
export const snapshot=()=>({historical:priorProtected(),source:treeHashes(resolve(root,SOURCE)),graphs:treeHashes(resolve(root,GRAPH)),qa:treeHashes(resolve(root,QA)),
    oldExperiments:Object.fromEntries(readdirSync(resolve(root,'ml/experiments'),{withFileTypes:true}).filter(e=>e.isDirectory()&&e.name!=='observed-validation-development')
        .map(e=>[e.name,treeHashes(resolve(root,'ml/experiments',e.name))])),standardBuildSHA256:digest(readFileSync(resolve(root,'StandardBuild.html')))});
const execute=args=>new Promise((done,reject)=>{
    const exe=process.env.P54V_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
        child=spawn(exe,['ml/train_observed_validation_development.py',...args],{cwd:root,windowsHide:true,
            env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:['C:/pt312',process.env.PYTHONPATH].filter(Boolean).join(delimiter)}});
    let stdout='',stderr='';child.stdout.on('data',b=>{stdout+=b;process.stdout.write(b);});child.stderr.on('data',b=>{stderr+=b;process.stderr.write(b);});
    child.on('error',reject);child.on('close',code=>code===0?done(JSON.parse(stdout.trim().split('\n').at(-1))):reject(Error('P54V Python failed '+code+' '+stderr.slice(-2000))));
});
export async function run(action){
    if(!['--prepare-only','--train','--verify-only'].includes(action))throw Error('usage --prepare-only | --train | --verify-only');
    const before=snapshot(),plan=await execute(['--prepare-only']),directory=resolve(root,plan.output),protectedFile=resolve(directory,'protected-before.json');
    if(action==='--prepare-only'){
        immutable(protectedFile,json(before));if(stable(before)!==stable(snapshot()))throw Error('P54V history drift during freeze');return plan;
    }
    if(!existsSync(protectedFile)||stable(read(protectedFile))!==stable(before))throw Error('P54V freeze or protected sources missing/changed; refuse training');
    const result=await execute([action,plan.output]);if(stable(before)!==stable(snapshot()))throw Error('P54V protected data/model/web changed');
    const preservation={version:'observed-validation-development-preservation-p54v-v1',protocolSHA256:plan.protocolSHA256,
        protectedSnapshotSHA256:digest(json(before)),oldDataLabelsSplitsModelsAndWebUnchanged:true,testOpened:false,
        physicalRuns:0,webModelReplaced:false,formalTrainingEligible:false};
    immutable(resolve(directory,'preservation-report.json'),json(preservation));
    immutable(resolve(directory,'preservation-manifest.json'),json({files:Object.fromEntries(['protected-before.json','preservation-report.json'].map(f=>[f,digest(readFileSync(resolve(directory,f)))]))}));
    return {...result,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    if(process.argv.length!==3)throw Error('usage --prepare-only | --train | --verify-only');
    console.log(JSON.stringify(await run(process.argv[2])));
}catch(e){console.error(e.stack);process.exitCode=1;}}
