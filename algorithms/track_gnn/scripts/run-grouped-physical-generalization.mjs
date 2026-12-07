// P54-AI: freeze first, then bounded TRAIN-only grouped comparison; no Rapier.
import {spawn} from 'node:child_process';
import {readFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';
import {snapshot} from './prepare-hard-ranking-gap-fill.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';
const code=['ml/grouped_physical_generalization.py','ml/test_grouped_physical_generalization.py','scripts/run-grouped-physical-generalization.mjs'],
    geometry='output/hard-ranking-gap-fill/p54ag-v1/fc81b36f64720df1',
    audit='ml/diagnostics/physical120-learnability-audit/p54ah-v1/91767a853e98687e',
    python=process.env.P54AI_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
    need=(v,m)=>{if(!v)throw Error('P54AI-'+m);},
    run=(args,progress=false)=>new Promise(done=>{const p=spawn(python,args,{cwd:root,windowsHide:true,
        env:{...process.env,PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1',PYTHONPATH:process.env.PYTHONPATH??'C:/pt312'}});
        let stdout='',stderr='',error=null;p.stdout.on('data',b=>stdout+=b);p.stderr.on('data',b=>{stderr+=b;if(progress)process.stderr.write(b);});
        p.on('error',e=>error=e.message);p.on('close',status=>done({status,stdout,stderr,error}));});
try{
    const args=process.argv.slice(2);need(args.length===1&&['--prepare-only','--train','--verify-only'].includes(args[0]),'usage --prepare-only | --train | --verify-only');
    const startedAt=new Date().toISOString(),before=snapshot(),geometryBefore=treeHashes(resolve(root,geometry)),auditBefore=treeHashes(resolve(root,audit)),
        hashes=Object.fromEntries(code.map(f=>[f,digest(readFileSync(resolve(root,f)))]));
    const prepared=await run(['ml/grouped_physical_generalization.py','--prepare-only']);need(prepared.status===0&&!prepared.error,prepared.stderr);
    process.stderr.write(prepared.stdout);
    const preflight=await run(['-m','unittest','discover','-s','ml','-p','test_grouped_physical_generalization.py','-v']);
    need(preflight.status===0&&!preflight.error,preflight.stderr);
    const count=Number(preflight.stderr.match(/Ran (\d+) tests/)?.[1]??0);need(count===23,'preflight-count');
    const executed=args[0]==='--prepare-only'?prepared:await run(['ml/grouped_physical_generalization.py',args[0]],true);
    need(executed.status===0&&!executed.error,executed.stderr);
    const result=JSON.parse(executed.stdout);
    const replay=args[0]==='--prepare-only'?null:await run(['ml/grouped_physical_generalization.py','--verify-only']);
    if(replay)need(replay.status===0&&!replay.error&&JSON.parse(replay.stdout).optimizerStepsThisInvocation===0,replay.stderr);
    const preservation={protectedHistoryUnchanged:stable(before)===stable(snapshot()),
        pendingGeometryUnchanged:stable(geometryBefore)===stable(treeHashes(resolve(root,geometry))),
        AHdiagnosticUnchanged:stable(auditBefore)===stable(treeHashes(resolve(root,audit))),
        newCodeUnchanged:code.every(f=>digest(readFileSync(resolve(root,f)))===hashes[f])};
    need(Object.values(preservation).every(Boolean),'preservation');
    const report={version:'train120-component-heldout-QA-p54ai-v1',startedAt,finishedAt:new Date().toISOString(),
        ...result,preflightTests:count,...preservation,completedPredictionReproduction:!!replay,allChecksPassed:true,
        fullRepositoryRegressionRun:false,browserE2ERun:false,sourceHashes:hashes},
        output=resolve(root,'output/grouped-physical-generalization-qa/p54ai-v1',startedAt.replaceAll(':','-').replace('.','-')),
        files={'verification-report.json':json(report),'preparation.log':prepared.stdout+prepared.stderr,
            'preflight-tests.log':preflight.stdout+preflight.stderr,'execution.log':executed.stdout+executed.stderr,
            'reproduction.log':replay?replay.stdout+replay.stderr:'not executed: preparation only\n'};
    mkdirSync(output,{recursive:true});for(const[f,b]of Object.entries(files))immutable(resolve(output,f),b);
    immutable(resolve(output,'output-manifest.json'),json({files:Object.fromEntries(Object.entries(files).map(([f,b])=>[f,digest(b)]))}));
    console.log(JSON.stringify(report,null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}
