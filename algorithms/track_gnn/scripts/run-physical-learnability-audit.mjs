// P54-AH: saved-prediction audit only. Never constructs a model or physics world.
import {spawn} from 'node:child_process';
import {readFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';
import {snapshot} from './prepare-hard-ranking-gap-fill.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';
const code=['ml/physical_learnability_audit.py','ml/test_physical_learnability_audit.py','scripts/run-physical-learnability-audit.mjs'],
    geometry='output/hard-ranking-gap-fill/p54ag-v1/fc81b36f64720df1',
    run=(exe,args)=>new Promise(done=>{const p=spawn(exe,args,{cwd:root,windowsHide:true,env:{...process.env,PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'}});
        let stdout='',stderr='',error=null;p.stdout.on('data',b=>stdout+=b);p.stderr.on('data',b=>stderr+=b);
        p.on('error',e=>error=e.message);p.on('close',status=>done({status,stdout,stderr,error}));}),
    need=(v,m)=>{if(!v)throw Error('P54AH-'+m);};
try{
    const args=process.argv.slice(2);need(args.length===1&&['--audit','--verify-only'].includes(args[0]),'usage --audit | --verify-only');
    const startedAt=new Date().toISOString(),before=snapshot(),geometryBefore=treeHashes(resolve(root,geometry)),
        hashes=Object.fromEntries(code.map(f=>[f,digest(readFileSync(resolve(root,f)))])),
        python=process.env.P54AH_PYTHON??'C:/Users/jkmao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
    console.error('只读审计156条图和既有预测；不新增仿真、前向或训练。');
    const prepared=await run(python,['ml/physical_learnability_audit.py',args[0]]);need(prepared.status===0&&!prepared.error,prepared.stderr);
    const result=JSON.parse(prepared.stdout),[tests,replay]=await Promise.all([
        run(python,['-m','unittest','discover','-s','ml','-p','test_physical_learnability_audit.py','-v']),
        run(python,['ml/physical_learnability_audit.py','--verify-only'])]);
    need(tests.status===0&&!tests.error,tests.stderr);need(replay.status===0&&!replay.error,replay.stderr);
    const count=Number(tests.stderr.match(/Ran (\d+) tests/)?.[1]??0);need(count===30,'test-count');
    const preservation={protectedHistoryUnchanged:stable(before)===stable(snapshot()),
        newUnlabelledGeometryUnchanged:stable(geometryBefore)===stable(treeHashes(resolve(root,geometry))),
        auditCodeUnchanged:code.every(f=>digest(readFileSync(resolve(root,f)))===hashes[f]),
        reportByteReproduced:JSON.parse(replay.stdout).byteReproduced===true};
    need(Object.values(preservation).every(Boolean),'preservation');
    const report={version:'physical120-learnability-audit-QA-p54ah-v1',startedAt,finishedAt:new Date().toISOString(),
        ...result,unitAndFrozenEvidenceTests:count,...preservation,allChecksPassed:true,
        fullRepositoryRegressionRun:false,browserE2ERun:false,sourceHashes:hashes},
        output=resolve(root,'output/physical-learnability-audit-qa/p54ah-v1',startedAt.replaceAll(':','-').replace('.','-')),
        files={'verification-report.json':json(report),'audit.log':prepared.stdout+prepared.stderr,
            'unit-and-frozen-evidence-tests.log':tests.stdout+tests.stderr,'reproduction.log':replay.stdout+replay.stderr};
    mkdirSync(output,{recursive:true});
    for(const[f,b]of Object.entries(files))immutable(resolve(output,f),b);
    immutable(resolve(output,'output-manifest.json'),json({files:Object.fromEntries(Object.entries(files).map(([f,b])=>[f,digest(b)]))}));
    console.log(JSON.stringify(report,null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}
