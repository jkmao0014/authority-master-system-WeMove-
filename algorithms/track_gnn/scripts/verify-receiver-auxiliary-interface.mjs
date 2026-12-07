import {spawn} from 'node:child_process';
import {readFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';
import {protectedSnapshot} from './analyze-receiver-evidence-plan.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';

const need=(v,m)=>{if(!v)throw Error('P54AL-QA-'+m);};
const python=process.env.P54AL_PYTHON??'C:\\Users\\jkmao\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe';
const run=args=>new Promise(done=>{
    const p=spawn(python,args,{cwd:root,windowsHide:true,env:{...process.env,PYTHONPATH:process.env.PYTHONPATH??'C:\\pt312',PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'}});
    let stdout='',stderr='',error=null;p.stdout.on('data',b=>stdout+=b);p.stderr.on('data',b=>stderr+=b);
    p.on('error',e=>error=e.message);p.on('close',status=>done({status,stdout,stderr,error}));
});
const snapshot=()=>({history:protectedSnapshot(),ak:treeHashes(resolve(root,'output/receiver-evidence-curve-plan/p54ak-v1/efb6391469da374e')),
    standardBuild:digest(readFileSync(resolve(root,'StandardBuild.html')))});
try{
    need(process.argv.length===2,'no-arguments');
    const startedAt=new Date().toISOString(),before=snapshot();
    const tests=await run(['-m','unittest','discover','-s','ml','-p','test_receiver_auxiliary_interface.py','-v']);
    need(tests.status===0&&!tests.error,'interface-tests:'+tests.stdout+tests.stderr);
    const count=Number((tests.stdout+tests.stderr).match(/Ran (\d+) tests?/)?.[1]??0);
    need(count===31,'31-interface-tests');
    console.error('辅助标签与静态输入隔离测试通过；核验三折梯度、原接口回归和完整复现。');
    const prepared=await run(['ml/receiver_auxiliary_interface.py','--prepare']);
    need(prepared.status===0&&!prepared.error,prepared.stdout+prepared.stderr);
    const generated=JSON.parse(prepared.stdout),dataBefore=treeHashes(resolve(root,generated.output));
    const replay=await run(['ml/receiver_auxiliary_interface.py','--verify-only']);
    need(replay.status===0&&!replay.error,replay.stdout+replay.stderr);
    const related=await run(['-m','unittest','discover','-s','ml','-p','test_grouped_physical_generalization.py','-v']);
    need(related.status===0&&!related.error,'related:'+related.stdout+related.stderr);
    const relatedCount=Number((related.stdout+related.stderr).match(/Ran (\d+) tests?/)?.[1]??0);
    const refusal=await run(['ml/receiver_auxiliary_interface.py','--train']);
    const guards={byteReproduced:JSON.parse(replay.stdout).byteReproduced,
        trainingCLIRefused:refusal.status!==0&&refusal.stderr.includes('usage:'),
        protectedHistoryUnchanged:stable(before)===stable(snapshot()),
        artifactsUnchanged:stable(dataBefore)===stable(treeHashes(resolve(root,generated.output)))};
    need(Object.values(guards).every(Boolean),'guards');
    const report={version:'receiver-auxiliary-interface-QA-p54al-v1',startedAt,finishedAt:new Date().toISOString(),
        ...generated,...guards,interfaceTests:count,relatedTests:relatedCount,totalTests:count+relatedCount,
        allChecksPassed:true,fullRepositoryRegressionRun:false,browserE2ERun:false};
    const out=resolve(root,'output/receiver-auxiliary-interface-qa/p54al-v1',startedAt.replaceAll(':','-').replace('.','-'));
    const files={'verification-report.json':json(report),'interface-tests.log':tests.stdout+tests.stderr,
        'related-tests.log':related.stdout+related.stderr,'reproduce.log':replay.stdout+replay.stderr,
        'prepare.log':prepared.stdout+prepared.stderr,'training-refusal.log':refusal.stdout+refusal.stderr};
    mkdirSync(out,{recursive:true});for(const[n,b]of Object.entries(files))immutable(resolve(out,n),b);
    immutable(resolve(out,'output-manifest.json'),json({files:Object.fromEntries(Object.entries(files).map(([n,b])=>[n,digest(b)]))}));
    console.log(JSON.stringify({...report,qaOutput:out},null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}
