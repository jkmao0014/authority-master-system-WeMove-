import {spawn} from 'node:child_process';
import {readFileSync,mkdirSync} from 'node:fs';import {resolve} from 'node:path';
import {root} from './run-balanced-physical-batch.mjs';
import {analyze,protectedSnapshot} from './analyze-receiver-evidence-plan.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {read,json,digest,immutable} from './lib/physical-pilot-files.mjs';
import {stable} from './lib/extended-scope-data-protocol.mjs';
const need=(v,m)=>{if(!v)throw Error('P54AK-QA-'+m);},
    run=(args,extra={})=>new Promise(done=>{const p=spawn(process.execPath,args,{cwd:root,windowsHide:true,env:{...process.env,...extra,
        NODE_OPTIONS:((process.env.NODE_OPTIONS??'')+' --experimental-loader=./tests/helpers/readonly-rapier-loader.mjs').trim()}});let stdout='',stderr='',error=null;
        p.stdout.on('data',b=>stdout+=b);p.stderr.on('data',b=>stderr+=b);p.on('error',e=>error=e.message);p.on('close',status=>done({status,stdout,stderr,error}));});
try{
    need(process.argv.length===2,'no arguments');
    const pure=await run(['--test','tests/receiver-evidence-plan.test.mjs'],{P54AK_PURE_ONLY:'1'});
    need(pure.status===0&&!pure.error,'pure-preflight:'+pure.stdout+pure.stderr);
    const startedAt=new Date().toISOString(),before=protectedSnapshot(),
        generated=analyze(),directory=generated.output,dataBefore=treeHashes(resolve(root,directory));
    console.error('40条已保存轨迹重放已完成；核对测试、完整复现和物理世界构造守卫。');
    const[tests,replay,refusal,guard]=await Promise.all([
        run(['--test','tests/receiver-evidence-plan.test.mjs','tests/landing-gate-diagnosis.test.mjs','tests/landing-gate-saved-results.test.mjs'],{P54AK_DIRECTORY:directory}),
        run(['scripts/analyze-receiver-evidence-plan.mjs','--verify-only']),
        run(['scripts/analyze-receiver-evidence-plan.mjs','--run']),
        run(['--input-type=module','-e',"import {World} from './src/rapier.es.js';try{new World({x:0,y:0,z:0});process.exitCode=1;}catch(e){if(e.message!=='P54T-QA-world-disabled')throw e;console.log('world-construction-refused');}"])]);
    const tap=tests.stdout+tests.stderr,count=k=>Number(tap.match(new RegExp('\\n# '+k+' (\\d+)'))?.[1]??0);
    need(tests.status===0&&count('tests')===61&&count('pass')===61&&!count('fail')&&!count('skipped'),'61-tests:'+tap.slice(-2000));
    need(replay.status===0&&!replay.error,replay.stderr);const reproduced=JSON.parse(replay.stdout);
    const guards={all40ReplayByteReproduced:reproduced.byteReproduced===true,
        executionCLIRefused:refusal.status!==0&&refusal.stderr.includes('usage --analyze | --verify-only'),
        physicsWorldProbeRefused:guard.status===0&&guard.stdout.includes('world-construction-refused')&&guard.stderr.includes('P54T-FORBIDDEN-WORLD-CONSTRUCTION'),
        noAnalysisWorldConstruction:[tests,replay,refusal].every(r=>!(r.stdout+r.stderr).includes('P54T-FORBIDDEN-WORLD-CONSTRUCTION')),
        protectedHistoryUnchanged:stable(before)===stable(protectedSnapshot()),
        artifactsUnchanged:stable(dataBefore)===stable(treeHashes(resolve(root,directory)))};
    need(Object.values(guards).every(Boolean),'guards');
    const p=read(resolve(root,directory,'protocol.json'));for(const[f,h]of Object.entries({...p.sourceHashes,...p.extraHashes}))need(digest(readFileSync(resolve(root,f)))===h,'source-drift');
    const report={version:'receiver-evidence-curve-plan-QA-p54ak-v1',startedAt,finishedAt:new Date().toISOString(),...generated,
        nodeTests:61,newNodeTests:31,relatedNodeTests:30,...guards,allChecksPassed:true,fullRepositoryRegressionRun:false,browserE2ERun:false},
        output=resolve(root,'output/receiver-evidence-curve-plan-qa/p54ak-v1',startedAt.replaceAll(':','-').replace('.','-')),
        files={'verification-report.json':json(report),'node-tests.log':tap,'complete-replay.log':replay.stdout+replay.stderr,
            'execution-refusal.log':refusal.stdout+refusal.stderr,'world-guard.log':guard.stdout+guard.stderr};
    mkdirSync(output,{recursive:true});for(const[f,b]of Object.entries(files))immutable(resolve(output,f),b);
    immutable(resolve(output,'output-manifest.json'),json({files:Object.fromEntries(Object.entries(files).map(([f,b])=>[f,digest(b)]))}));
    console.log(JSON.stringify(report,null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}
