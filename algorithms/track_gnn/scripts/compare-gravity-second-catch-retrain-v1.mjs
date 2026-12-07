import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {startGravityRanker,geometryKey} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'),output=resolve(root,'output');
const out=resolve(output,'gravity-start-gcn-second-catch-v1');
const read=p=>JSON.parse(readFileSync(resolve(out,p),'utf8'));
const offline=read('offline-evaluation.json'),fixed=read('fixed-prefix-test.json'),settings=read('test-protocol.json');
assert.deepEqual(settings,fixed.settings);
assert.equal(settings.revision,revision);
assert.equal(settings.trainSha256,offline.protocol.dataSha256.train);
const checkpoints={before:resolve(output,'gravity-start-gcn-full-v1/model.pt'),after:resolve(out,'model/model.pt')};
const snapshots={before:offline.protocol.beforeCheckpointSha256,after:offline.afterCheckpointSha256};
for(const [name,file] of Object.entries(checkpoints))assert.equal(sha(readFileSync(file)),snapshots[name]);
const names=Object.keys(checkpoints);
const runProtocol={...settings,checkpoints:snapshots,searchVersion:THREE_SEARCH_VERSION,
    libraries:Object.fromEntries(['gravity-three-layer-search-v1','two-layer-natural-drop','gravity-action-graph-v1']
        .map(name=>[name,sha(readFileSync(new URL('./lib/'+name+'.mjs',import.meta.url)))]))};
const signature=sha(stable(runProtocol));
writeFileSync(resolve(out,'comparison-protocol.json'),JSON.stringify({...runProtocol,signature},null,2)+'\n');
mkdirSync(resolve(out,'rounds'),{recursive:true});
const memo=new Map();
let simulations=0;
function measure(row,options){
    const {scheme,plan}=row;
    const k=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,options,
        plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(k)){
        simulations++;
        memo.set(k,measureGravity(row,options).catch(error=>{memo.delete(k);throw error;}));
    }
    return memo.get(k);
}
const byStock=x=>x.extra.join(',');
const inventoryOf=extra=>{
    const inv=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const n of extra)inv[n]++;
    return inv;
};
const models={},rounds=[],actionTests=[];
try{
    for(const name of names)models[name]=await startGravityRanker(checkpoints[name]);
    for(const group of fixed.groups){
        const choices=group.actions.filter(a=>a.passed!==null);
        assert(choices.length>=settings.trialSlots);
        const measured=await Promise.all(names.map(async name=>{
            const prediction=await models[name].score(choices.map(a=>({...a,parent:group.parent})));
            const ranked=choices.map((a,i)=>({key:a.key,passed:a.passed,score:prediction[i],tie:sha(a.key+'fixed-test')}))
                .sort((a,b)=>b.score-a.score||a.tie.localeCompare(b.tie));
            const kept=ranked.slice(0,settings.trialSlots);
            return [name,{keptPassed:kept.filter(x=>x.passed===1).length,topPassed:ranked[0].passed,ranked}];
        }));
        actionTests.push({extra:group.extra,parentKey:group.parentKey,family:group.family,
            candidates:choices.length,positives:choices.filter(a=>a.passed===1).length,...Object.fromEntries(measured)});
    }
    writeFileSync(resolve(out,'fixed-prefix-evaluation.json'),JSON.stringify({signature,groups:actionTests},null,2)+'\n');
    console.log(JSON.stringify({testedFixed:actionTests.length,realPositiveActions:actionTests.reduce((n,r)=>n+r.positives,0),
        passedInSlots:Object.fromEntries(names.map(name=>[name,actionTests.reduce((n,r)=>n+r[name].keptPassed,0)]))}));
    for(const extra of settings.stocks){
        const inventory=inventoryOf(extra);
        for(const seed of settings.seeds){
            const matched=await Promise.all(names.map(async name=>{
                const path=resolve(out,'rounds',extra.join('-')+'-'+seed+'-'+name+'.json');
                if(existsSync(path)){
                    const stored=JSON.parse(readFileSync(path,'utf8'));
                    if(stored.signature===signature)return stored;
                }
                let opening=null;
                const result=await designGravityThreeLayer({inventory,area:settings.area,budget:settings.budget,
                    beamWidth:settings.beamWidth,seed},{
                    landingPolicy:'fallback',ranker:models[name],measure,concurrency:4,
                    trace:event=>{if(event.phase==='opening')opening=event.candidates;},
                });
                assert(opening&&opening.length===24);
                assert(result.simulations<=settings.budget&&result.evidence.length===result.simulations);
                if(result.best){
                    assert.equal(geometryKey(result.best.plan),result.best.layout);
                    assert.equal(result.best.time_s,Math.max(...result.evidence.filter(r=>r.observation.status==='success')
                        .map(r=>r.observation.time_s)));
                }
                const mainPass=result.phases.some(x=>!x.phase.startsWith('recovery-')&&x.passed>0);
                const usedFallback=result.phases.some(x=>x.phase==='recovery-second-drop');
                const saved={signature,name,extra,seed,mainPass,usedFallback,opening,...result};
                writeFileSync(path,JSON.stringify(saved)+'\n');
                return saved;
            }));
            assert.deepEqual(matched[0].opening.map(x=>x.key).sort(),matched[1].opening.map(x=>x.key).sort());
            rounds.push(...matched);
            console.log(JSON.stringify(matched.map(r=>({extra,seed,name:r.name,
                mainPass:r.mainPass,fallback:r.usedFallback,secondCatch:r.secondCatch,best_s:r.best?.time_s??null}))));
        }
    }
}finally{
    for(const ranker of Object.values(models))ranker.close();
}
assert.equal(rounds.length,settings.stocks.length*settings.seeds.length*2);
const result={signature,runProtocol,actualPhysicalRuns:simulations,local:{},search:{}};
for(const name of names){
    result.local[name]={groups:actionTests.length,
        slots:actionTests.length*settings.trialSlots,hasPassedInSlots:actionTests.filter(r=>r[name].keptPassed>0).length,
        secondCatchInSlots:actionTests.reduce((n,r)=>n+r[name].keptPassed,0),
        topPassed:actionTests.filter(r=>r[name].topPassed===1).length};
    const r=rounds.filter(r=>r.name===name);
    const found=r.filter(r=>r.best);
    const best=[...found].sort((a,b)=>b.best.time_s-a.best.time_s)[0]?.best;
    if(best){
        const options={additionalLandingIds:[best.flight.to]};
        if(Object.hasOwn(best.observation,'dropPoint_mm'))options.inspectDropFrom=best.flight.from;
        assert.deepEqual(await measureGravity(best,options),best.observation);
        writeFileSync(resolve(out,name+'-best.json'),JSON.stringify(best.scheme,null,2)+'\n');
    }
    result.search[name]={trials:r.length,passingStocks:new Set(found.map(byStock)).size,passingRounds:found.length,
        mainPassingRounds:r.filter(x=>x.mainPass).length,usedRecovery:r.filter(x=>x.usedFallback).length,
        secondCatchRounds:r.filter(x=>x.secondCatch>0).length,
        mean_s:r.reduce((sum,row)=>sum+(row.best?.time_s??0),0)/r.length,best_s:best?.time_s??null,
        bestBlocks:best?.blocks??null,chargedSimulations:r.reduce((n,x)=>n+x.simulations,0)};
}
result.perRound=rounds.map(r=>({name:r.name,extra:r.extra,seed:r.seed,mainPass:r.mainPass,usedFallback:r.usedFallback,
    time_s:r.best?.time_s??null}));
writeFileSync(resolve(out,'comparison-result.json'),JSON.stringify(result,null,2)+'\n');

const before=result.search.before,after=result.search.after,a=result.local.before,b=result.local.after;
const fmt=x=>x==null?'—':x.toFixed(4);
const lines=['# 第二次接球补样重训对照','',
    '旧组使用 2,586 条训练样本，新组使用 2,826 条。训练结构、种子、类别权重、轮数和验证集相同，搜索均采用相同版本的弯槽生成与按落点补搜。','',
    '固定前缀从原三层留出接法中选取，共 '+actionTests.length+' 组，来自 '+new Set(actionTests.map(g=>g.parentKey)).size+' 个上层布局。两组在同一候选池里各选前 6 个，物理标签来自独立 Bullet 验证。','',
    '| 固定开局指标 | 补样前 | 重训后 |','|---|---:|---:|',
    '| 前 6 至少一个可行第二次接球 | '+a.hasPassedInSlots+'/'+a.groups+' | '+b.hasPassedInSlots+'/'+b.groups+' |',
    '| 前 6 中可行接球动作 | '+a.secondCatchInSlots+'/'+a.slots+' | '+b.secondCatchInSlots+'/'+b.slots+' |',
    '| 排第一的动作能接球出球 | '+a.topPassed+'/'+a.groups+' | '+b.topPassed+'/'+b.groups+' |','',
    '两组从空白搭建，在 6 套未用于训练、开发复盘或此前对照的库存上各跑 2 个搜索种子，束宽 6，单轮候选仿真上限 72 次。','',
    '| 从头搭建指标 | 补样前 | 重训后 |','|---|---:|---:|',
    '| 有通过路线的库存 | '+before.passingStocks+'/6 | '+after.passingStocks+'/6 |',
    '| 首轮搜索找到通过方案 | '+before.mainPassingRounds+'/12 | '+after.mainPassingRounds+'/12 |',
    '| 含补搜后的完整通过轮次 | '+before.passingRounds+'/12 | '+after.passingRounds+'/12 |',
    '| 进入补搜的轮次 | '+before.usedRecovery+'/12 | '+after.usedRecovery+'/12 |',
    '| 每轮平均最长（失败计 0） | '+fmt(before.mean_s)+' 秒 | '+fmt(after.mean_s)+' 秒 |',
    '| 最长运动时间 | '+fmt(before.best_s)+' 秒 | '+fmt(after.best_s)+' 秒 |','',
    '[权重](model/model.pt) · [固定前缀对照](fixed-prefix-evaluation.json) · [逐轮结果](comparison-result.json) · [原测试集](offline-evaluation.json)'];
writeFileSync(resolve(out,'result.md'),lines.join('\n')+'\n');
console.log(JSON.stringify({local:result.local,search:result.search}));

