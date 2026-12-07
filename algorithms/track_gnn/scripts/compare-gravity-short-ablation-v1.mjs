import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'), output=resolve(root,'output');
const out=resolve(output,'gravity-start-short-ablation-v1');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const src=p=>read(resolve(output,p));
const offline=read(resolve(out,'offline-evaluation.json'));
const checkpoints={full:resolve(output,'gravity-start-gcn-full-v1/model.pt'),
    withoutShort:resolve(out,'without-short/model.pt')};
assert.equal(sha(readFileSync(checkpoints.full)),offline.protocol.fullCheckpointSha256);
assert.equal(sha(readFileSync(checkpoints.withoutShort)),offline.withoutShortCheckpointSha256);

const previousSearch=src('gravity-start-gcn-opening-v1/protocol.json');
const key=a=>a.map(Number).sort((a,b)=>a-b).join(',');
const fromInventory=stock=>Object.entries(stock).flatMap(([m,n])=>Array(n-1).fill(m.replace('.glb','')));
const excluded=new Set();
const exclude=extras=>{assert.equal(extras.length,3);excluded.add(key(extras));};
for(const name of ['gravity-start-gcn-opening-v1','gravity-start-three-layer-beam-ablation']){
    const snapshot=src(name+'/protocol.json');
    assert.equal(snapshot.physicsRevision,revision);
    snapshot.stocks.forEach(exclude);
}
const v3=src('gravity-start-dataset-v3/dataset-summary.json');
Object.values(v3.inventories).forEach(x=>exclude(fromInventory(x.inventory)));
for(const file of ['gravity-start-dataset-v3/bullet-samples.json','gravity-start-dataset-v3/three-layer-pilot.json',
    'gravity-start-three-layer-v2/bullet-samples.json'])
    src(file).samples.forEach(row=>exclude(row.extra));
src('gravity-start-opening-supplement-v1/dataset-summary.json').settings.extras.forEach(exclude);
src('gravity-start-branch-supplement-v1/dataset-summary.json').protocol.extras.forEach(exclude);
src('gravity-start-coverage-supplement-v1/paired-evidence.json').matched.forEach(r=>exclude(r.extra));
src('gravity-start-coverage-supplement-v1/novel-evidence.json').expanded.forEach(r=>exclude(r.extra));
for(const file of ['gravity-start-coverage-supplement-v1/short-evidence.json','gravity-start-success-supplement-v1/full-evidence.json'])
    src(file).samples.forEach(row=>exclude(fromInventory(row.inventory)));

const stockSeed='20261205';
const candidates=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];if(!excluded.has(key(extra)))candidates.push(extra);
}
candidates.sort((a,b)=>sha(stockSeed+':'+key(a)).localeCompare(sha(stockSeed+':'+key(b))));
const stocks=[2,3].flatMap(size=>candidates.filter(extra=>new Set(extra).size===size).slice(0,3));
assert.equal(stocks.length,6);
const settings={stocks,seeds:previousSearch.seeds,area:previousSearch.area,stockSeed,beamWidth:previousSearch.beamWidth,
    budget:previousSearch.budget,physicsRevision:revision,searchVersion:THREE_SEARCH_VERSION,excludedStocks:excluded.size,
    searchCodeSha256:sha(readFileSync(new URL('./lib/gravity-three-layer-search-v1.mjs',import.meta.url))),
    checkpoints:{full:offline.protocol.fullCheckpointSha256,withoutShort:offline.withoutShortCheckpointSha256}};
const signature=sha(stable(settings));
mkdirSync(resolve(out,'rounds'),{recursive:true});
writeFileSync(resolve(out,'search-protocol.json'),JSON.stringify({...settings,signature},null,2)+'\n');
console.log(JSON.stringify({stocks,existingStockCombinations:excluded.size,budget:settings.budget,seeds:settings.seeds}));

const memo=new Map();
let actualCalls=0;
function measure(row,options){
    const {scheme,plan}=row;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,
        options,plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(key)){
        actualCalls++;
        memo.set(key,measureGravity(row,options).catch(error=>{memo.delete(key);throw error;}));
    }
    return memo.get(key);
}
const models={},records=[],arms=Object.keys(checkpoints);
try{
    for(const arm of arms)models[arm]=await startGravityRanker(checkpoints[arm]);
    for(const extra of stocks){
        assert(!excluded.has(key(extra)));
        const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
        for(const n of extra)inventory[n]++;
        for(const seed of settings.seeds){
            const paired=await Promise.all(arms.map(async arm=>{
                const file=resolve(out,'rounds',extra.join('-')+'-'+seed+'-'+arm+'.json');
                if(existsSync(file)){
                    const saved=read(file);
                    if(saved.signature===signature)return saved;
                }
                let opening=null;
                const r=await designGravityThreeLayer({inventory,area:settings.area,budget:settings.budget,
                    beamWidth:settings.beamWidth,seed},{ranker:models[arm],measure,concurrency:4,
                    trace:event=>{if(event.phase==='opening')opening=event.candidates;}});
                assert.equal(opening.filter(x=>x.keptAt!==null).length,settings.beamWidth);
                assert(r.simulations<=settings.budget);
                assert.equal(r.evidence.length,r.simulations);
                if(r.best){
                    assert.equal(r.best.layout,geometryKey(r.best.plan));
                    assert.equal(r.best.time_s,Math.max(...r.evidence.filter(x=>x.observation.status==='success')
                        .map(x=>x.observation.time_s)));
                }
                const saved={signature,arm,extra,seed,opening,...r};
                writeFileSync(file,JSON.stringify(saved)+'\n');
                return saved;
            }));
            assert.deepEqual(paired[0].opening.map(e=>e.key).sort(),paired[1].opening.map(e=>e.key).sort());
            records.push(...paired);
            console.log(JSON.stringify(paired.map(x=>({arm:x.arm,extra,seed,secondCatch:x.secondCatch,
                successful:x.passes,best_s:x.best?.time_s??null,simulations:x.simulations}))));
        }
    }
}finally{
    for(const ranker of Object.values(models))ranker.close();
}
assert.equal(records.length,24);
const mean=a=>a.reduce((n,x)=>n+x,0)/a.length;
const summary={};
for(const arm of arms){
    const group=records.filter(r=>r.arm===arm);
    const completed=group.filter(r=>r.best);
    const longest=[...completed].sort((a,b)=>b.best.time_s-a.best.time_s)[0]?.best;
    if(longest){
        assert.deepEqual(await measureGravity(longest,{additionalLandingIds:[longest.flight.to]}),longest.observation);
        writeFileSync(resolve(out,arm+'-best.json'),JSON.stringify(longest.scheme,null,2)+'\n');
    }
    summary[arm]={
        rounds:group.length,successfulRounds:completed.length,
        inventoriesWithSuccess:new Set(completed.map(r=>key(r.extra))).size,
        successfulSecondCatchRounds:group.filter(r=>r.secondCatch>0).length,
        candidateSuccesses:group.reduce((a,r)=>a+r.passes,0),
        meanLongest_s:mean(group.map(r=>r.best?.time_s??0)),
        meanBestByStock_s:mean(stocks.map(s=>Math.max(0,...group.filter(r=>key(r.extra)===key(s)).map(r=>r.best?.time_s??0)))),
        longest_s:longest?.time_s??null,longestBlocks:longest?.blocks??null,
        chargedSimulations:group.reduce((a,r)=>a+r.simulations,0),
    };
}
const winners={full:0,withoutShort:0,ties:0};
const fmt=n=>n==null?'—':n.toFixed(4);
const pct=n=>n==null?'—':(n*100).toFixed(1)+'%';
const lines=['# 2～3 块短轨道样本的 GCN 消融对照','',
    '全量组使用 2,586 条训练样本，去短轨道组只移除 206 条 2～3 块样本。两组训练种子、模型结构、类别权重、训练轮数和验证集相同。','',
    '从空白搭建三层轨道，在 6 套未用于训练、验证或此前在线对照的库存上各跑 2 个搜索种子。两组候选生成、束宽 6、每轮 72 次候选仿真上限及 Bullet 配置相同。相同的物理输入共用观测，分别计入两组预算。','',
    '| 训练组 | 找到通过方案的库存 | 成功轮次 | 第二次接球通过轮次 | 每轮平均最长（秒） | 单条最长（秒） |',
    '|---|---:|---:|---:|---:|---:|'];
for(const arm of arms){
    const x=summary[arm];
    lines.push('| '+(arm==='full'?'全量':'去掉短轨道')+' | '+x.inventoriesWithSuccess+'/6 | '+x.successfulRounds+'/12 | '+
        x.successfulSecondCatchRounds+'/12 | '+fmt(x.meanLongest_s)+' | '+fmt(x.longest_s)+' |');
}
lines.push('','找不到通过方案的轮次按 0 秒计入平均。各组最长轨道复跑确认。','',
    '| 额外三块 | 搜索种子 | 全量最长（秒） | 去短轨道最长（秒） |','|---|---:|---:|---:|');
for(let i=0;i<records.length;i+=2){
    const [a,b]=records.slice(i,i+2);
    assert(a.arm==='full'&&b.arm==='withoutShort'&&a.seed===b.seed&&key(a.extra)===key(b.extra));
    const delta=(a.best?.time_s??0)-(b.best?.time_s??0);
    winners[delta>1e-9?'full':delta< -1e-9?'withoutShort':'ties']++;
    lines.push('| '+a.extra.join('、')+' | '+a.seed+' | '+fmt(a.best?.time_s)+' | '+fmt(b.best?.time_s)+' |');
}
lines.push('','## 原两层与三层测试集','',
    '| 测试集及指标 | 全量 | 去短轨道 |','|---|---:|---:|');
for(const layer of ['two','three']){
    const title=layer==='two'?'两层':'三层',a=offline.full[layer],b=offline.withoutShort[layer];
    lines.push('| '+title+' · 跑通判定平衡准确率 | '+pct(a.balancedAccuracy)+' | '+pct(b.balancedAccuracy)+' |',
        '| '+title+' · 两两排序准确率 | '+pct(a.observedPairAccuracy)+' | '+pct(b.observedPairAccuracy)+' |',
        '| '+title+' · 首选跑通 | '+a.top1SuccessCount+'/'+a.eligibleGroups+' | '+b.top1SuccessCount+'/'+b.eligibleGroups+' |');
}
lines.push('','本轮对照主要评估三层搜索效果，采用一组配对训练种子和六套留出库存。','',
    '[逐轮指标](search-result.json) · [原测试集指标](offline-evaluation.json) · [去短轨道权重](without-short/model.pt)');
writeFileSync(resolve(out,'result.md'),lines.join('\n')+'\n');
const perRound=records.map(({opening,evidence,best,...r})=>({...r,best:best?{layout:best.layout,time_s:best.time_s,blocks:best.blocks}:null}));
writeFileSync(resolve(out,'search-result.json'),JSON.stringify({settings,signature,summary,winners,perRound,actualBulletCalls:actualCalls},null,2)+'\n');
console.log(JSON.stringify({summary,winners,actualBulletCalls:actualCalls}));

