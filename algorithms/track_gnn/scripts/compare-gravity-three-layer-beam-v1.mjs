import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const output=resolve(process.argv[2]??resolve(root,'output/gravity-start-three-layer-beam-ablation'));
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const src=relative=>read(resolve(root,relative));
const two=src('output/gravity-start-dataset-v3/dataset-summary.json');
const three=src('output/gravity-start-three-layer-gnn-v2/dataset-summary.json');
const raw=[
    src('output/gravity-start-dataset-v3/bullet-samples.json'),
    src('output/gravity-start-dataset-v3/three-layer-pilot.json'),
    src('output/gravity-start-three-layer-v2/bullet-samples.json'),
];
assert([two,three,...raw].every(x=>x.physicsRevision===revision));
const keyOf=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
const usedStocks=new Set([
    ...Object.values(two.inventories).map(v=>keyOf(Object.entries(v.inventory).flatMap(([id,n])=>
        Array(n-1).fill(id.replace('.glb',''))))),
    ...raw.flatMap(r=>r.samples.map(row=>keyOf(row.extra))),
]);
const knownLayouts=new Set([two,three].flatMap(d=>Object.values(d.splits??d.split).flatMap(s=>s.layouts)));
const choices=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];
    if(!usedStocks.has(keyOf(extra)))choices.push(extra);
}
choices.sort((a,b)=>sha('20261130:'+keyOf(a)).localeCompare(sha('20261130:'+keyOf(b))));
const stocks=[];
for(const distinct of [1,2,3]){
    const batch=choices.filter(x=>new Set(x).size===distinct).slice(0,2);
    assert.equal(batch.length,2);
    stocks.push(...batch);
}
assert.equal(new Set(stocks.map(keyOf)).size,6);
const smoke=process.argv.includes('--smoke');
const suite={stocks:smoke?stocks.slice(0,1):stocks,seeds:smoke?[27]:[27,28],
    area:{cols:12,rows:12},beamWidth:6,budget:72,version:THREE_SEARCH_VERSION,physicsRevision:revision};
const names=['rules','two-only','joint'];
const modelFiles=Object.fromEntries(names.slice(1).map(arm=>[arm,
    resolve(root,'output/gravity-start-gcn-v2-ablation/models',arm,'model.pt')]));
const experiment={...suite,configuredArms:names,
    excludedStocks:usedStocks.size,
    geometryPolicySha256:sha(readFileSync(new URL('./lib/gravity-three-layer-search-v1.mjs',import.meta.url))),
    checkpoints:Object.fromEntries(Object.entries(modelFiles).map(([arm,file])=>[arm,sha(readFileSync(file))]))};
const signature=sha(stable(experiment));
mkdirSync(resolve(output,'rounds'),{recursive:true});
writeFileSync(resolve(output,'protocol.json'),JSON.stringify({...experiment,signature},null,2)+'\n');

const measured=new Map();
let calls=0;
async function measure(candidate,options){
    const {scheme,plan}=candidate;
    // The stock name and stock counts are validation metadata. The simulated pieces,
    // their identities, endpoints and launch conditions must match exactly.
    const signature=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,
        options,plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!measured.has(signature)){
        calls++;
        measured.set(signature,measureGravity(candidate,options).catch(err=>{measured.delete(signature);throw err;}));
    }
    return measured.get(signature);
}
const arms={},all=[];
try {
    for(const [arm,file] of Object.entries(modelFiles))arms[arm]=await startGravityRanker(file);
    for(const extra of suite.stocks){
        const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
        for(const model of extra)inventory[model]++;
        assert(!usedStocks.has(keyOf(extra)));
        for(const seed of suite.seeds){
            const results=await Promise.all(names.map(async arm=>{
                const path=resolve(output,'rounds',extra.join('-')+'-'+seed+'-'+arm+'.json');
                if(existsSync(path)){
                    const saved=read(path);
                    if(saved.signature===signature)return saved;
                }
                const result=await designGravityThreeLayer({inventory,area:suite.area,beamWidth:suite.beamWidth,
                    budget:suite.budget,seed},{ranker:arms[arm]??null,measure,concurrency:3});
                const value={signature,arm,extra,seed,...result,bestIsPreviouslyLabeled:result.best?knownLayouts.has(result.best.layout):null};
                assert.equal(value.evidence.length,value.simulations);
                assert.equal(new Set(value.evidence.map(x=>x.layout)).size,value.simulations);
                writeFileSync(path,JSON.stringify(value)+'\n');
                return value;
            }));
            all.push(...results);
            console.log(JSON.stringify(results.map(x=>({arm:x.arm,kit:x.extra,seed,simulated:x.simulations,
                passed:x.passes,caught:x.secondCatch,best:x.best?.time_s??null,phases:smoke?x.phases:undefined}))));
        }
    }
} finally {
    for(const model of Object.values(arms))model.close();
}
const summary=all.map(({evidence,best,...row})=>({...row,best:best?{layout:best.layout,time_s:best.time_s,blocks:best.blocks}:null}));
const armsSummary={};
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
for(const arm of names){
    const rounds=all.filter(r=>r.arm===arm),ok=rounds.filter(r=>r.best),byStock=new Map();
    for(const row of ok)byStock.set(keyOf(row.extra),Math.max(byStock.get(keyOf(row.extra))??0,row.best.time_s));
    const fastest=[...ok].sort((a,b)=>b.best.time_s-a.best.time_s)[0];
    if(fastest){
        const {best}=fastest;
        const repeat=await measureGravity(best,{additionalLandingIds:[best.flight.to]});
        assert.deepEqual(repeat,best.observation);
        writeFileSync(resolve(output,arm+'-best.json'),JSON.stringify(best.scheme,null,2)+'\n');
    }
    armsSummary[arm]={rounds:rounds.length,successfulRounds:ok.length,stocksWithSuccess:byStock.size,
        meanBest_s:mean(rounds.map(r=>r.best?.time_s??0)),
        meanBestPerStock_s:mean(suite.stocks.map(s=>byStock.get(keyOf(s))??0)),
        longest_s:fastest?.best.time_s??null,longestBlocks:fastest?.best.blocks??null,
        totalPasses:rounds.reduce((s,r)=>s+r.passes,0),allProbes:rounds.reduce((s,r)=>s+r.simulations,0),
        rankedActions:rounds.reduce((s,r)=>s+r.ranked,0),
        unresolved:rounds.reduce((s,r)=>s+r.unresolved,0),
        previouslyLabeledWinners:ok.filter(r=>r.bestIsPreviouslyLabeled).length};
}
const result={experiment,summary,arms:armsSummary,uniqueBulletRunsThisProcess:calls};
writeFileSync(resolve(output,'evaluation-result.json'),JSON.stringify(result,null,2)+'\n');

const lines=['# 三层零初速束搜索对照','',
    '每组从空白按端口生成合法放法，12 号静止释放、4 号接球。搜索第二层接法、自然落向第一层的接球法及第一层延伸。搜索入口独立于训练数据，既有方案仅用于事后核对布局重复情况。','',
    '每组测试 '+suite.stocks.length+' 套此前样本未使用的 16 块库存，种子 '+suite.seeds.join('、')+
    '，束宽 '+suite.beamWidth+'，每轮最多 '+suite.budget+' 次候选仿真。规则组按通道方向排序，两组 GCN 使用学习分数，三组均用 Bullet 观察筛选可继续扩展的轨道。',
    '相同几何和物理输入共用仿真观测，分别计入各组预算。未找到跑通轨道的轮次按 0 秒计入平均最长时间。','',
    '| 方法 | 找到通过方案的库存 | 成功轮次 | 通过候选数 | 仿真候选数 | 平均每轮最长 / 秒 | 全部轮次最长 / 秒 |',
    '|---|---:|---:|---:|---:|---:|---:|'];
const titles={'rules':'纯规则','two-only':'仅两层训练 GCN','joint':'两层＋三层联合训练 GCN'};
for(const name of names){
    const a=armsSummary[name],title=a.longest_s===null?titles[name]:'['+titles[name]+']('+name+'-best.json)';
    lines.push('| '+title+' | '+a.stocksWithSuccess+'/'+suite.stocks.length+' | '+a.successfulRounds+'/'+a.rounds+' | '+
        a.totalPasses+' | '+a.allProbes+' | '+a.meanBest_s.toFixed(3)+' | '+(a.longest_s?.toFixed(3)??'—')+' |');
}
lines.push('','| 新增库存积木 | 种子 | 纯规则最长 / 秒 | 仅两层 GCN 最长 / 秒 | 联合 GCN 最长 / 秒 |',
    '|---|---:|---:|---:|---:|');
for(const s of suite.stocks){
    for(const seed of suite.seeds){
        const seconds=names.map(n=>all.find(r=>r.arm===n&&r.seed===seed&&keyOf(r.extra)===keyOf(s))?.best?.time_s.toFixed(3)??'—');
        lines.push('| '+s.join('、')+' | '+seed+' | '+seconds.join(' | ')+' |');
    }
}
const auditPath=resolve(output,'audit.json');
if(existsSync(auditPath)&&read(auditPath).signature===signature){
    lines.push('','本次复核按 Bullet 实测时间重新选择每轮最佳方案，候选和仿真观测保持一致。[复核记录](audit.json)');
}
lines.push('','[实验配置](protocol.json) · [详细结果](evaluation-result.json)');
writeFileSync(resolve(output,'result.md'),lines.join('\n')+'\n');
console.log(JSON.stringify({arms:armsSummary,uniqueBulletRunsThisProcess:calls}));

