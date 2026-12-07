import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravityThreeLayer,gravityThreeLayerOpenings,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {planScheme} from './lib/rendered-two-layer-plans-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const output=resolve(root,'output/gravity-start-gcn-opening-v1');
const old=resolve(root,'output/gravity-start-gcn-v2-ablation');
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const src=relative=>read(resolve(root,relative));
const two=src('output/gravity-start-dataset-v3/dataset-summary.json');
const three=src('output/gravity-start-three-layer-gnn-v2/dataset-summary.json');
const supplement=src('output/gravity-start-opening-supplement-v1/dataset-summary.json');
const previous=src('output/gravity-start-three-layer-beam-ablation/protocol.json');
assert([two,three,previous].every(x=>x.physicsRevision===revision));
assert.equal(supplement.settings.revision,revision);
const keyOf=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
const inventoryOf=extra=>{
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const model of extra)inventory[model]++;
    return inventory;
};
const original=['output/gravity-start-dataset-v3/bullet-samples.json',
    'output/gravity-start-dataset-v3/three-layer-pilot.json','output/gravity-start-three-layer-v2/bullet-samples.json'].map(src);
const excluded=new Set([...supplement.settings.extras.map(keyOf),...previous.stocks.map(keyOf),
    ...Object.values(two.inventories).map(v=>keyOf(Object.entries(v.inventory).flatMap(([id,n])=>
        Array(n-1).fill(id.replace('.glb',''))))),
    ...original.flatMap(table=>table.samples.map(row=>keyOf(row.extra)))]);
const eligible=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];
    if(!excluded.has(keyOf(extra)))eligible.push(extra);
}
const stockSeed=20261202;
eligible.sort((a,b)=>sha(stockSeed+':'+keyOf(a)).localeCompare(sha(stockSeed+':'+keyOf(b))));
const stocks=[1,2,3].flatMap((n,i)=>eligible.filter(x=>new Set(x).size===n).slice(0,[1,2,3][i]));
assert.equal(stocks.length,6);
const oldTrain=read(resolve(old,'models/joint/training-result.json'));
const newTrain=read(resolve(output,'model/training-result.json'));
const names=['before','after'];
const checkpoints={before:resolve(old,'models/joint/model.pt'),after:resolve(output,'model/model.pt')};
assert.equal(oldTrain.trainingSeed,newTrain.trainingSeed);
assert.equal(oldTrain.parameters,newTrain.parameters);
assert.equal(oldTrain.history.length,newTrain.history.length);
assert.equal(oldTrain.metrics.train.observedActions,1700);
assert.equal(newTrain.metrics.train.observedActions,1700+supplement.finalFound);
const settings={stocks,stockSeed,excludedStocks:excluded.size,seeds:previous.seeds,area:previous.area,
    beamWidth:previous.beamWidth,budget:previous.budget,searchVersion:THREE_SEARCH_VERSION,physicsRevision:revision,
    graphAndSearchSha256:sha(readFileSync(new URL('./lib/gravity-three-layer-search-v1.mjs',import.meta.url))),
    datasetSha256:supplement.files.train,trainingSeed:newTrain.trainingSeed,
    checkpoints:Object.fromEntries(names.map(n=>[n,sha(readFileSync(checkpoints[n]))]))};
assert.equal(settings.checkpoints.before,previous.checkpoints.joint);
const signature=sha(stable(settings));
mkdirSync(resolve(output,'rounds'),{recursive:true});
writeFileSync(resolve(output,'protocol.json'),JSON.stringify({...settings,signature},null,2)+'\n');
console.log(JSON.stringify({stockSelection:stocks,eligible:eligible.length,seeds:settings.seeds,budget:settings.budget}));
const {WTrack}=renderedCatalog();
const memo=new Map();
let actualRuns=0;
async function measure(candidate,options){
    const {scheme,plan}=candidate;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,
        options??{},plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(key)){
        actualRuns++;
        memo.set(key,measureGravity(candidate,options).catch(error=>{memo.delete(key);throw error;}));
    }
    return memo.get(key);
}
async function openingTruth(inventory){
    const candidates=gravityThreeLayerOpenings(inventory,settings.area),labels=[];
    assert.equal(candidates.length,24);
    for(let i=0;i<candidates.length;i+=8){
        labels.push(...await Promise.all(candidates.slice(i,i+8).map(async plan=>{
            const key=geometryKey(plan);
            const base=planScheme({...plan,id:'opening-test-'+key.slice(0,24),title:'验证三层开局'});
            const scheme=WTrack.validate({...base,finish:null,connections:[],
                ball:{radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05}});
            const observation=await measure({plan,scheme});
            const passed=observation.witness.some(w=>w.id===plan.visits[1].id);
            return {key,passed,undetermined:!passed&&observation.status==='censored'};
        })));
    }
    assert.equal(new Set(labels.map(r=>r.key)).size,24);
    assert(labels.some(r=>r.passed));
    return labels;
}
const models={},rounds=[];
try{
    for(const arm of names)models[arm]=await startGravityRanker(checkpoints[arm]);
    for(const extra of stocks){
        assert(!excluded.has(keyOf(extra)));
        const inventory=inventoryOf(extra),kitKey=extra.join('-');
        const sameStart=await openingTruth(inventory);
        const truth=new Map(sameStart.map(row=>[row.key,row]));
        for(const seed of settings.seeds){
            const measured=await Promise.all(names.map(async arm=>{
                const path=resolve(output,'rounds',kitKey+'-'+seed+'-'+arm+'.json');
                if(existsSync(path)){
                    const saved=read(path);
                    if(saved.signature===signature){assert.deepEqual(saved.openingTruth,sameStart);return saved;}
                }
                let opening=null;
                const run=await designGravityThreeLayer({inventory,area:settings.area,budget:settings.budget,
                    beamWidth:settings.beamWidth,seed},{
                    ranker:models[arm],measure,concurrency:4,
                    trace:stage=>{if(stage.phase==='opening')opening=stage.candidates;},
                });
                assert(opening&&opening.length===truth.size);
                assert(opening.every(x=>truth.has(x.key)));
                const retained=opening.filter(c=>c.keptAt!==null);
                assert.equal(retained.length,settings.beamWidth);
                const validated=retained.filter(c=>truth.get(c.key).passed).length;
                const ranks=opening.filter(c=>truth.get(c.key).passed).map(c=>c.rank);
                const row={signature,arm,extra,seed,retainedViable:validated,bestViableRank:Math.min(...ranks),
                    openingTruth:sameStart,opening,...run};
                if(run.best){
                    assert.equal(run.best.time_s,Math.max(...run.evidence.filter(x=>x.observation.status==='success')
                        .map(x=>x.observation.time_s)));
                }
                writeFileSync(path,JSON.stringify(row)+'\n');
                return row;
            }));
            rounds.push(...measured);
            console.log(JSON.stringify(measured.map(row=>({extra,seed,arm:row.arm,openingHits:row.retainedViable,
                secondCatch:row.secondCatch,best_s:row.best?.time_s??null,simulations:row.simulations}))));
        }
    }
}finally{
    for(const model of Object.values(models))model.close();
}
assert.equal(rounds.length,stocks.length*settings.seeds.length*names.length);
const mean=a=>a.reduce((n,v)=>n+v,0)/a.length;
const summaries={};
for(const arm of names){
    const scored=rounds.filter(r=>r.arm===arm);
    const found=scored.filter(r=>r.best);
    const best=[...found].sort((a,b)=>b.best.time_s-a.best.time_s)[0];
    if(best){
        const repeated=await measureGravity(best.best,{additionalLandingIds:[best.best.flight.to]});
        assert.deepEqual(repeated,best.best.observation);
        writeFileSync(resolve(output,arm+'-best.json'),JSON.stringify(best.best.scheme,null,2)+'\n');
    }
    summaries[arm]={
        rounds:scored.length,withViableOpening:scored.filter(r=>r.retainedViable>0).length,
        avgRetainedViable:mean(scored.map(r=>r.retainedViable)),
        avgBestViableRank:mean(scored.map(r=>r.bestViableRank)),
        reachingSecondCatch:scored.filter(r=>r.secondCatch>0).length,
        stocksWithSuccess:new Set(found.map(r=>keyOf(r.extra))).size,
        successfulRounds:found.length,meanLongest_s:mean(scored.map(r=>r.best?.time_s??0)),
        best_s:best?.best.time_s??null,bestBlocks:best?.best.blocks??null,
        chargedSimulations:scored.reduce((n,r)=>n+r.simulations,0),
    };
}
const details=rounds.map(({best,openingTruth,opening,evidence,...row})=>({...row,
    best:best?{layout:best.layout,time_s:best.time_s,blocks:best.blocks}:null}));
const outputJson={settings,signature,summary:summaries,details,actualBulletCalls:actualRuns,
    training:{before:oldTrain.metrics.test,after:newTrain.metrics.test}};
writeFileSync(resolve(output,'evaluation-result.json'),JSON.stringify(outputJson,null,2)+'\n');
const lines=['# GCN 开局补样后重训与搜索对照','',
    '补样前后都使用同版标准 GCN、训练种子 '+newTrain.trainingSeed+'、同一验证集、相同类别权重和 '+newTrain.history.length+' 轮训练。训练数据从 1,700 条增至 1,892 条。新增样本按第一次接球的观测训练，终点未验证时忽略终点和时间损失。','',
    '每组从空白搭建，在 6 套未参与训练、验证或上轮搜索对照的库存上，使用相同的 2 个搜索种子。束宽 '+settings.beamWidth+'，每轮最多 '+settings.budget+' 次候选仿真。另用同一 Bullet 配置验证每套库存的 24 个开局，记录模型保留了几个可行开局。相同的物理输入复用观测，按各组各自预算计数。','',
    '| 模型 | 平均保留可行开局数 / 6 | 第二次接球成功轮次 | 找到跑通方案的库存 | 成功轮次 | 每轮平均最长 / 秒 | 单条最长 / 秒 |','|---|---:|---:|---:|---:|---:|---:|'];
for(const arm of names){
    const s=summaries[arm];
    lines.push('| '+(arm==='before'?'补样前':'补样后')+' | '+s.avgRetainedViable.toFixed(2)+' | '+s.reachingSecondCatch+'/'+s.rounds+' | '+
        s.stocksWithSuccess+'/'+stocks.length+' | '+s.successfulRounds+'/'+s.rounds+' | '+s.meanLongest_s.toFixed(4)+' | '+
        (s.best_s?.toFixed(4)??'—')+' |');
}
lines.push('','平均最长时间对失败轮计 0 秒。两种模型的最佳方案已复跑。','',
    '| 额外 3 块积木 | 种子 | 可行开局数（补样前 → 补样后） | 最长时间（补样前 → 补样后，秒） |','|---|---:|---:|---:|');
for(let i=0;i<rounds.length;i+=2){
    const [a,b]=rounds.slice(i,i+2);
    lines.push('| '+a.extra.join('、')+' | '+a.seed+' | '+a.retainedViable+' → '+b.retainedViable+' | '+
        (a.best?.time_s.toFixed(4)??'—')+' → '+(b.best?.time_s.toFixed(4)??'—')+' |');
}
lines.push('','[新模型权重](model/model.pt) · [训练指标](model/training-result.json) · [搜索记录](evaluation-result.json)');
if(summaries.after.best_s!==null)lines.push('','[补样后最佳方案](after-best.json)');
writeFileSync(resolve(output,'result.md'),lines.join('\n')+'\n');
console.log(JSON.stringify(summaries));

