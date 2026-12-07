import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const output=resolve(root,'output/gravity-start-coverage-supplement-v1');
const prior=resolve(root,'output/gravity-start-branch-supplement-v1');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const main=read(resolve(prior,'dataset-summary.json'));
const sources=Object.fromEntries(['short','paired','novel'].map(n=>[n,read(resolve(output,n+'-evidence.json'))]));
assert(Object.values(sources).every(r=>r.revision===revision));
assert.equal(main.protocol.revision,revision);
const files=Object.fromEntries(['train','validation','test'].map(split=>{
    const value=readFileSync(resolve(prior,split+'.jsonl'),'utf8');
    assert.equal(sha(value),main.files[split]);
    return [split,value];
}));
const existing=new Set(Object.values(files).flatMap(f=>f.trim().split(/\r?\n/)
    .flatMap(line=>JSON.parse(line).labels.filter(Boolean).map(x=>x.layout))));
const rows={short:[],paired:[],novel:[],'post-catch':[]};
const seen=new Set(existing);
const rowsByLayout=new Map(),rowsByChoice=new Map();
const asState=(plan,inventory)=>({inventory,entities:plan.entities.filter(e=>e.id!=='finish'),visits:plan.visits.slice(0,-1)});
function addCompleted(target,r,inventory,{short=false,extra={}}={}){
    const key=geometryKey(r.plan);
    assert.equal(key,r.layout);
    if(seen.has(key)||r.observation.status==='censored')return;
    seen.add(key);
    const reached=Number(r.observation.status==='success');
    const through=Number(r.observation.sourceExit_s!==null&&r.observation.witness.length===r.plan.visits.length-2);
    assert(!reached||through);
    const row={state:short?{...r.plan,inventory}:asState(r.plan,inventory),
        label:{layout:key,through,reached,time:r.observation.time_s,...extra}};
    rows[target].push(row);
    rowsByLayout.set(key,r);
}

const oldGroups=main.protocol.extras.flatMap(stock=>read(resolve(prior,'evidence',stock.join('-')+'.json')).groups);
const examples=[];
for(const group of oldGroups){
    for(const action of group.actions){
        for(const r of action.followup.evidence){
            if(r.observation.status==='censored'||!r.observation.witness.some(v=>v.id===r.flight.to))continue;
            addCompleted('post-catch',r,action.state.inventory,{extra:{confirmedSecondCatch:true}});
            if(r.observation.status==='failure'&&rowsByLayout.has(r.layout))
                examples.push({r,group,action});
        }
    }
}
for(const r of sources.short.samples){
    addCompleted('short',r,r.inventory,{short:true,extra:{blocks:r.plan.entities.length}});
}

const routeTime=a=>a.rows.find(r=>r.layout===a.best)?.observation.time_s??null;
function addBranch(category,parent,action){
    const id=sha(stable([geometryKey(parent),geometryKey(action.state),parent.inventory]));
    const time=routeTime(action);
    const eligible=action.confirmedCatch>0||action.count===12&&action.censored===0;
    if(!eligible)return;
    const row={category,parent,state:action.state,label:{layout:id,through:Number(action.confirmedCatch>0),
        reached:time!==null?1:null,time,continuationReached:time!==null?1:action.count===12&&action.censored===0?0:null}};
    const old=rowsByChoice.get(id);
    if(!old||(row.label.time??-1)>(old.label.time??-1))rowsByChoice.set(id,row);
}
const both=sources.paired.matched.filter(g=>g.actions.every(a=>a.count===12&&a.best));
const durationPairs=both.filter(g=>Math.abs(routeTime(g.actions[0])-routeTime(g.actions[1]))>=.02);
const pairedGroups=new Set();
for(const group of durationPairs){
    pairedGroups.add(stable([geometryKey(group.parent),group.parent.inventory]));
    for(const a of group.actions)addBranch('paired',group.parent,a);
}
for(const sample of sources.novel.expanded)addBranch('novel',sample.parent,sample.action);
for(const item of rowsByChoice.values()){
    if(!seen.has(item.label.layout)){
        seen.add(item.label.layout);rows[item.category].push(item);
    }
}
const picked={};
const count=(rows,condition)=>rows.filter(condition).length;
for(const [category,input] of Object.entries(rows)){
    const graphRows=groupGravityCandidates(input,{version:MULTIDROP_VERSION}).map(({graph,indices})=>{
        const first=input[indices[0]], state=first.state;
        const parentKey=first.parent?geometryKey(first.parent):sha(stable([state.visits.slice(0,-1),
            state.entities.filter(e=>e.id!==state.visits.at(-1).id)]));
        return {kind:category,parentKey,graph,labels:indices.map(i=>input[i].label)};
    });
    picked[category]=graphRows;
    if(graphRows.length)writeFileSync(resolve(output,category+'.jsonl'),graphRows.map(r=>JSON.stringify(r)).join('\n')+'\n');
}
const stats={
    short:Object.fromEntries([2,3].map(n=>[n,{total:count(rows.short,x=>x.label.blocks===n),
        passed:count(rows.short,x=>x.label.blocks===n&&x.label.reached===1)}])),
    paired:{comparisons:sources.paired.matched.length,bothPassed:both.length,durationPairs:durationPairs.length,
        groups:pairedGroups.size,activeOpeningGeometries:new Set(durationPairs.map(x=>geometryKey(x.parent))).size,
        middleFaster:durationPairs.filter(g=>routeTime(g.actions.find(a=>a.kind==='extend-middle'))>
            routeTime(g.actions.find(a=>a.kind==='drop-now'))).length,labels:rows.paired.length},
    postCatch:{missed:count(rows['post-catch'],x=>x.label.reached===0),passed:count(rows['post-catch'],x=>x.label.reached===1)},
    novel:{...sources.novel.counts,verifiedOpeningGeometries:new Set(sources.novel.expanded.map(r=>r.shape)).size,
        sourceAndReceiverPairs:[...new Set(sources.novel.expanded.map(r=>
            r.parent.visits.map(v=>r.parent.entities.find(e=>e.id===v.id).model).join('→')))].sort(),
        graphs:picked.novel.length,groupsWithAlternatives:picked.novel.filter(r=>r.labels.length>=2).length,
        labels:rows.novel.length,arrived:count(rows.novel,r=>r.label.reached===1)}
};
assert(stats.short[2].passed>0&&stats.short[3].passed>0);
assert(stats.paired.durationPairs>0);
assert(stats.postCatch.missed>0);
assert(stats.novel.labels>0);
for(const {category,record} of [
    {category:'two-block',record:sources.short.samples.find(r=>r.plan.entities.length===2&&r.observation.status==='success')},
    {category:'three-block',record:sources.short.samples.find(r=>r.plan.entities.length===3&&r.observation.status==='success')},
    {category:'novel-opening',record:sources.novel.expanded.find(r=>r.action.best)?.action.rows.find(r=>r.observation.status==='success')},
].filter(r=>r.record)){
    const r=record;
    const observation=await measureGravity(r,r.flight?{additionalLandingIds:[r.flight.to]}:{});
    assert.deepEqual(observation,r.observation,category+' replay');
}
const additions=Object.values(picked).flat(), labels=additions.flatMap(r=>r.labels);
assert.equal(new Set(labels.map(r=>r.layout)).size,labels.length);
files.train+=additions.map(r=>JSON.stringify(r)).join('\n')+'\n';
for(const [split,value] of Object.entries(files))writeFileSync(resolve(output,split+'.jsonl'),value);
stats.trainBefore=main.trainAfter;
stats.labelsAdded=labels.length;
stats.trainAfter=stats.trainBefore+labels.length;
stats.files=Object.fromEntries(Object.entries(files).map(([name,contents])=>[name,sha(contents)]));
writeFileSync(resolve(output,'dataset-summary.json'),JSON.stringify(stats,null,2)+'\n');
const pair=durationPairs[0];
const info=a=>routeTime(a).toFixed(4)+' 秒';
const lines=['# 三类跨层样本与 2～3 块短轨道','',
    '| 补样类型 | 结果 |',
    '|---|---|',
    '| 同开局的两个动作都能到 MK，且用时不同 | '+stats.paired.durationPairs+' 次配对（'+stats.paired.groups+' 组开局库存组合），新增 '+stats.paired.labels+' 条动作标签 |',
    '| 第二次接球后到达 MK 与未到达的对照 | 新纳入 '+stats.postCatch.missed+' 条未到 MK、'+stats.postCatch.passed+' 条到 MK 的轨道 |',
    '| 更换开局型号或朝向 | '+stats.novel.verifiedOpeningGeometries+' 种不同开局进入后续对照，新增 '+stats.novel.labels+' 条动作标签 |',
    '| 2 块短轨道 | '+stats.short[2].total+' 条，'+stats.short[2].passed+' 条通过 |',
    '| 3 块短轨道 | '+stats.short[3].total+' 条，'+stats.short[3].passed+' 条通过 |','',
    '两种接法都跑通的对照共享库存、开局与 12 次后续仿真预算，用时差至少 0.02 秒。样例库存额外件 '+pair.extra.join('、')+'，直接下落 '+info(pair.actions[0])+'，第二层加一块后下落 '+info(pair.actions[1])+'。',
    '新纳入的第二次接球后失败记录取自既有 Bullet 原始试验，已按完整布局去重。新开局后续验证涉及 '+stats.novel.sourceAndReceiverPairs.join('、')+'。',
    '短轨道按实际使用块数计入 MK 与支撑，使用 Bullet 重力 9.81 m/s²、零初速，并验证源出口与终点捕获。','',
    '联合训练集由 '+stats.trainBefore+' 条增至 '+stats.trainAfter+' 条。验证集和测试集的文件校验值一致。','',
    '[训练集](train.jsonl) · [详细统计](dataset-summary.json) · [配对仿真](paired-evidence.json) · [新开局](novel-evidence.json) · [短轨道](short-evidence.json)'];
writeFileSync(resolve(output,'result.md'),lines.join('\n')+'\n');
console.log(JSON.stringify(stats));

