import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {groupGravityCandidates,geometryKey,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const output=resolve(process.argv[2]??resolve(root,'output/gravity-start-three-layer-gnn-v2'));
const inputs=['output/gravity-start-dataset-v3/three-layer-pilot.json','output/gravity-start-three-layer-v2/bullet-samples.json'];
const twoLayer=resolve(root,'output/gravity-start-dataset-v3');
const snapshots=inputs.map(path=>{
    const buffer=readFileSync(resolve(root,path));
    const data=JSON.parse(buffer);
    assert.equal(data.physicsRevision,revision);
    return {path,sha256:sha(buffer),samples:data.samples};
});
const previous=JSON.parse(readFileSync(resolve(twoLayer,'dataset-summary.json'),'utf8'));
const twoLayerLayouts=new Set(Object.values(previous.split).flatMap(split=>split.layouts));
const layoutKeys=new Set(), families=new Map(), censored=[];
const getBody=(plan,id)=>plan.entities.find(e=>e.id===id);
const height=(plan,visit)=>getBody(plan,visit.id).center_mm[2];
for(const {samples} of snapshots){
    for(const row of samples){
        const {plan,flight,observation,scheme}=row;
        assert.equal(scheme.ball.initial_speed_mps,0);
        const layout=geometryKey(plan);
        assert.equal(row.layout,layout);
        assert(!layoutKeys.has(layout)&&!twoLayerLayouts.has(layout),'duplicate layout');
        layoutKeys.add(layout);
        assert(['censored','success','failure'].includes(observation.status));
        if(observation.status==='censored'){censored.push(layout);continue;}
        const visits=plan.visits.slice(0,-1);
        const transition=visits.flatMap((visit,i)=>i&&height(plan,visits[i-1])-height(plan,visit)===48?[i]:[]);
        assert.equal(transition.length,2);
        assert.equal(transition[0],1);
        const drop=transition[1];
        assert.equal(visits[drop-1].id,flight.from);
        assert.equal(visits[drop].id,flight.to);
        assert.deepEqual([...new Set(plan.entities.map(e=>e.center_mm[2]))].sort((a,b)=>a-b),[24,72,120]);
        const inventory=Object.fromEntries(scheme.kit.data.items.map(v=>[v.definition.model_id.slice(9),v.quantity]));
        assert(Object.values(inventory).every(n=>n>=1));
        assert.equal(Object.values(inventory).reduce((a,b)=>a+b,0),16);
        assert.equal(inventory['1'],1);assert.equal(inventory.MK,1);

        // Keep the whole upper route in one split even when orientations,
        // supports, first-layer catchers or the remaining track are changed.
        const upper=visits.slice(0,drop).map(v=>getBody(plan,v.id).model);
        const family=upper.join('→');
        const state={entities:plan.entities.filter(e=>e.id!=='finish'),visits,inventory};
        const tail=visits.at(-1),prefix=visits.slice(0,-1);
        const parent={visits:prefix,entities:prefix.some(v=>v.id===tail.id)?state.entities:state.entities.filter(e=>e.id!==tail.id)};
        const parentKey=geometryKey(parent);
        const reached=Number(observation.status==='success');
        const through=Number(observation.witness.length===visits.length-1);
        assert(!reached||(through&&observation.time_s>0));
        const label={layout,reached,through,time:observation.time_s};
        const record={state,label,parentKey,drop,family,extra:row.extra};
        if(!families.has(family))families.set(family,[]);
        families.get(family).push(record);
    }
}

const names=['train','validation','test'];
const targets=[.70,.15,.15];
const groups=[...families].map(([id,rows])=>({id,rows,total:rows.length,positive:rows.filter(r=>r.label.reached).length}))
    .sort((a,b)=>b.total-a.total||a.id.localeCompare(b.id));
const total=groups.reduce((n,g)=>n+g.total,0),positives=groups.reduce((n,g)=>n+g.positive,0);
const distribution=names.map(()=>({n:0,positive:0,positiveGroups:0}));
let best=null;
function choose(index,assignment){
    if(index===groups.length){
        if(distribution.some(s=>s.positive===0||s.positive===s.n)||distribution[0].positiveGroups<3)return;
        const error=distribution.reduce((score,s,i)=>
            score+(s.n/total-targets[i])**2+(s.positive/positives-targets[i])**2,0);
        // On equally balanced splits keep the larger evaluation partition for testing.
        const tie=distribution[2].n;
        if(!best||error<best.error-1e-12||(Math.abs(error-best.error)<1e-12&&tie>best.tie))
            best={error,tie,assignment:[...assignment]};
        return;
    }
    const row=groups[index];
    for(const [i,s] of distribution.entries()){
        s.n+=row.total;
        s.positive+=row.positive;
        s.positiveGroups+=Number(row.positive>0);
        assignment.push(i);
        choose(index+1,assignment);
        assignment.pop();
        s.n-=row.total;s.positive-=row.positive;s.positiveGroups-=Number(row.positive>0);
    }
}
choose(0,[]);
assert(best,'could not form independent three-layer splits');
const splitRows=names.map((_,i)=>groups.filter((_,j)=>best.assignment[j]===i).flatMap(g=>g.rows));
for(const key of ['family','parentKey']){
    const seen=new Set();
    for(const rows of splitRows){
        for(const value of new Set(rows.map(r=>r[key]))){
            assert(!seen.has(value),'split overlap: '+key);
            seen.add(value);
        }
    }
}

mkdirSync(output,{recursive:true});
const splits={};
const inventoryKey=r=>stable(r.extra);
const developmentStock=new Set(splitRows.slice(0,2).flat().map(inventoryKey));
for(const [i,rows] of splitRows.entries()){
    const name=names[i],buckets=new Map(),encoded=[];
    for(const row of rows){
        const {state}=row;
        const key=stable([row.parentKey,state.inventory,state.visits.slice(0,-1).map(v=>v.id)]);
        if(!buckets.has(key))buckets.set(key,[]);
        buckets.get(key).push(row);
    }
    for(const raw of buckets.values()){
        for(const {graph,indices} of groupGravityCandidates(raw,{version:MULTIDROP_VERSION})){
            const labels=indices.map(i=>raw[i].label);
            const trackPredecessor=new Map(graph.edges.filter(e=>[2,4,6].includes(e[2]))
                .map(([from,to,type])=>[to,{from,type}]));
            for(const [j,index] of indices.entries()){
                const row=raw[index];
                let node=graph.choices[j];
                for(let k=row.state.visits.length-1;k>0;k--){
                    const edge=trackPredecessor.get(node);
                    assert(edge);
                    const expected=k===1?4:k===row.drop?6:2;
                    assert.equal(edge.type,expected);
                    assert.deepEqual(graph.nodes[node].slice(-2),[Number(expected===4),Number(expected===6)]);
                    assert(graph.edges.some(([from,to,type])=>from===node&&to===edge.from&&type===expected+1));
                    node=edge.from;
                }
            }
            encoded.push({parentKey:raw[indices[0]].parentKey,family:raw[indices[0]].family,graph,labels});
        }
    }
    const observed=encoded.flatMap(r=>r.labels);
    assert.equal(observed.length,rows.length);
    assert.equal(new Set(observed.map(r=>r.layout)).size,rows.length);
    const file=name+'.jsonl';
    const contents=encoded.map(r=>JSON.stringify(r)).join('\n')+'\n';
    writeFileSync(resolve(output,file),contents);
    splits[name]={file,sha256:sha(contents),graphs:encoded.length,samples:rows.length,
        success:rows.filter(r=>r.label.reached).length,failure:rows.filter(r=>!r.label.reached).length,
        secondDropIsAction:rows.filter(r=>r.drop===r.state.visits.length-1).length,
        families:groups.filter((_,j)=>best.assignment[j]===i).map(g=>g.id),
        inventories:new Set(rows.map(inventoryKey)).size,
        layouts:observed.map(l=>l.layout)};
}
const independentStockRows=splitRows[2].filter(r=>!developmentStock.has(inventoryKey(r)));
const summary={version:MULTIDROP_VERSION,physicsRevision:revision,source:snapshots.map(({samples,...meta})=>({...meta,rows:samples.length})),
    splitRule:'entire sequence of model numbers before the second landing, ignoring orientation, layout, supports and both the catcher and lower continuation',
    splits,censored,stockIndependence:{relativeTo:'three-layer development split',testRowsOnUnseenInventory:independentStockRows.length,
        testSuccessesOnUnseenInventory:independentStockRows.filter(r=>r.label.reached).length,
        inventories:new Set(independentStockRows.map(inventoryKey)).size}};
writeFileSync(resolve(output,'dataset-summary.json'),JSON.stringify(summary,null,2)+'\n');

const lines=['# 三层零初速轨道的 GNN 数据划分','',
    '每条轨道包含两次下降。v2 图分别标记两次下降的连接和接球节点，同层连接使用独立类型。GCN 的输入包含接球标记。','',
    '按第二次接球前经过的积木型号顺序分组。同一组的不同朝向、支撑、接球块和第一层走法保存在同一个集合里。训练、验证、测试之间的完整布局与候选前缀均无重复。现有两层数据文件保留。','',
    '| 数据集 | 路线数 | 通过 | 未通过 | 跨层组数 |','|---|---:|---:|---:|---:|',
    ...Object.entries(splits).map(([name,s])=>'| ['+name+']('+s.file+') | '+s.samples+' | '+s.success+' | '+s.failure+' | '+s.families.length+' |'),'',
    '测试集第二次下落前的积木组合：'+splits.test.families.join('、')+'。按三层开发集库存计算，测试集中有 '+independentStockRows.length+' 条路线所用库存未在三层训练或验证中出现。','',
    '本数据集使用 Bullet 观测到的完整轨道通过、依序经过和用时标签。它可用于候选动作的验证，搜索从头规划的效果需另行对照。','',
    '[详细划分与文件校验值](dataset-summary.json)'];
writeFileSync(resolve(output,'result.md'),lines.join('\n')+'\n');
console.log(JSON.stringify({splits:Object.fromEntries(Object.entries(splits).map(([k,{layouts,...v}])=>[k,v])),
    censored:censored.length,stockIndependence:summary.stockIndependence}));

