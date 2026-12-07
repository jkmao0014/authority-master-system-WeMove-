import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,readdirSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {geometryKey} from '../algorithms/track_gnn/scripts/lib/gravity-action-graph-v1.mjs';
import {quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {closeGravityState} from '../algorithms/track_gnn/scripts/lib/gravity-start-search-v1.mjs';
import {searchKit} from '../algorithms/track_gnn/scripts/lib/platform-two-layer-v2.mjs';

const dataset=resolve(process.argv[2]??'output/gravity-upright12-matched-continuations-v3');
const root=resolve('output');
const read=file=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const summary=read(resolve(dataset,'summary.json'));
const buckets=['train','validation','test'];
const needed=new Set();
const input=Object.fromEntries(buckets.map(split=>{
    const name=split+'.jsonl', bytes=readFileSync(resolve(dataset,name));
    assert.equal(sha(bytes),summary.files[name]);
    const rows=bytes.toString('utf8').trim().split(/\r?\n/).map(JSON.parse);
    for(const row of rows)for(const l of row.labels.filter(Boolean)){
        const id=l.directFinish?.terminalLayout??l.continuation?.terminalLayout??l.layout;
        needed.add(id);
    }
    return [split,rows];
}));
const version=sha(JSON.stringify([summary.files['train.jsonl'],summary.files['validation.jsonl'],summary.files['test.jsonl'],
    sha(readFileSync(new URL(import.meta.url)))])).slice(0,16);
const publicData=resolve('apps/web/public/training-data'),dir=resolve(publicData,version);
mkdirSync(dir,{recursive:true});
const write=(path,obj)=>{
    const bytes=JSON.stringify(obj);
    writeFileSync(path+'.tmp',bytes);renameSync(path+'.tmp',path);
};
const routes=new Map(), aliases=new Map();
const packBlock=e=>({id:e.id,model:e.model,position:e.center_mm.map(v=>v/1000),rotation:e.quaternion_xyzw??quaternion(e.r)});
const packVisit=v=>({id:v.id,input:v.input??null,output:v.output??null});
function register(plan,alias,ball){
    if(!plan?.entities?.length||!plan.visits?.length||plan.visits.at(-1).id!=='finish'||
        !plan.visits.every(v=>plan.entities.some(e=>e.id===v.id)))return;
    const key=geometryKey(plan);
    if(!needed.has(key)&&!alias?.some(a=>needed.has(a)))return;
    if(!routes.has(key))routes.set(key,{blocks:plan.entities.map(packBlock),visits:plan.visits.map(packVisit),ball:ball??null});
    if(alias)for(const a of alias)if(a&&needed.has(a)&&!aliases.has(a))aliases.set(a,key);
}
function scan(x){
    if(!x||typeof x!=='object')return;
    if(Array.isArray(x)){for(const child of x)scan(child);return;}
    if(x.plan)register(x.plan,[x.layout,x.id],x.scheme?.ball);
    const best=x.continuation?.best??x.followup?.best??x.follow?.best;
    if(x.labelId&&needed.has(x.labelId)&&best?.plan)register(best.plan,[x.labelId],best.scheme?.ball);
    for(const [k,v] of Object.entries(x))if(!['plan','scheme','graph','observations','state','trace'].includes(k))scan(v);
}
function scanDirectory(folder,level){
    for(const f of readdirSync(folder,{withFileTypes:true})){
        const file=resolve(folder,f.name);
        if(f.isDirectory()&&level&&['batches','rounds','evidence'].includes(f.name))scanDirectory(file,level-1);
        else if(f.isFile()&&f.name.endsWith('.json')&&/samples|pilot|evidence|rounds|batches|new-layouts|^[0-9]/.test(file))scan(read(file));
    }
}
for(const d of readdirSync(root).filter(n=>/^gravity-(?:start-|early-|catch-)/.test(n)&&!n.includes('-gcn-'))){
    scanDirectory(resolve(root,d),1);
}
for(const trial of read(resolve(root,'gravity-start-search-v1/suite-results.json'))){
    scan(read(resolve('algorithms/track_gnn/output/platform-web/gravity',trial.searchId,'search-evidence.json')));
}
for(const file of ['paired','novel']){
    const data=read(resolve(root,'gravity-start-coverage-supplement-v1',file+'-evidence.json'));
    for(const group of data.matched??data.expanded??[]){
        for(const action of group.actions??[group.action]){
            const row=action.rows.find(r=>r.layout===action.best);
            if(!row?.plan)continue;
            const id=sha(stable([geometryKey(group.parent),geometryKey(action.state),group.parent.inventory]));
            register(row.plan,[id],row.scheme?.ball);
        }
    }
}
const collection=read(resolve(dataset,'plan.json'));
for(const groups of Object.values(collection))for(const group of groups){
    for(const action of group.actions)for(const item of action.trials){
        if(!needed.has(item.layout))continue;
        const state={entities:item.plan.entities.filter(e=>e.id!=='finish'),visits:item.plan.visits.slice(0,-1),
            inventory:group.stock.inventory};
        const closure=closeGravityState(state,summary.protocol.area,searchKit(state.inventory));
        assert(closure&&geometryKey(closure.geometry.plan)===item.layout);
        register(closure.geometry.plan,[item.layout],closure.geometry.scheme.ball);
    }
}
const modelNames=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const model=n=>modelNames[n.slice(4,17).indexOf(1)];
const center=n=>n.slice(17,20).map(v=>Math.round(v*48000)/1000000);
const dims=blocks=>new Set(blocks.map(b=>b.position[2])).size;
function partial(row,choice){
    const {nodes,edges}=row.graph;
    const owners=edges.filter(([a,b,t])=>b===choice&&t===0&&(nodes[a][0]===1||nodes[a][2]===1)).map(e=>e[0]);
    const bodyIndices=nodes.flatMap((n,i)=>n[0]===1?[i]:[]);
    const blocks=[...new Set([...bodyIndices,...owners])].map(i=>{
        const n=nodes[i];
        const r=[n.slice(20,23),n.slice(23,26),n.slice(26,29)];
        return {id:'n'+i,model:model(n),position:center(n),rotation:quaternion(r)};
    });
    const selector=nodes[choice];
    const owner=owners.find(i=>model(nodes[i])===model(selector)&&
        nodes[i].slice(17,29).every((v,j)=>v===selector[j+17]));
    const prefix=nodes.filter(n=>n[1]===1).sort((a,b)=>a[41]-b[41]).map(model);
    return {blocks,selected:owner===undefined?null:'n'+owner,models:[...prefix,model(selector)],
        inventory:modelNames.map((m,i)=>row.graph.context[i]*4+bodyIndices.filter(j=>model(nodes[j])===m).length)};
}
const rows=[];
const chunkSize=48;
let chunk=[];
for(const split of buckets)for(const group of input[split])for(const [i,label] of group.labels.entries()){
    if(!label)continue;
    const target=label.directFinish?'direct':'continuation';
    const outcome=label.directFinish??label.continuation;
    assert(outcome,target);
    const id=rows.length+1, choice=group.graph.choices[i];
    const action=partial(group,choice);
    const routeKey=outcome.terminalLayout??label.layout,route=routes.get(routeKey)??routes.get(aliases.get(routeKey))??null;
    if(route&&outcome.blocks!=null)assert.equal(route.blocks.length,outcome.blocks,routeKey);
    const path=route?.visits.map(v=>route.blocks.find(b=>b.id===v.id).model)??action.models;
    const metadata={id,split,target,status:outcome.status,
        time:outcome.successfulTime_s,blocks:outcome.blocks??route?.blocks.length??null,
        layers:outcome.layers??(route?dims(route.blocks):null),step:Math.round(group.graph.context.at(-1)*16)+1,
        model:action.models.at(-1),path:path.join(' → '),complete:Boolean(route),
        layout:outcome.terminalLayout??label.layout};
    rows.push(metadata);
    chunk.push({id,route,action,kind:group.kind??null,sourceLabel:label.layout,through:label.through,
        budget:outcome.continuationBudget??null,attempts:outcome.simulatedLayouts??null});
    if(chunk.length===chunkSize){write(resolve(dir,'samples-'+Math.floor((id-1)/chunkSize)+'.json'),chunk);chunk=[];}
}
if(chunk.length)write(resolve(dir,'samples-'+Math.floor((rows.length-1)/chunkSize)+'.json'),chunk);
const counts=Object.fromEntries(buckets.map(split=>[split,rows.filter(r=>r.split===split).length]));
assert.equal(counts.train,summary.resultTrainActions);
const coverage=rows.filter(r=>r.complete).length;
write(resolve(publicData,'index.json'),{version,dataset:summary.dataset??dataset.split(/[\\/]/).at(-1),
    counts,coverage,chunkSize,rows});
console.log(JSON.stringify({version,counts,coverage,long:rows.filter(r=>r.split==='train'&&r.complete&&r.blocks>=15&&r.status==='reached_mk').length}));
