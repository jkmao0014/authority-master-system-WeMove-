import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {gravityModel,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {bearing} from './lib/rendered-reverse-descent-v3.mjs';
import {I,channelPath,cubeRotations,planScheme,quaternion,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {fitsStock,supportVariants,topGrooveModes} from './lib/two-layer-natural-drop.mjs';

const root=resolve(PROJECT_ROOT,'../../output');
const previous='gravity-start-2000-passing-v1';
const output=resolve(root,'gravity-start-short-supplement-v2');
const read=file=>readFileSync(resolve(root,file),'utf8');
const parse=file=>JSON.parse(read(file));
const baseline=parse(previous+'/dataset-summary.json');
assert.equal(baseline.revision,revision);
const splits=Object.fromEntries(['train','validation','test'].map(name=>{
    const text=read(previous+'/'+name+'.jsonl');
    assert.equal(sha(text),baseline.files[name]);
    return [name,text];
}));
const labels=text=>text.trim().split(/\r?\n/).flatMap(line=>JSON.parse(line).labels.filter(Boolean));
const known=new Set(Object.values(splits).flatMap(text=>labels(text).map(label=>label.layout)));
for(const layout of parse(previous+'/baseline-passing-layouts.json'))known.add(layout);
for(const path of ['gravity-start-coverage-supplement-v1/short-evidence.json','gravity-start-success-supplement-v1/short-evidence.json']){
    const prior=parse(path);
    assert.equal(prior.revision,revision);
    for(const sample of prior.samples)known.add(geometryKey(sample.plan));
}
const {WTrack,proof,modelMap}=renderedCatalog();
const {profile:{ball}}=gravityModel();
const [x,y]=[168,-264];
const part=(id,model,center_mm,r=I)=>({id,model,center_mm,r,quaternion_xyzw:quaternion(r)});
const close=(a,b)=>a.every((v,i)=>Math.abs(v-b[i])<.02);
const supported=entities=>entities.every(e=>e.center_mm[2]===24||entities.some(lower=>
    close(lower.center_mm,[e.center_mm[0],e.center_mm[1],e.center_mm[2]-48])
        &&bearing(lower,'top').passed&&bearing(e,'bottom').passed));
const models=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const blockedStocks=new Set();
const stockKey=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
for(const path of ['gravity-start-three-layer-beam-ablation/protocol.json',
    'gravity-start-gcn-opening-v1/protocol.json','gravity-start-short-ablation-v1/search-protocol.json']){
    for(const extra of parse(path).stocks)blockedStocks.add(stockKey(extra));
}
const twoDataset=parse('gravity-start-dataset-v3/dataset-summary.json');
for(const id of twoDataset.heldOutKits){
    const inventory=twoDataset.inventories[id]?.inventory;
    if(inventory)blockedStocks.add(stockKey(Object.entries(inventory).flatMap(([key,n])=>Array(Math.max(0,n-1)).fill(key.replace('.glb','')))));
}
blockedStocks.add(stockKey([8,10,10]));
const stocks=[],kits=new Map();
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c],key=stockKey(extra);
    if(blockedStocks.has(key))continue;
    const inventory=Object.fromEntries(models.map(m=>[m,1+extra.filter(n=>String(n)===m).length]));
    stocks.push({key,extra,inventory});
}
const universal=Object.fromEntries(models.map(m=>[m,1]));
const supports=supportVariants(universal);
const candidates=new Map();
function queue(entities,visits,family,{verifyVerticalBores=false}={}){
    const plan={entities,visits},layout=geometryKey(plan);
    if(known.has(layout)||candidates.has(layout)||!supported(entities))return;
    candidates.set(layout,{plan,layout,family,options:{verifyVerticalBores}});
}
const release=[],rotations=cubeRotations();
for(const model of models.slice(1,-1)){
    const info=proof.models.find(m=>m.modelId==='rendered/'+model);
    for(const r of rotations){
        const source=part('source',model,[x,y,72],r);
        if(!bearing(source,'bottom').passed)continue;
        for(const channel of info.channels.filter(c=>!c.terminal)){
            for(const [input,output] of [[channel.inputPortId,channel.outputPortId],[channel.outputPortId,channel.inputPortId]]){
                const a=worldPort(source,input),b=worldPort(source,output);
                if(!close(a.normal,[0,0,1])||b.normal[2]>0)continue;
                const visit={id:'source',input,output};
                const shaft=channel.path.kind==='straight'&&b.normal[2]===-1
                    &&channelPath(source,input,output).every(p=>Math.hypot(p[0]-x,p[1]-y)<.02);
                release.push({source,visit,exit:b,shaft});
            }
        }
    }
}
const endAt=(px,py)=>part('finish','MK',[px,py,24]);
const endVisit=(id='z+:1')=>({id:'finish',input:id});
const shafts=release.filter(row=>row.shaft&&bearing(row.source,'top').passed);
for(const {source,visit,exit} of release){
    if(exit.normal[2]===-1){
        queue([source,endAt(x,y)],[visit,endVisit()],'direct-to-MK');
        for(const mode of topGrooveModes()){
            const lower=part('receiver',mode.model,[x,y,24],mode.r);
            const outlet=worldPort(lower,mode.output);
            const entry=modelMap.get('rendered/MK').ports.find(p=>close(p.normal,outlet.normal.map(n=>-n)));
            if(!entry)continue;
            const finish=endAt(x+48*outlet.normal[0],y+48*outlet.normal[1]);
            queue([source,lower,finish],[visit,{id:'receiver',input:mode.input,output:mode.output},endVisit(entry.id)],'drop-then-groove');
        }
    }else{
        const entry=modelMap.get('rendered/MK').ports.find(p=>close(p.normal,exit.normal.map(n=>-n)));
        if(!entry)continue;
        for(const distance of [1,2]){
            const finish=endAt(x+48*distance*exit.normal[0],y+48*distance*exit.normal[1]);
            for(const {model,r} of supports)
                queue([source,part('support',model,[x,y,24],r),finish],[visit,endVisit(entry.id)],'side-release-to-MK');
        }
    }
}
for(const {source,visit,shaft} of release.filter(row=>row.exit.normal[2]===-1)){
    const upper={...source,center_mm:[x,y,120]};
    for(const {source:transfer,visit:pass} of shafts){
        const middle={...transfer,id:'shaft'};
        const out=worldPort(upper,visit.output),enter=worldPort(middle,pass.input);
        if(!close(out.position_mm,enter.position_mm))continue;
        queue([upper,middle,endAt(x,y)],[visit,{...pass,id:'shaft',closedVertical:true},endVisit()],
            shaft?'two-straight-bores':'release-then-vertical-bore',{verifyVerticalBores:true});
    }
}
function select(family,limit){
    const options=[...candidates.values()].filter(row=>row.family===family)
        .map(row=>({...row,order:sha('short-v2:'+row.layout)})).sort((a,b)=>a.order.localeCompare(b.order));
    const groups=new Map();
    for(const row of options){
        const key=stable(row.plan.visits.slice(0,-1).map(v=>{
            const body=row.plan.entities.find(e=>e.id===v.id);
            return [body.model,v.input,v.output];
        }));
        if(!groups.has(key))groups.set(key,[]);
        groups.get(key).push(row);
    }
    const bins=[...groups.values()],picked=[];
    for(let i=0;picked.length<limit&&bins.some(bin=>bin[i]);i++){
        for(const bin of bins)if(bin[i]&&picked.length<limit)picked.push(bin[i]);
    }
    return picked;
}
const picked=Object.entries({'direct-to-MK':100,'drop-then-groove':70,'side-release-to-MK':70,
    'two-straight-bores':180,'release-then-vertical-bore':80}).flatMap(([family,limit])=>select(family,limit));
const prepared=picked.flatMap(({order,...row})=>{
    const offset=Number.parseInt(order.slice(0,8),16)%stocks.length;
    const stock=Array.from({length:stocks.length},(_,i)=>stocks[(offset+i)%stocks.length])
        .find(stock=>fitsStock(row.plan.entities,stock.inventory));
    if(!stock)return [];
    if(!kits.has(stock))kits.set(stock,searchKit(stock.inventory));
    const base=planScheme({...row.plan,id:'short-supplement-'+row.layout.slice(0,20),
        title:'零初速短轨道 · '+row.plan.entities.length+'块'});
    const scheme=WTrack.validate({...base,kit:kits.get(stock),ball,description:'Bullet 零初速短轨道补样。'});
    if(WTrack.structuralIssues(scheme).length)return [];
    return [{...row,scheme,inventory:stock.inventory,extra:stock.extra}];
});
const passed=row=>row.observation.status==='success';
console.log(JSON.stringify({generated:candidates.size,prepared:prepared.length,
    byFamily:Object.fromEntries([...new Set(prepared.map(row=>row.family))].map(f=>[f,prepared.filter(r=>r.family===f).length]))}));
for(let i=0;i<prepared.length;i+=56){
    const batch=prepared.slice(i,i+56);
    let next=0;
    await Promise.all(Array.from({length:14},async()=>{
        while(next<batch.length){
            const row=batch[next++];
            row.observation=await measureGravity(row,row.options);
            if(passed(row))assert(row.observation.time_s>0&&row.observation.witness.length===row.plan.visits.length-2);
        }
    }));
    console.log(JSON.stringify({tested:i+batch.length,passed:prepared.slice(0,i+batch.length).filter(passed).length}));
}
const positives=prepared.filter(passed);
assert(positives.length>0);
assert.equal(new Set(positives.map(row=>row.layout)).size,positives.length);
assert(positives.every(row=>!known.has(row.layout)));
const dataset=groupGravityCandidates(positives.map(row=>({state:{...row.plan,inventory:row.inventory}})),
    {version:MULTIDROP_VERSION}).map(({indices,graph})=>({
    kind:'short-terminal-success-v2',graph,labels:indices.map(i=>{
        const row=positives[i];
        return {layout:row.layout,reached:1,through:1,time:row.observation.time_s,blocks:row.plan.entities.length};
    }),
}));
assert.equal(dataset.reduce((sum,row)=>sum+row.labels.length,0),positives.length);
const old=labels(splits.train),oldShort=old.filter(row=>row.reached===1&&[2,3].includes(row.blocks));
const added=dataset.map(row=>JSON.stringify(row)).join('\n')+'\n';
splits.train+=added;
mkdirSync(output,{recursive:true});
for(const [name,text] of Object.entries({...splits,added}))writeFileSync(resolve(output,name+'.jsonl'),text);
writeFileSync(resolve(output,'evidence.json'),JSON.stringify({revision,samples:prepared})+'\n');
const byBlocks=Object.fromEntries([2,3].map(n=>{
    const before=oldShort.filter(row=>row.blocks===n).length;
    const added=positives.filter(row=>row.plan.entities.length===n).length;
    return [n,{before,added,after:before+added}];
}));
const summary={revision,baseline:previous,trainBefore:old.length,trainAfter:old.length+positives.length,
    verifiedBefore:baseline.verifiedTotal,verifiedAfter:baseline.verifiedTotal+positives.length,byBlocks,
    tested:prepared.length,added:positives.length,starts:[...new Set(positives.map(row=>row.plan.entities[0].model))],
    byFamily:Object.fromEntries([...new Set(prepared.map(row=>row.family))].map(f=>[f,{
        tested:prepared.filter(r=>r.family===f).length,passed:positives.filter(r=>r.family===f).length}])),
    files:Object.fromEntries(Object.entries(splits).map(([name,text])=>[name,sha(text)]))};
writeFileSync(resolve(output,'dataset-summary.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary));
