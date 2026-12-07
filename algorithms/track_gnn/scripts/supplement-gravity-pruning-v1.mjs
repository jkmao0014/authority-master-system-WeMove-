import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,groupGravityCandidates,MULTIDROP_VERSION,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {closeGravityState,distanceToPath,gravityModel,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {gravityThreeLayerMiddleExtensions,gravityThreeLayerOpenings} from './lib/gravity-three-layer-search-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {searchKit} from './lib/platform-two-layer-v2.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {channelPath,planScheme,worldPort} from './lib/rendered-two-layer-plans-v1.mjs';
import {groundSuccessors,naturalDropActions,supportVariants} from './lib/two-layer-natural-drop.mjs';

const root=resolve(PROJECT_ROOT,'../../output'),base='gravity-start-short-supplement-v2';
const out=resolve(root,'gravity-start-pruning-supplement-v1');
const read=path=>readFileSync(resolve(root,path),'utf8');
const json=path=>JSON.parse(read(path));
const baseline=json(base+'/dataset-summary.json');
const recent=json('gravity-start-gcn-4292-v1/search-comparison.json');
assert.equal(baseline.revision,revision);
assert.deepEqual(recent.experiment.dataset,baseline.files);
const splits=Object.fromEntries(['train','validation','test'].map(name=>{
    const text=read(base+'/'+name+'.jsonl');
    assert.equal(sha(text),baseline.files[name]);
    return [name,text];
}));
const rows=text=>text.trim().split(/\r?\n/).map(line=>JSON.parse(line));
const labels=items=>items.flatMap(row=>row.labels.filter(Boolean));
const seen=new Set(labels(Object.values(splits).flatMap(rows)).map(label=>label.layout));
const heldSets=['validation','test'].flatMap(name=>rows(splits[name]));
const heldLayouts=new Set(labels(heldSets).map(label=>label.layout));
const heldParents=new Set(heldSets.map(row=>row.parentKey).filter(Boolean));
const three=json('gravity-start-three-layer-gnn-v2/dataset-summary.json').splits;
const heldFamilies=new Set([...three.validation.families,...three.test.families]);
const stockKey=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
const reserved=new Set([stockKey([8,10,10])]);
for(const file of ['gravity-start-three-layer-beam-ablation/protocol.json','gravity-start-gcn-opening-v1/protocol.json',
    'gravity-start-short-ablation-v1/search-protocol.json','gravity-start-gcn-second-catch-v1/test-protocol.json'])
    for(const extra of json(file).stocks)reserved.add(stockKey(extra));
const originalTwo=json('gravity-start-dataset-v3/dataset-summary.json');
for(const id of originalTwo.heldOutKits){
    const inventory=originalTwo.inventories[id]?.inventory;
    if(inventory)reserved.add(stockKey(Object.entries(inventory).flatMap(([name,n])=>
        Array(Math.max(0,n-1)).fill(name.replace('.glb','')))));
}
const inventoryOf=extra=>{
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const n of extra)inventory[n]++;
    return inventory;
};
const priorEvidence=json('gravity-start-terminal-supplement-v1/evidence.json').samples;
const candidates=new Map();
for(const row of priorEvidence){
    const key=stockKey(row.extra);
    if(row.layers===3&&row.observation.status==='success'&&!reserved.has(key))candidates.set(key,row.extra);
}
const stockOrder=(a,b)=>sha('pruning-v1:'+stockKey(a)).localeCompare(sha('pruning-v1:'+stockKey(b)));
const eligible=[...candidates.values()].sort(stockOrder);
const stocks=[...eligible.filter(extra=>new Set(extra).size<3).slice(0,3),
    ...eligible.filter(extra=>new Set(extra).size===3).slice(0,5)];
assert.equal(stocks.length,8);
const area={cols:12,rows:12},seed=27,beamWidth=6,budget=14,openingLimit=12,catchLimit=8;
const checkpoints={old:resolve(PROJECT_ROOT,'ml/models/gravity-gcn-full-2586.pt'),
    new:resolve(root,'gravity-start-gcn-4292-v1/model.pt')};
for(const [name,path] of Object.entries(checkpoints))assert.equal(sha(readFileSync(path)),recent.experiment.checkpoints[name]);
const protocol={revision,area,seed,beamWidth,budget,openingLimit,catchLimit,stocks,
    checkpoints:recent.experiment.checkpoints,dataset:baseline.files,heldFamilies:[...heldFamilies].sort(),
    searchSources:recent.experiment.searchSources};
const signature=sha(stable(protocol));
mkdirSync(resolve(out,'evidence'),{recursive:true});
const save=(path,text)=>{
    const file=resolve(out,path),tmp=file+'.tmp';
    writeFileSync(tmp,text);
    renameSync(tmp,file);
};
const {WTrack}=renderedCatalog(),{profile:{ball}}=gravityModel();
const body=(state,id)=>state.entities.find(e=>e.id===id);
const tail=state=>state.visits.at(-1);
const pass=row=>row.observation.status==='success';
const catchVerified=(observation,id)=>observation.witness.some(visit=>visit.id===id);
const memo=new Map();
let physicalRuns=0;
function measure(entry,options={}){
    const {scheme,plan}=entry;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,options,
        plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(key)){
        physicalRuns++;
        memo.set(key,measureGravity(entry,options).catch(error=>{memo.delete(key);throw error;}));
    }
    return memo.get(key);
}
async function partial(state,{landingId,inspectDropFrom}={}){
    const plan=planScheme({...state,id:'pruning-prefix-'+geometryKey(state).slice(0,20),title:'三层放法验证'});
    const scheme=WTrack.validate({...plan,ball,finish:null,connections:[]});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    return await measure({plan:state,scheme},{...(landingId?{additionalLandingIds:[landingId]}:{}),
        ...(inspectDropFrom?{inspectDropFrom}:{})});
}
async function mapBatches(list,size,visit){
    const all=[];
    for(let i=0;i<list.length;i+=size)all.push(...await Promise.all(list.slice(i,i+size).map(visit)));
    return all;
}
function family(state){
    return state.visits.map(v=>body(state,v.id).model).join('→');
}
function drops(state){
    if(heldFamilies.has(family(state))||heldParents.has(geometryKey(state)))return [];
    return naturalDropActions(state,area,{entrySpeedMps:1.3});
}
function roundRobin(rows,limit,key){
    const groups=new Map();
    for(const row of rows){
        const value=key(row);
        if(!groups.has(value))groups.set(value,[]);
        groups.get(value).push(row);
    }
    const bins=[...groups.values()],chosen=[];
    for(let i=0;chosen.length<limit&&bins.some(bin=>bin[i]);i++){
        for(const bin of bins)if(bin[i]&&chosen.length<limit)chosen.push(bin[i]);
    }
    return chosen;
}
function alternatives(options){
    const unique=new Map();
    for(const row of options){
        const key=geometryKey(row.state);
        if(!unique.has(key))unique.set(key,{...row,key,tie:sha(seed+':'+key)});
    }
    return [...unique.values()];
}
const byTie=(a,b)=>a.tie.localeCompare(b.tie);
const lane=row=>{
    const v=tail(row.state),b=body(row.state,v.id);
    return stable([b.model,worldPort(b,v.output).normal,v.kind]);
};
async function rankings(options,models){
    const [old,newer]=await Promise.all([models.old.score(options),models.new.score(options)]);
    return options.map((row,i)=>({...row,scores:{old:old[i],new:newer[i]}}));
}
function beam(options,name,limit,key){
    return roundRobin([...options].sort((a,b)=>b.scores[name]-a.scores[name]||byTie(a,b)),limit,key);
}
function pickContrast(options,old,newer,limit,key){
    const oldKeys=new Set(old.map(r=>r.key)),newKeys=new Set(newer.map(r=>r.key));
    const order=[...old.filter(r=>!newKeys.has(r.key)),...newer.filter(r=>!oldKeys.has(r.key)),...old,...newer,
        ...roundRobin([...options].sort(byTie),options.length,key)];
    const picked=new Map();
    for(const row of order){
        if(!picked.has(row.key))picked.set(row.key,{...row,oldKept:oldKeys.has(row.key),newKept:newKeys.has(row.key)});
        if(picked.size===limit)break;
    }
    return [...picked.values()];
}
async function follow(starts,kit){
    const results=[],tested=new Set();
    const extend=options=>options.flatMap(row=>groundSuccessors(row.state,area).map(state=>({state,flight:row.flight})));
    const quality=(a,b)=>Number(pass(b))-Number(pass(a))||
        Number(catchVerified(b.observation,b.flight.to))-Number(catchVerified(a.observation,a.flight.to))||
        b.observation.witness.length-a.observation.witness.length||
        (b.observation.time_s??0)-(a.observation.time_s??0)||byTie(a,b);
    async function probe(options,cap){
        const planned=[];
        const ranked=alternatives(options).sort((a,b)=>(a.distance??Infinity)===(b.distance??Infinity)
            ?byTie(a,b):(a.distance??Infinity)-(b.distance??Infinity));
        for(const row of roundRobin(ranked,options.length,lane)){
            if(planned.length>=cap)break;
            const closed=closeGravityState(row.state,area,kit,row.key);
            if(!closed)continue;
            const {plan,scheme}=closed.geometry,layout=geometryKey(plan);
            if(tested.has(layout)||heldLayouts.has(layout))continue;
            tested.add(layout);
            planned.push({...row,plan,scheme,layout});
        }
        await mapBatches(planned,6,async row=>{row.observation=await measure(row,{additionalLandingIds:[row.flight.to]});});
        results.push(...planned);
        return planned.sort(quality);
    }
    const first=await probe(starts,4),second=await probe(extend(first.slice(0,3)),5);
    await probe(extend(second.slice(0,3)),budget-results.length);
    await probe([...starts,...extend([...first,...second])],budget-results.length);
    const successful=results.filter(pass).sort(quality);
    return {used:results.length,best:successful[0]??null,successful:successful.length,
        probes:results.map(({layout,observation})=>({layout,observation}))};
}
const openingKey=row=>{
    const v=tail(row.state);
    return stable([row.state.opening,worldPort(body(row.state,v.id),v.output).normal]);
};
const openingId=row=>sha(stable([row.key,row.state.inventory]));
const catchId=row=>sha(stable([geometryKey(row.parent),row.key,row.parent.inventory]));
async function sampleStock(extra,models){
    const inventory=inventoryOf(extra),kit=searchKit(inventory),supports=supportVariants(inventory);
    const openings=await rankings(alternatives(gravityThreeLayerOpenings(inventory,area,supports).map(state=>({state}))),models);
    const old=beam(openings,'old',beamWidth,openingKey),newer=beam(openings,'new',beamWidth,openingKey);
    const sampled=pickContrast(openings,old,newer,openingLimit,openingKey);
    const initial=await mapBatches(sampled,8,async row=>{
        const observation=await partial(row.state);
        return {...row,local:observation,through:catchVerified(observation,tail(row.state).id)?1:
            observation.status==='censored'?null:0,labelId:openingId(row)};
    });
    const full=await mapBatches(initial,2,async row=>{
        if(row.through!==1)return row;
        const branches=[...drops(row.state),...gravityThreeLayerMiddleExtensions({state:row.state,midCount:0},area,supports)
            .flatMap(extension=>roundRobin(alternatives(drops(extension.state)).sort(byTie),3,lane))];
        return {...row,follow:await follow(branches,kit)};
    });
    const parents=full.filter(row=>row.through===1).sort((a,b)=>
        Number(b.oldKept&&!b.newKept)-Number(a.oldKept&&!a.newKept)||
        Number(Boolean(b.follow.best))-Number(Boolean(a.follow.best))||byTie(a,b));
    const catchGroups=[];
    for(const parent of parents.slice(0,3)){
        const options=alternatives(drops(parent.state).map(row=>({...row,parent:parent.state})));
        if(options.length<2)continue;
        const scores=await rankings(options,models);
        const old=beam(scores,'old',4,lane),newer=beam(scores,'new',4,lane);
        const sampled=pickContrast(scores,old,newer,catchLimit,lane);
        const local=await mapBatches(sampled,8,async row=>{
            const observation=await partial(row.state,{landingId:row.flight.to});
            return {...row,local:observation,through:catchVerified(observation,row.flight.to)?1:
                observation.status==='censored'?null:0,labelId:catchId(row)};
        });
        catchGroups.push(await mapBatches(local,2,async row=>row.through===1
            ?{...row,follow:await follow([row],kit)}:row));
    }
    return {signature,extra,openings:full,catches:catchGroups.flat()};
}
const evidence=[],models={};
try{
    for(const [name,checkpoint] of Object.entries(checkpoints))models[name]=await startGravityRanker(checkpoint);
    for(const extra of stocks){
        const path='evidence/'+extra.join('-')+'.json';
        let raw;
        if(existsSync(resolve(out,path))){
            raw=JSON.parse(readFileSync(resolve(out,path),'utf8'));
            assert.equal(raw.signature,signature);
        }else{
            raw=await sampleStock(extra,models);
            save(path,JSON.stringify(raw)+'\n');
        }
        evidence.push(raw);
        const progress=[raw.openings,raw.catches].map(actions=>({tested:actions.length,
            caught:actions.filter(r=>r.through===1).length,terminal:actions.filter(r=>r.follow?.best).length,
            prunedTerminal:actions.filter(r=>r.follow?.best&&r.oldKept&&!r.newKept).length}));
        console.log(JSON.stringify({extra,opening:progress[0],secondCatch:progress[1],physicalRuns}));
    }
}finally{
    for(const ranker of Object.values(models))ranker.close();
}
const landingProtocol={signature,repair:'physical-landing-v1',middleAlternatives:4,perOutlet:4,budget};
const landingSignature=sha(stable(landingProtocol));
async function followMeasuredOpening(opening,kit,supports){
    const middle=gravityThreeLayerMiddleExtensions({state:opening.state,midCount:0},area,supports)
        .filter(row=>!heldFamilies.has(family(row.state)));
    const outlets=[{state:opening.state},...roundRobin(alternatives(middle).sort(byTie),
        landingProtocol.middleAlternatives,lane)];
    const options=await mapBatches(outlets,5,async ({state})=>{
        const choices=drops(state);
        if(!choices.length)return [];
        const observation=await partial(state,{inspectDropFrom:tail(state).id});
        const point=observation.dropPoint_mm;
        if(!point||!catchVerified(observation,tail(state).id))return [];
        const closeToLanding=alternatives(choices).map(row=>{
            const port=tail(row.state),catcher=body(row.state,port.id);
            const path=channelPath(catcher,port.input,port.output);
            return {...row,distance:distanceToPath([point[0],point[1],path[0][2]],path)};
        }).sort((a,b)=>a.distance-b.distance||byTie(a,b));
        return roundRobin(closeToLanding,landingProtocol.perOutlet,lane);
    });
    return await follow(options.flat(),kit);
}
for(const trial of evidence){
    const path='evidence/measured-'+trial.extra.join('-')+'.json';
    let measured;
    if(existsSync(resolve(out,path))){
        measured=JSON.parse(readFileSync(resolve(out,path),'utf8'));
        assert.equal(measured.signature,landingSignature);
    }else{
        const inventory=inventoryOf(trial.extra),kit=searchKit(inventory),supports=supportVariants(inventory);
        const verified=trial.openings.filter(row=>row.through===1);
        const results=await mapBatches(verified,2,async row=>({key:row.key,result:await followMeasuredOpening(row,kit,supports)}));
        measured={signature:landingSignature,extra:trial.extra,results};
        save(path,JSON.stringify(measured)+'\n');
    }
    const timed=new Map(measured.results.map(row=>[row.key,row.result]));
    for(const row of trial.openings){
        const candidates=[row.follow?.best,timed.get(row.key)?.best].filter(Boolean);
        for(const next of trial.catches){
            if(next.follow?.best&&geometryKey(next.parent)===row.key)candidates.push(next.follow.best);
        }
        const best=candidates.sort((a,b)=>b.observation.time_s-a.observation.time_s)[0];
        if(best)row.follow={...row.follow,best};
    }
    console.log(JSON.stringify({extra:trial.extra,measuredLandings:measured.results.length,
        openingTerminal:trial.openings.filter(row=>row.follow?.best).length,physicalRuns}));
}
const dataset=[],newVerified=new Set(),preexisting=labels(rows(splits.train));
const priorPhysical=new Set([...json('gravity-start-2000-passing-v1/baseline-passing-layouts.json'),
    ...labels(rows(read('gravity-start-2000-passing-v1/added.jsonl'))).map(label=>label.layout),
    ...labels(rows(read(base+'/added.jsonl'))).map(label=>label.layout)]);
const stats={};
for(const [field,kind] of [['openings','pruning-opening-v1'],['catches','pruning-second-catch-v1']]){
    const tests=evidence.flatMap(row=>row[field]);
    const tally={tested:tests.length,actions:0,groups:0,groupedSiblingActions:0,catchContrasts:0,durationContrasts:0,
        confirmedCatch:0,confirmedMiss:0,terminalSuccess:0,prunedTerminal:0};
    const usable=tests.filter(row=>row.through!==null&&!seen.has(row.labelId));
    for(const group of groupGravityCandidates(usable,{version:MULTIDROP_VERSION})){
        const examples=group.indices.map(index=>usable[index]);
        if(examples.length<2)continue;
        assert.equal(new Set(examples.map(row=>row.labelId)).size,examples.length);
        if(examples.some(row=>seen.has(row.labelId)))continue;
        const labels=examples.map(row=>{
            seen.add(row.labelId);
            const best=row.follow?.best;
            if(best&&!priorPhysical.has(best.layout)){
                assert(!heldLayouts.has(best.layout));
                newVerified.add(best.layout);
            }
            return {layout:row.labelId,through:row.through,reached:best?1:null,
                time:best?.observation.time_s??null,continuationReached:best?1:null,
                terminalLayout:best?.layout??null};
        });
        const times=labels.filter(row=>row.reached===1).map(row=>row.time);
        tally.actions+=labels.length;
        tally.groups++;
        tally.groupedSiblingActions+=labels.length;
        tally.catchContrasts+=Number(labels.some(r=>r.through===0)&&labels.some(r=>r.through===1));
        tally.durationContrasts+=Number(times.length>=2&&Math.max(...times)-Math.min(...times)>=.02);
        tally.confirmedCatch+=labels.filter(r=>r.through===1).length;
        tally.confirmedMiss+=labels.filter(r=>r.through===0).length;
        tally.terminalSuccess+=times.length;
        tally.prunedTerminal+=examples.filter(r=>r.follow?.best&&r.oldKept&&!r.newKept).length;
        dataset.push({kind,graph:group.graph,labels});
    }
    stats[field]=tally;
}
assert(dataset.length>0&&stats.openings.actions>0&&stats.catches.actions>0);
const added=dataset.map(row=>JSON.stringify(row)).join('\n')+'\n';
splits.train+=added;
for(const [name,text] of Object.entries({...splits,added}))save(name+'.jsonl',text);
const summary={signature,protocol,landingProtocol,stats,trainBefore:preexisting.length,trainAfter:preexisting.length+labels(dataset).length,
    verifiedBefore:baseline.verifiedAfter,verifiedNew:newVerified.size,verifiedAfter:baseline.verifiedAfter+newVerified.size,
    files:Object.fromEntries(Object.entries(splits).map(([name,text])=>[name,sha(text)]))};
save('dataset-summary.json',JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary));
