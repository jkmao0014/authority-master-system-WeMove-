import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravityThreeLayer,gravityThreeLayerOpenings,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {groupGravityCandidates,geometryKey,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {planScheme} from './lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const output=resolve(root,'output/gravity-start-opening-supplement-v1');
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const from=path=>read(resolve(root,path));
const historicalTwo=from('output/gravity-start-dataset-v3/dataset-summary.json');
const historicalThree=from('output/gravity-start-three-layer-gnn-v2/dataset-summary.json');
const benchmark=from('output/gravity-start-three-layer-beam-ablation/protocol.json');
const ablation=resolve(root,'output/gravity-start-gcn-v2-ablation');
const baseline=read(resolve(ablation,'data-manifest.json'));
const sources=['output/gravity-start-dataset-v3/bullet-samples.json',
    'output/gravity-start-dataset-v3/three-layer-pilot.json','output/gravity-start-three-layer-v2/bullet-samples.json'].map(from);
assert([historicalTwo,historicalThree,benchmark,...sources].every(x=>x.physicsRevision===revision));
const keyOf=extra=>extra.map(Number).sort((a,b)=>a-b).join(',');
const reservedStocks=new Set([
    ...benchmark.stocks.map(keyOf),
    ...Object.values(historicalTwo.inventories).map(v=>keyOf(Object.entries(v.inventory).flatMap(([id,n])=>
        Array(n-1).fill(id.replace('.glb',''))))),
    ...sources.flatMap(source=>source.samples.map(row=>keyOf(row.extra))),
]);
const reservedUpper=new Set(['validation','test'].flatMap(s=>historicalThree.splits[s].families));
const reservedLayouts=new Set([historicalTwo.split,historicalThree.splits].flatMap(splits=>
    ['validation','test'].flatMap(s=>splits[s].layouts)));
const available=[];
for(let a=2;a<=12;a++)for(let b=a;b<=12;b++)for(let c=b;c<=12;c++){
    const extra=[a,b,c];
    if(!reservedStocks.has(keyOf(extra)))available.push(extra);
}
const samplingSeed=20261201;
available.sort((a,b)=>sha(samplingSeed+':'+keyOf(a)).localeCompare(sha(samplingSeed+':'+keyOf(b))));
const extras=[1,2,3].flatMap(n=>available.filter(x=>new Set(x).size===n).slice(0,n===1?2:3));
assert.equal(extras.length,8);
const inventoryOf=extra=>{
    const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const model of extra)inventory[model]++;
    return inventory;
};
const budget=48,seed=27,beamWidth=6,area={cols:12,rows:12};
const settings={revision,searchVersion:THREE_SEARCH_VERSION,archivedTraining:baseline.files['data/joint/train.jsonl'],
    priorBeamProtocol:benchmark.signature,extras,budget,beamWidth,seed,samplingSeed,area,excludedUpperFamilies:[...reservedUpper].sort()};
const protocol=sha(stable(settings));
mkdirSync(resolve(output,'evidence'),{recursive:true});
const {WTrack}=renderedCatalog();
const body=(plan,id)=>plan.entities.find(e=>e.id===id);
const allowLanding=({state,flight})=>{
    const i=state.visits.findIndex(v=>v.id===flight.to);
    assert(i>=2);
    const upper=state.visits.slice(0,i).map(v=>body(state,v.id).model).join('→');
    return !reservedUpper.has(upper);
};

const memo=new Map();
let directRuns=0,fullRuns=0;
async function measureCached(candidate,options){
    const {plan,scheme}=candidate;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,
        options??{},plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(key)){
        if(scheme.finish)fullRuns++;else directRuns++;
        memo.set(key,measureGravity(candidate,options).catch(err=>{memo.delete(key);throw err;}));
    }
    return memo.get(key);
}
function save(file,contents){
    const tmp=file+'.tmp';
    writeFileSync(tmp,contents);
    renameSync(tmp,file);
}
async function sampleOpening(state){
    const geometry=geometryKey(state);
    const labelId=sha(stable([geometry,state.inventory]));
    const prefix=planScheme({...state,id:'opening-'+labelId.slice(0,24),title:'三层开局 · 第一次接球'});
    const scheme=WTrack.validate({...prefix,finish:null,connections:[],
        ball:{radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05},
        description:'仅验证12号静止释放后，4号能否按指定通道接球并出球。'});
    assert.deepEqual(WTrack.structuralIssues(scheme),[]);
    const local=await measureCached({plan:state,scheme});
    const caught=local.witness.some(v=>v.id===state.visits[1].id);
    const openingStatus=caught?'success':local.status==='censored'?'censored':'failure';
    return {state,geometry,labelId,openingStatus,local};
}
async function follow(record){
    // The same physical gate and the same downstream search cap apply to every opening.
    if(record.openingStatus!=='success')return null;
    const result=await designGravityThreeLayer({inventory:record.state.inventory,area,budget,beamWidth,seed},{
        initialStates:[record.state],allowLanding,measure:measureCached,concurrency:3,
    });
    for(const candidate of result.evidence)assert(!reservedLayouts.has(candidate.layout));
    assert(result.simulations<=budget);
    return result;
}
const all=[];
for(const extra of extras){
    const file=resolve(output,'evidence',extra.join('-')+'.json');
    if(existsSync(file)){
        const saved=read(file);
        assert.equal(saved.protocol,protocol);
        assert.equal(saved.rows.length,24);
        all.push(...saved.rows);
        continue;
    }
    const states=gravityThreeLayerOpenings(inventoryOf(extra),area);
    assert.equal(states.length,24);
    const rows=[];
    for(let i=0;i<states.length;i+=8)
        rows.push(...await Promise.all(states.slice(i,i+8).map(sampleOpening)));
    const qualifying=rows.filter(row=>row.openingStatus==='success');
    for(let i=0;i<qualifying.length;i+=2){
        const batch=qualifying.slice(i,i+2);
        const results=await Promise.all(batch.map(follow));
        for(const [j,row] of batch.entries())row.followup=results[j];
    }
    for(const row of rows)row.followup??=null;
    save(file,JSON.stringify({protocol,extra,rows})+'\n');
    all.push(...rows);
    console.log(JSON.stringify({extra,openings:rows.length,firstPassed:qualifying.length,
        finalFound:qualifying.filter(r=>r.followup?.best).length,probes:qualifying.reduce((n,r)=>n+r.followup.simulations,0)}));
}
assert(all.length===extras.length*24);
assert.equal(new Set(all.map(r=>r.labelId)).size,all.length);

const encoded=[];
for(const {graph,indices} of groupGravityCandidates(all,{version:MULTIDROP_VERSION})){
    const grouped=indices.map(i=>all[i]);
    assert.equal(grouped.length,12);
    const labels=grouped.map(row=>{
        if(row.openingStatus==='censored')return null;
        // A finite unsuccessful continuation search supplies no negative MK label.
        return {layout:row.labelId,through:Number(row.openingStatus==='success'),
            reached:row.followup?.best?1:null,time:row.followup?.best?.time_s??null};
    });
    if(!labels.some(Boolean))continue;
    assert(graph.choices.every(i=>graph.nodes[i].slice(-2).join(',')==='1,0'));
    const state=grouped[0].state,parent={visits:state.visits.slice(0,-1),
        entities:state.entities.filter(e=>e.id!==state.visits.at(-1).id)};
    encoded.push({parentKey:geometryKey(parent),kind:'three-layer-opening',graph,labels});
}
const old=Object.fromEntries(['train','validation','test'].map(name=>{
    const path='data/joint/'+name+'.jsonl';
    const s=readFileSync(resolve(ablation,path),'utf8');
    assert.equal(sha(s),baseline.files[path]);
    return [name,s];
}));
const addition=encoded.map(row=>JSON.stringify(row)).join('\n')+'\n';
const labels=encoded.flatMap(r=>r.labels).filter(Boolean);
const oldLabels=old.train.trim().split(/\r?\n/).flatMap(s=>JSON.parse(s).labels.filter(Boolean));
const existingIds=new Set(oldLabels.map(l=>l.layout));
assert.equal(oldLabels.length,1700);
assert(labels.every(label=>!existingIds.has(label.layout)));
const files={train:old.train+addition,validation:old.validation,test:old.test,'openings-only':addition};
for(const [name,text] of Object.entries(files))save(resolve(output,name+'.jsonl'),text);
const geometricKeys=new Set(all.map(row=>row.geometry));
const validated=all.filter(row=>row.followup?.best);
const summary={settings,protocol,contexts:all.length,groups:encoded.length,uniqueOpeningGeometries:geometricKeys.size,
    firstPassed:labels.filter(r=>r.through===1).length,firstFailed:labels.filter(r=>r.through===0).length,
    censored:all.length-labels.length,finalFound:validated.length,finalUnknown:labels.filter(r=>r.reached===null).length,
    uniqueFinalWinners:new Set(validated.map(row=>row.followup.best.layout)).size,
    followupProbes:all.reduce((n,row)=>n+(row.followup?.simulations??0),0),
    oldTrain:oldLabels.length,newTrain:oldLabels.length+labels.length,excludedStocks:reservedStocks.size,
    simulationCallsThisProcess:{opening:directRuns,followup:fullRuns},
    files:Object.fromEntries(Object.entries(files).map(([k,v])=>[k,sha(v)]))};
save(resolve(output,'dataset-summary.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary));

