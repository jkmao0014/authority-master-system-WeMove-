import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {PROJECT_ROOT,sha} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const source=resolve(root,'output/gravity-start-three-layer-beam-ablation');
const target=resolve(root,'output/gravity-start-three-layer-pruning-audit');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const asArchived=value=>JSON.parse(JSON.stringify(value));
const result=read(resolve(source,'evaluation-result.json'));
const protocol=read(resolve(source,'protocol.json'));
assert.equal(protocol.physicsRevision,revision);
assert.equal(protocol.version,THREE_SEARCH_VERSION);
const cases=result.summary.filter(r=>r.arm==='rules'&&r.best&&result.summary.some(j=>
    j.arm==='joint'&&!j.best&&j.seed===r.seed&&j.extra.join()===r.extra.join()));
assert.equal(cases.length,4);
const checkpoint=resolve(root,'output/gravity-start-gcn-v2-ablation/models/joint/model.pt');
assert.equal(sha(readFileSync(checkpoint)),protocol.checkpoints.joint);
const inventoryFor=extra=>{
    const stock=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const model of extra)stock[model]++;
    return stock;
};

function prefixKey(plan,n){
    const visits=plan.visits.slice(0,n),live=new Set(visits.map(v=>v.id));
    const routeIds=new Set(plan.visits.map(v=>v.id));
    const upper=plan.entities.filter(e=>live.has(e.id)&&e.center_mm[2]>24);
    const entities=plan.entities.filter(e=>live.has(e.id)||(!routeIds.has(e.id)
        &&upper.some(p=>p.center_mm[2]>e.center_mm[2]&&
            p.center_mm[0]===e.center_mm[0]&&p.center_mm[1]===e.center_mm[1])));
    return geometryKey({visits,entities});
}

function stagesOnPath(targetRow){
    const {plan,flight}=targetRow;
    const catchIndex=plan.visits.findIndex(v=>v.id===flight.to);
    assert(catchIndex>=2);
    const named=[['opening',2]];
    for(let i=2;i<catchIndex;i++)named.push(['middle-'+(i-1),i+1]);
    named.push(['second-drop-mid-'+(catchIndex-2),catchIndex+1]);
    for(let last=catchIndex+1;last<plan.visits.length-1;last++){
        const depth=last-catchIndex;
        named.push([depth===1?'frontier-after-drop':'frontier-lower-'+(depth-1),last]);
        named.push(['lower-'+depth,last+1]);
    }
    return named.map(([phase,n])=>({phase,key:prefixKey(plan,n)}));
}

const describe=(candidate,stage,loss)=>{
    if(!candidate)return {status:'absent',cause:stage?'not-in-candidate-pool':'stage-not-reached'};
    return {...candidate,status:candidate.keptAt===null?'pruned':'kept',
        cause:candidate.keptAt!==null?null:loss??'past-selection-cutoff'};
};

function pathComparison(row,traces){
    return stagesOnPath(row).map(({phase,key})=>{
        const states=Object.fromEntries(Object.entries(traces).map(([name,trace])=>{
            const stage=trace.find(entry=>entry.phase===phase);
            const candidate=stage?.candidates.find(c=>c.key===key);
            const loss=stage?.rejected?.find(x=>x.key===key)?.reason;
            return [name,describe(candidate,stage,loss)];
        }));
        return {phase,key,...states};
    });
}

async function replay(archived,ranker){
    const traces=[];
    const observations=new Map(archived.evidence.map(row=>[row.layout,row]));
    const consumed=new Set();
    const replayed=await designGravityThreeLayer({
        inventory:inventoryFor(archived.extra),area:protocol.area,beamWidth:protocol.beamWidth,
        budget:protocol.budget,seed:archived.seed,
    },{
        ranker,concurrency:3,trace:record=>traces.push(record),
        measure:(candidate,{additionalLandingIds})=>{
            const entry=observations.get(candidate.layout);
            assert(entry,'a future search rule generated a new simulation; archived run cannot be replayed');
            assert(!consumed.has(candidate.layout));
            assert.deepEqual(asArchived(candidate.plan),entry.plan);
            assert.deepEqual(asArchived(candidate.flight),entry.flight);
            assert.deepEqual(additionalLandingIds,[entry.flight.to]);
            consumed.add(candidate.layout);
            return entry.observation;
        },
    });
    assert.equal(consumed.size,observations.size);
    for(const key of ['ranked','phases','simulations','passes','secondCatch','unresolved','best','evidence'])
        assert.deepEqual(asArchived(replayed[key]),archived[key],archived.arm+' '+key);
    return traces;
}

const audit=[];
mkdirSync(target,{recursive:true});
const ranker=await startGravityRanker(checkpoint);
try{
    for(const round of cases){
        const id=round.extra.join('-')+'-'+round.seed;
        const files=Object.fromEntries(['rules','joint'].map(arm=>[arm,resolve(source,'rounds',id+'-'+arm+'.json')]));
        const archived=Object.fromEntries(Object.entries(files).map(([arm,file])=>[arm,read(file)]));
        assert(Object.values(archived).every(record=>record.signature===protocol.signature));
        const traces={rules:await replay(archived.rules,null),joint:await replay(archived.joint,ranker)};
        const path=pathComparison(archived.rules.best,traces);
        assert(path.every(s=>s.rules.status==='kept'),'winning rule path must be traversed');
        const firstLoss=path.find(s=>s.joint.status!=='kept');
        assert(firstLoss,'joint did not simulate the rule winner');
        const rulePasses=archived.rules.evidence.filter(x=>x.observation.status==='success');
        const firstLossByPhase={};
        for(const route of rulePasses){
            const divergence=pathComparison(route,traces).find(s=>s.joint.status!=='kept');
            const stage=divergence?.phase??'also-simulated';
            firstLossByPhase[stage]=(firstLossByPhase[stage]??0)+1;
        }
        const competing=traces.joint.find(s=>s.phase===firstLoss.phase)?.candidates.filter(c=>
            c.keptAt!==null&&c.bucket===firstLoss.joint.bucket)??[];
        const item={id,extra:round.extra,seed:round.seed,
            simulations:{rules:archived.rules.simulations,joint:archived.joint.simulations},
            winningTime_s:archived.rules.best.time_s,rulePasses:rulePasses.length,firstLoss,competing,
            firstLossByPhase,originalRoundSha256:Object.fromEntries(Object.entries(files).map(([arm,file])=>[arm,sha(readFileSync(file))])),
            path};
        audit.push(item);
        writeFileSync(resolve(target,id+'.json'),JSON.stringify({summary:item,traces},null,2)+'\n');
        console.log(JSON.stringify({id,firstLoss,rulePasses:rulePasses.length,firstLossByPhase}));
    }
}finally{
    ranker.close();
}

const aggregate={};
for(const row of audit)for(const [stage,count] of Object.entries(row.firstLossByPhase))
    aggregate[stage]=(aggregate[stage]??0)+count;
writeFileSync(resolve(target,'audit-summary.json'),JSON.stringify({
    sourceProtocol:protocol.signature,checkpointSha256:protocol.checkpoints.joint,
    replayedSimulations:audit.reduce((n,r)=>n+r.simulations.rules+r.simulations.joint,0),
    firstLossByPhase:aggregate,cases:audit,
},null,2)+'\n');

