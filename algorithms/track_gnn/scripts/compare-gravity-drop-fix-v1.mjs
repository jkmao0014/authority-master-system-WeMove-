import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,existsSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {designGravityThreeLayer} from './lib/gravity-three-layer-search-v1.mjs';
import {naturalDropActions} from './lib/two-layer-natural-drop.mjs';
import {measureGravity} from './lib/gravity-start-search-v1.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..'),prior=resolve(root,'output/gravity-start-short-ablation-v1');
const out=resolve(root,'output/gravity-start-drop-pruning-audit');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const recovering=process.argv.includes('--recovery');
const old=read(resolve(prior,'search-protocol.json'));
assert.equal(old.physicsRevision,revision);
const targeted=read(resolve(out,'direct-probe.json'));
const key=geometryKey;
const family=kind=>r=>r.group===kind&&r.observation.status==='success';
const arc=targeted.results.find(family('missing-arc'));
assert(arc);
const parent={...arc.state,entities:arc.state.entities.filter(e=>e.id!==arc.flight.to),visits:arc.state.visits.slice(0,-1)};
const options={entrySpeedMps:1.3};
const produce=opts=>naturalDropActions(parent,old.area,{...options,...opts});
const all=produce({});
const modes=['straight','quarter-arc','center-elbow'];
assert.deepEqual(all.map(r=>key(r.state)).sort(),modes.flatMap(receiverKind=>produce({receiverKind}))
    .map(r=>key(r.state)).sort(),'mixed generation must retain every eligible mode');
assert(all.some(r=>key(r.state)===arc.id));
const arcCheck=await measureGravity(arc,{additionalLandingIds:[arc.flight.to]});
assert.deepEqual(arcCheck,arc.observation);
const full=resolve(root,'output/gravity-start-gcn-full-v1/model.pt');
assert.equal(sha(readFileSync(full)),old.checkpoints.full);
const signature=sha(stable({baseline:old.signature,revision,
    dropLogic:sha(readFileSync(new URL('./lib/two-layer-natural-drop.mjs',import.meta.url))),
    searchLogic:sha(readFileSync(new URL('./lib/gravity-three-layer-search-v1.mjs',import.meta.url)))}));
const memo=new Map();
function measure(row,options){
    const {scheme,plan}=row;
    const key=sha(stable([scheme.definitions,scheme.instances,scheme.start,scheme.finish,scheme.ball,options,
        plan.visits.map(v=>[v.id,v.input,v.output])]));
    if(!memo.has(key))memo.set(key,measureGravity(row,options).catch(err=>{memo.delete(key);throw err;}));
    return memo.get(key);
}
const inventoryFor=extra=>{
    const counts=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
    for(const m of extra)counts[m]++;
    return counts;
};
const oldRules=read(resolve(out,'baseline-rule.json'));
const stockRun=[];
const archive=resolve(out,recovering?'recovery-rounds':'after-rounds');
mkdirSync(archive,{recursive:true});
async function run(extra,seed,ranker,arm){
    const path=resolve(archive,extra.join('-')+'-'+seed+'-'+arm+'.json');
    if(existsSync(path)){
        const saved=read(path);
        if(saved.signature===signature)return saved;
    }
    const trace=[];
    const r=await designGravityThreeLayer({inventory:inventoryFor(extra),area:old.area,
        budget:old.budget,beamWidth:old.beamWidth,seed},{ranker,measure,trace:x=>trace.push(x),concurrency:4,landingPolicy:recovering?'fallback':'mixed'});
    assert(r.simulations<=old.budget);
    assert.equal(r.evidence.length,r.simulations);
    const saved={signature,extra,seed,arm,trace,...r};
    writeFileSync(path,JSON.stringify(saved)+'\n');
    return saved;
}
const ranker=await startGravityRanker(full);
try{
    for(const extra of old.stocks){
        for(const seed of old.seeds){
            const a=read(resolve(prior,'rounds',extra.join('-')+'-'+seed+'-full.json'));
            assert.equal(a.signature,old.signature);
            const tasks=[run(extra,seed,ranker,'full')];
            if(extra.join(',')==='8,10,10')tasks.push(run(extra,seed,null,'rules'));
            const [b,rules]=await Promise.all(tasks);
            const afterRule=rules?{before:oldRules.find(r=>r.seed===seed),after:rules}:null;
            stockRun.push({extra,seed,before:a,after:b,rule:afterRule});
            console.log(JSON.stringify({extra,seed,old:a.best?.time_s??null,new:b.best?.time_s??null,
                second:[a.secondCatch,b.secondCatch],rules:rules?[afterRule.before.best?.time_s??null,rules.best?.time_s??null]:undefined}));
        }
    }
}finally{ranker.close();}

function prefix(plan,n){
    const visits=plan.visits.slice(0,n),live=new Set(visits.map(v=>v.id));
    const routeIds=new Set(plan.visits.map(v=>v.id));
    const upper=plan.entities.filter(e=>live.has(e.id)&&e.center_mm[2]>24);
    const entities=plan.entities.filter(e=>live.has(e.id)||(!routeIds.has(e.id)&&upper.some(p=>
        p.center_mm[2]>e.center_mm[2]&&p.center_mm[0]===e.center_mm[0]&&p.center_mm[1]===e.center_mm[1])));
    return key({visits,entities});
}
function auditRoute(row,events,recover=false){
    const catchIndex=row.plan.visits.findIndex(v=>v.id===row.flight.to);
    const named=[['opening',2],...Array.from({length:catchIndex-2},(_,i)=>['middle-'+(i+1),i+3]),
        ['second-drop-mid-'+(catchIndex-2),catchIndex+1]];
    if(recover)named[named.length-1][0]='recovery-second-drop';
    return named.map(([phase,n])=>{
        const value=prefix(row.plan,n);
        const trace=events.find(e=>e.phase===phase);
        const candidate=trace?.candidates.find(c=>c.key===value);
        return {phase,total:trace?.candidates.length??0,rank:candidate?.rank??null,
            inBucket:candidate?.rankInGroup??null,keptAt:candidate?.keptAt??null};
    });
}
const traces=read(resolve(out,'before-traces.json')).stages;
const ruleWinner=oldRules.find(r=>r.best)?.best;
assert(ruleWinner);
const legacyRoute=targeted.results.find(family('legacy'));
const tested=stockRun.filter(r=>r.extra.join(',')==='8,10,10');
const diagnosis=tested.map(r=>({
    seed:r.seed,ruleWinner:{before:auditRoute(ruleWinner,traces.find(x=>x.seed===r.seed).trace),after:auditRoute(ruleWinner,r.after.trace)},
    legacySuccess:{before:auditRoute(legacyRoute,traces.find(x=>x.seed===r.seed).trace),after:auditRoute(legacyRoute,r.after.trace)},
    omittedCurve:{before:auditRoute(arc,traces.find(x=>x.seed===r.seed).trace),after:auditRoute(arc,r.after.trace,recovering)},
}));
for(const d of diagnosis){
    assert(d.ruleWinner.before[0].keptAt);
    assert(d.ruleWinner.before.at(-1).rank&&!d.ruleWinner.before.at(-1).keptAt);
    assert.equal(d.omittedCurve.before.at(-1).rank,null);
    assert(d.omittedCurve.after.at(-1).rank);
}
function score(which){
    const measured=stockRun.map(r=>r[which]);
    const passes=measured.filter(r=>r.best);
    return {success:passes.length,stocks:new Set(passes.map(r=>r.extra.join(','))).size,
        longest_s:passes.length?Math.max(...passes.map(x=>x.best.time_s)):null};
}
const before=score('before'),after=score('after');
const tiers=Object.fromEntries([...new Set(targeted.results.map(x=>x.group))].map(group=>{
    const rows=targeted.results.filter(r=>r.group===group);
    return [group,{tried:rows.length,passed:rows.filter(r=>r.observation.status==='success').length}];
}));
const compact=r=>({simulations:r.simulations,secondCatch:r.secondCatch,passes:r.passes,time_s:r.best?.time_s??null});
const rows=stockRun.map(r=>({extra:r.extra,seed:r.seed,before:compact(r.before),after:compact(r.after),
    rules:r.rule?{before:compact(r.rule.before),after:compact(r.rule.after)}:null}));
const report={signature,before,after,tiers,diagnosis,rows,confirmedArc:{layout:arc.layout,time_s:arc.observation.time_s,model:arc.flight.receiverModel},
    legacyMixedCounts:{rings:targeted.results.length,mixedFixtureCount:all.length}};
writeFileSync(resolve(out,recovering?'recovery-result.json':'result.json'),JSON.stringify(report,null,2)+'\n');
writeFileSync(resolve(out,'arc-witness.json'),JSON.stringify(arc.scheme,null,2)+'\n');
console.log(JSON.stringify({before,after,tiers,diagnosis}));

