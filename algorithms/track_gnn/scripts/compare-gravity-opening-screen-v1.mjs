import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {resolve} from 'node:path';
import {revision} from '../../../packages/marble-physics/bullet.mjs';
import {geometryKey,startGravityRanker} from './lib/gravity-action-graph-v1.mjs';
import {gravityModel,measureGravity} from './lib/gravity-start-search-v1.mjs';
import {designGravityThreeLayer,gravityThreeLayerOpenings,THREE_SEARCH_VERSION} from './lib/gravity-three-layer-search-v1.mjs';
import {PROJECT_ROOT,sha,stable} from './lib/platform-simulation.mjs';
import {renderedCatalog} from './lib/rendered-catalog-v1.mjs';
import {planScheme} from './lib/rendered-two-layer-plans-v1.mjs';

const root=resolve(PROJECT_ROOT,'../../output');
const previous=resolve(root,'gravity-start-gcn-4580-ranking-v1');
const out=resolve(root,'gravity-start-opening-screen-v1');
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const baseline=read(resolve(previous,'search-comparison.json'));
const {experiment}=baseline;
const checkpoint=resolve(previous,'model.pt');
const checkpointSha256=sha(readFileSync(checkpoint));
assert.equal(checkpointSha256,baseline.settings.weights.after);
assert.equal(revision,experiment.physicsRevision);
assert.equal(THREE_SEARCH_VERSION,experiment.searchVersion);
for(const [file,hash] of Object.entries(experiment.searchSources))
    assert.equal(sha(readFileSync(new URL('./lib/'+file+'.mjs',import.meta.url))),hash);
const settings={reference:baseline.signature,checkpointSha256,revision,area:experiment.area,
    budget:experiment.budgetPerLayer,beamWidth:experiment.beamWidth,landingPolicy:experiment.landingPolicy,
    workers:3,concurrency:6,cache:false,openingFilter:'ordered-first-catch-and-outlet'};
const signature=sha(stable(settings));
mkdirSync(resolve(out,'rounds'),{recursive:true});
const {WTrack}=renderedCatalog(),{profile:{ball}}=gravityModel();

async function screen(inventory){
    const unique=new Map();
    for(const state of gravityThreeLayerOpenings(inventory,settings.area)){
        const key=geometryKey(state);
        if(!unique.has(key))unique.set(key,state);
    }
    const rows=[...unique].map(([key,state])=>({key,state}));
    assert(settings.budget-rows.length>=36,'The remaining search budget must support the original search.');
    let next=0;
    await Promise.all(Array.from({length:settings.concurrency},async()=>{
        while(next<rows.length){
            const row=rows[next++],receiver=row.state.visits[1];
            const prefix=planScheme({...row.state,id:'screen-'+row.key.slice(0,20),title:'三层开局接球验证'});
            const scheme=WTrack.validate({...prefix,ball,finish:null,connections:[]});
            assert.deepEqual(WTrack.structuralIssues(scheme),[]);
            const observation=await measureGravity({plan:row.state,scheme});
            row.status=observation.witness.some(visit=>visit.id===receiver.id)?'passed':
                observation.status==='censored'?'unresolved':'missed';
            row.observation=observation;
        }
    }));
    return rows;
}

async function run(input,ranker,referenceOpening,filtered){
    const started=performance.now();
    const pretested=filtered?await screen(input.inventory):[];
    const eligible=pretested.filter(row=>row.status==='passed');
    const initialStates=filtered?(eligible.length?eligible:pretested.filter(row=>row.status==='unresolved'))
        .map(row=>row.state):undefined;
    const remainingBudget=settings.budget-pretested.length;
    let opening=[];
    const result=initialStates?.length===0?null:await designGravityThreeLayer({...input,budget:remainingBudget},{
        ranker,initialStates,concurrency:settings.concurrency,landingPolicy:settings.landingPolicy,
        trace:event=>{if(event.phase==='opening')opening=event.candidates;},
    });
    const elapsed_s=(performance.now()-started)/1000;
    const fullTrials=result?.simulations??0;
    assert(pretested.length+fullTrials<=settings.budget);
    const referenceRank=opening.find(row=>row.key===referenceOpening);
    return {elapsed_s,pretests:pretested.length,pretestPass:eligible.length,pretestUnresolved:
        pretested.filter(row=>row.status==='unresolved').length,fullTrials,totalTrials:pretested.length+fullTrials,
        remainingBudget,referenceStatus:pretested.find(row=>row.key===referenceOpening)?.status??null,
        retained:referenceRank?.keptAt!=null,rank:referenceRank?.rank??null,opening,
        pretestEvidence:pretested.map(({key,status,observation})=>({key,status,observation})),
        mainPass:result?.phases.some(phase=>!phase.phase.startsWith('recovery-')&&phase.passed>0)??false,
        fallback:result?.phases.some(phase=>phase.phase==='recovery-second-drop')??false,
        time_s:result?.best?.time_s??null,blocks:result?.best?.blocks??null,best:result?.best??null,phases:result?.phases??[]};
}

const trials=new Array(baseline.rows.length);
let next=0;
await Promise.all(Array.from({length:settings.workers},async()=>{
    const ranker=await startGravityRanker(checkpoint);
    try{
        while(next<trials.length){
            const i=next++,previous=baseline.rows[i],{extra,seed,referenceOpening}=previous;
            const file=resolve(out,'rounds',extra.join('-')+'-'+seed+'.json');
            if(existsSync(file)){
                const saved=read(file);
                if(saved.signature===signature){trials[i]=saved;continue;}
            }
            const inventory=Object.fromEntries(Array.from({length:12},(_,i)=>[String(i+1),1]).concat([['MK',1]]));
            for(const n of extra)inventory[n]++;
            const input={inventory,seed,area:settings.area,beamWidth:settings.beamWidth};
            const result={signature,extra,seed,referenceOpening,twoTime_s:previous.after.layers[2].time_s,
                platform:{time_s:previous.platform.layers[3].time_s,mainPass:previous.platform.layers[3].mainPass,
                    retained:previous.platform.opening.keptAt!=null,combinedTime_s:previous.platform.time_s}};
            for(const arm of i%2?['screened','control']:['control','screened']){
                const row=await run(input,ranker,referenceOpening,arm==='screened');
                row.combinedTime_s=Math.max(row.time_s??0,result.twoTime_s??0)||null;
                result[arm]=row;
            }
            assert.equal(result.control.time_s,previous.after.layers[3].time_s);
            assert.equal(result.control.mainPass,previous.after.layers[3].mainPass);
            assert.equal(result.control.retained,previous.after.opening.keptAt!=null);
            writeFileSync(file+'.tmp',JSON.stringify(result)+'\n');
            renameSync(file+'.tmp',file);
            trials[i]=result;
            console.log(JSON.stringify({extra,seed,openingPass:result.screened.pretestPass,
                reference:result.screened.referenceStatus,retained:result.screened.retained,
                mainPass:result.screened.mainPass,times:[result.control.time_s,result.screened.time_s],
                elapsed:[result.control.elapsed_s,result.screened.elapsed_s]}));
        }
    }finally{ranker.close();}
}));
const mean=values=>values.length?values.reduce((a,b)=>a+b,0)/values.length:null;
const median=values=>{
    const sorted=[...values].sort((a,b)=>a-b),middle=Math.floor(sorted.length/2);
    return sorted.length%2?sorted[middle]:(sorted[middle-1]+sorted[middle])/2;
};
const summary=Object.fromEntries(['platform','control','screened'].map(arm=>{
    const rows=trials.map(row=>row[arm]),passing=rows.map(row=>row.time_s).filter(Number.isFinite);
    return [arm,{retained:rows.filter(row=>row.retained).length,mainPass:rows.filter(row=>row.mainPass).length,
        finishPass:passing.length,mean_s:mean(passing),longest_s:passing.length?Math.max(...passing):null,
        combinedMean_s:mean(rows.map(row=>row.combinedTime_s).filter(Number.isFinite)),
        ...(arm==='platform'?{}:{medianRuntime_s:median(rows.map(row=>row.elapsed_s)),
            meanTrials:mean(rows.map(row=>row.totalTrials))})}];
}));
const paired=trials.map(row=>(row.screened.time_s??0)-(row.control.time_s??0));
const differences={longer:paired.filter(d=>d>1e-10).length,shorter:paired.filter(d=>d< -1e-10).length,
    tied:paired.filter(d=>Math.abs(d)<=1e-10).length};
const report={signature,settings,summary,differences,trials};
writeFileSync(resolve(out,'search-comparison.json'),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({summary,differences}));
