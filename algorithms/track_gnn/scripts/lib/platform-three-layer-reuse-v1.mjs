import {Worker} from 'node:worker_threads';
import {boundaryScorer} from './rendered-pose3d-boundary-scorer-v1.mjs';
import {candidateStock,validatePose3dInput} from './rendered-pose3d-web-search-v7.mjs';
import {searchReuseWithCatch,reuseOpening,reuseStartVariants,reuseTailChoices,REUSE_SEARCH_VERSION,REUSE_SEARCH_METHOD}
    from './rendered-three-layer-reuse-search-v1.mjs';
import {countsByPhysicalSize} from './rendered-physical-count-portfolio-v1.mjs';
import {MODEL_ID} from './rendered-pose3d-model-v8.mjs';
import {nativeKey} from './rendered-pose3d-search-v2.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';

export {REUSE_SEARCH_VERSION};

export async function compareReuseCandidates(entries,signal){
    let index=0;
    const results=new Array(entries.length);
    async function consume(){
        while(index<entries.length){
            signal.throwIfAborted();
            const i=index++,entry=entries[i];
            const worker=new Worker(new URL('../run-rendered-reuse-drop-worker.mjs',import.meta.url));
            try{
                results[i]=await new Promise((resolve,reject)=>{
                    const timeout=setTimeout(()=>finish({label:{status:'censored',reason:'reuse-probe-wall-time'}}),35000);
                    const abort=()=>{cleanup();reject(signal.reason);};
                    const cleanup=()=>{
                        clearTimeout(timeout);
                        signal.removeEventListener('abort',abort);
                    };
                    const finish=value=>{cleanup();resolve(value);};
                    worker.once('message',finish);
                    worker.once('error',error=>finish({label:{status:'execution-error',reason:error.message}}));
                    worker.once('exit',code=>finish({label:{status:'execution-error',reason:'reuse-worker-exit-'+code}}));
                    signal.addEventListener('abort',abort,{once:true});
                    worker.postMessage(entry);
                    if(signal.aborted)abort();
                });
            }finally{await worker.terminate();}
        }
    }
    await Promise.all(Array.from({length:Math.min(4,entries.length)},consume));
    return results;
}

function reuseEntry(row,environmentHash){
    const candidateId='three-reuse-'+row.key.slice(0,24);
    const {predicted,plan,flights}=row;
    const stock=candidateStock({plan});
    return {candidateId,environmentHash,
        static:{geometryFamily:'rendered-pose3d',plan,flights,
            scheme:{...row.scheme,scheme_id:candidateId,name:'三层轨道 · '+stock.totalEntities+'块',
                description:'同一块积木通过两条通道，随后由下一层积木接球。'}},
        prediction:{...stock,kind:'prefix-search',modelId:MODEL_ID,fullPose3d:true,fromEmptyScene:true,
            searchMethod:REUSE_SEARCH_METHOD,searchRevision:REUSE_SEARCH_VERSION,
            notCalibratedProbability:true,captureScore:predicted.probability,
            valueProxy:predicted.score,predictedMovingTime_s:predicted.movingTime_s,
            repeatedPassageVisits:row.usage.repeatedPassageVisits,reusedBodies:row.usage.reusedBodies}};
}

function byMeasuredDuration(rows){
    return rows
        .filter(row=>row.label.status==='success')
        .sort((a,b)=>b.label.captureTime_s-a.label.captureTime_s||a.entry.candidateId.localeCompare(b.entry.candidateId));
}

function openingOf(row){
    return reuseOpening(row.entry.static.plan).join('>');
}

function chooseMeasuredOpenings([first,...rest]){
    if(!first)return [];
    const winner=reuseOpening(first.entry.static.plan);
    const newStart=rest.find(row=>reuseOpening(row.entry.static.plan)[0]!==winner[0]);
    const alternative=newStart??rest.find(row=>openingOf(row)!==winner.join('>'))??rest[0];
    return alternative?[first,alternative]:[first];
}

async function probeAlternativeOpenings(pool,measured,input,environmentHash,signal,score,budget){
    if(budget===0)return [];
    const [first,...others]=byMeasuredDuration(measured);
    const winner=first?reuseOpening(first.entry.static.plan):[];
    const attempted=new Set(measured.map(row=>nativeKey(row.entry.static.plan)));
    const groups=new Map();
    const shortest=[...pool].sort((a,b)=>a.plan.visits.length-b.plan.visits.length||b.predicted.score-a.predicted.score);
    for(const row of shortest){
        if(attempted.has(row.key))continue;
        const opening=reuseOpening(row.plan);
        if(opening[0]===winner[0])continue;
        if(!groups.has(opening[0]))groups.set(opening[0],[]);
        const group=groups.get(opening[0]);
        const catcher=row.plan.entities.find(entity=>entity.id===row.flights[0].to);
        const root=row.plan.entities.find(entity=>entity.id===row.plan.visits[0].id);
        const catchSpan=Math.abs(catcher.center_mm[0]-root.center_mm[0])+Math.abs(catcher.center_mm[1]-root.center_mm[1]);
        const family=opening.join('>')+':'+catcher.model+':'+catchSpan;
        if(!group.some(candidate=>candidate.family===family))group.push({row,family});
    }
    const substitutions=new Map();
    for(const source of [first,...others.slice(0,3)].filter(Boolean)){
        signal.throwIfAborted();
        const {plan,flights}=source.entry.static;
        for(const row of reuseStartVariants(plan,flights[0],input)){
            const start=reuseOpening(row.plan)[0];
            if(start===winner[0]||attempted.has(row.key)||substitutions.has(start))continue;
            substitutions.set(start,{row,source:'compatible-start',family:null});
            attempted.add(row.key);
        }
    }
    const proposals=[];
    const starts=new Set([...substitutions.keys(),...groups.keys()]);
    const buckets=[...starts].map(start=>[substitutions.get(start),...(groups.get(start)??[])
        .map(candidate=>({...candidate,source:'independent-opening'}))].filter(Boolean));
    for(let rank=0;proposals.length<budget&&buckets.some(group=>group[rank]);rank++){
        for(const group of buckets){
            if(group[rank]&&proposals.length<budget)proposals.push(group[rank]);
        }
    }
    const scores=proposals.length?await score(proposals.map(({row})=>({kind:'route',
        input:staticRoute({plan:row.plan},input.nativeInventory)}))):[];
    const entries=proposals.map(({row},index)=>reuseEntry({...row,predicted:scores[index]},environmentHash));
    const results=await compareReuseCandidates(entries,signal);
    return entries.map((entry,index)=>({entry,label:results[index].label,source:proposals[index].source}));
}

export async function extendMeasuredRoutes(rows,input,environmentHash,signal,score,budget){
    const seen=new Set(rows.map(row=>nativeKey(row.entry.static.plan)));
    const added=[],rounds=[];
    const seeds=byMeasuredDuration(rows);
    const roundsLimit=4;
    for(let round=0;round<roundsLimit;round++){
        if(added.length>=budget||!seeds.length)break;
        signal.throwIfAborted();
        const parent=seeds.shift(),seed=parent.entry;
        const width=Math.ceil((budget-added.length)/Math.min(3,roundsLimit-round));
        const proposals=reuseTailChoices(seed.static.plan,seed.static.flights[0],input,seen,width);
        if(!proposals.length)continue;
        for(const row of proposals)seen.add(row.key);
        const predicted=await score(proposals.map(row=>({kind:'route',input:staticRoute({plan:row.plan},input.nativeInventory)})));
        const entries=proposals.map((row,index)=>reuseEntry({...row,predicted:predicted[index]},environmentHash));
        const measured=await compareReuseCandidates(entries,signal);
        const outcomes=entries.map((entry,index)=>({entry,label:measured[index].label}));
        const passed=byMeasuredDuration(outcomes);
        added.push(...outcomes);
        seeds.unshift(...passed);
        if(!passed.length)seeds.push(parent);
        rounds.push({source:seed.candidateId,sourceBlocks:seed.prediction.totalEntities,
            trials:outcomes.map(({entry,label},index)=>({candidateId:entry.candidateId,
                model:proposals[index].model,heading:proposals[index].heading,
                status:label.status,reason:label.reason,captureTime_s:label.captureTime_s??null}))});
    }
    return {added,rounds};
}

export async function supplementThreeLayerReuse({arm,...raw},environmentHash,signal,{limit,tailBudget=0,openingBudget=0}){
    const input=validatePose3dInput(raw);
    if(input.minimumLayers!==3||input.maxLayers!==3)throw Error('此搜索仅适用于三层轨道');
    const scorer=await boundaryScorer({entryScript:'ml/serve_rendered_reuse_drop_v1.py'});
    const cancel=()=>scorer.close();
    signal.addEventListener('abort',cancel,{once:true});
    let proposed,rows,extension,alternatives;
    try{
        signal.throwIfAborted();
        proposed=await searchReuseWithCatch(input,{score:scorer.score,limit,signal,includeOpenings:openingBudget>0});
        const entries=proposed.entries.map(row=>reuseEntry(row,environmentHash));
        const measured=await compareReuseCandidates(entries,signal);
        rows=entries.map((entry,i)=>({entry,label:measured[i].label}));
        extension=await extendMeasuredRoutes(rows,input,environmentHash,signal,scorer.score,tailBudget);
        rows.push(...extension.added);
        alternatives=await probeAlternativeOpenings(proposed.openingPool??[],rows,input,environmentHash,signal,scorer.score,openingBudget);
        rows.push(...alternatives);
    }finally{
        signal.removeEventListener('abort',cancel);
        scorer.close();
    }
    const successful=byMeasuredDuration(rows);
    if(rows.length&&rows.every(row=>row.label.status==='execution-error'))
        throw Error('三层回穿仿真失败 · '+rows[0].label.reason);
    const outcomesByCount={};
    for(const {entry,label:{status}} of rows){
        const count=entry.prediction.totalEntities;
        const outcomes=outcomesByCount[count]??={};
        outcomes[status]=(outcomes[status]??0)+1;
    }
    return {
        entries:(openingBudget>0?chooseMeasuredOpenings(successful):successful.slice(0,2)).map(row=>row.entry),
        diagnostics:{version:REUSE_SEARCH_VERSION,...proposed.diagnostics,probed:rows.length,
            tailProbeBudget:tailBudget,tailProbed:extension.added.length,tailRounds:extension.rounds,
            openingProbeBudget:openingBudget,openingProbed:alternatives.length,
            openingTrials:alternatives.map(row=>({candidateId:row.entry.candidateId,opening:openingOf(row),
                source:row.source,status:row.label.status,reason:row.label.reason,captureTime_s:row.label.captureTime_s??null})),
            passedOpenings:countsByPhysicalSize(successful,openingOf),
            passed:successful.length,failed:rows.filter(m=>m.label.status==='failure').length,
            censored:rows.filter(m=>m.label.status==='censored').length,
            errors:rows.filter(m=>m.label.status==='execution-error').length,
            outcomesByCount,passedByCount:countsByPhysicalSize(successful,row=>row.entry.prediction.totalEntities),
            bestTime_s:successful[0]?.label.captureTime_s??null,
            bestBlocks:successful[0]?.entry.prediction.totalEntities??null},
    };
}
