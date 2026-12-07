// Read-only diagnostics. Event windows are observer windows, not isolated friction measurements.
import { stable } from './extended-scope-data-protocol.mjs';
export const need=(ok,message)=>{if(!ok)throw Error('P54H-'+message);};
export function finite(value){
    if(typeof value==='number')need(Number.isFinite(value),'non-finite');
    else if(value&&typeof value==='object')for(const child of Object.values(value))finite(child);
    return value;
}
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z);
export const statistics=values=>values.length?{count:values.length,min:Math.min(...values),max:Math.max(...values),mean:values.reduce((a,b)=>a+b,0)/values.length}:null;
export function turnFacts(visits){
    let run=0,same=0,maxRun=0,maxSame=0,last=null,count=0;
    for(const v of visits){
        const delta=v.outputDir===null||v.outputDir===undefined?0:(v.outputDir-v.inputDir+4)%4;
        if(delta){count++;run++;same=delta===last?same+1:1;last=delta;}
        else{run=0;same=0;last=null;}
        maxRun=Math.max(maxRun,run);maxSame=Math.max(maxSame,same);
    }
    return{turnCount:count,maximumConsecutiveTurns:maxRun,maximumSameDirectionTurns:maxSame};
}
export function auditRoute(row,record,cohort){
    need(row.reservedRole==='train-new'&&record.reservedRole==='train-new','train-only');
    need(row.candidateId===record.candidateId,'candidate-id');
    need(record.runStatus==='completed'&&!record.executionError&&record.evaluation.labelMask===true,'valid-physical-record');
    need(typeof record.evaluation.captured==='boolean'&&record.evaluation.captured===(record.termination==='captured')
        &&record.evaluation.captureLabel===Number(record.evaluation.captured),'capture-binding');
    need(stable(record.physics)===stable(row.static.physics),'physics-mismatch');
    need(record.formalTrainingEligible===false,'development-only');
    finite(record);
    const samples=record.trajectory,visits=row.static.visits,events=record.evaluation.visits;
    need(samples.length>1&&samples[0].time===0,'trajectory-origin');
    const cumulative=[0];
    for(let i=1;i<samples.length;i++){
        need(Math.abs(samples[i].time-i*record.physics.timeStep)<1e-7,'sample-step');
        need(samples[i].speed>=0&&Array.isArray(samples[i].contacts),'sample-shape');
        cumulative.push(cumulative.at(-1)+distance(samples[i],samples[i-1]));
    }
    for(const sample of samples)need(Number.isFinite(sample.speed)&&Math.abs(sample.speed-Math.hypot(sample.velocity.x,sample.velocity.y,sample.velocity.z))<1e-7,'velocity-speed');
    const channels=visits.filter(v=>!v.terminal);
    need(events.length===channels.length&&new Set(events.map(e=>e.sequenceIndex)).size===events.length,'event-count-or-duplicate');
    const byIndex=new Map(events.map(e=>[e.sequenceIndex,e])),seen=new Set();let firstReuseIndex=null;
    for(const v of visits){if(seen.has(v.instanceId)&&firstReuseIndex===null)firstReuseIndex=v.index;seen.add(v.instanceId);}
    const descent=channels.find(v=>v.output&&v.output.y<v.input.y-1e-6),prefix=descent?channels.filter(v=>v.index<descent.index):channels;
    const windows=channels.map(v=>{
        const event=byIndex.get(v.index);need(event&&event.instanceId===v.instanceId&&event.physicalChannelId===v.physicalChannelId,'event-binding');
        const start=event.contactStep,end=event.exitStep;
        for(const n of [start,end])need(n===null||(Number.isInteger(n)&&n>=0&&n<samples.length),'event-step');
        need(end===null||start!==null&&end>=start,'event-order');
        if(start===null)return{sequenceIndex:v.index,instanceId:v.instanceId,modelName:v.modelName,physicalChannelId:v.physicalChannelId,
            baseLayer:v.baseLayer,status:'unreached',contactStep:null,exitStep:null,entrySpeed:null,exitSpeed:null,window:null};
        const stop=end??samples.length-1,a=samples[start],b=samples[stop];
        let minSpeed=Infinity,maxSpeed=-Infinity,activeSeconds=0;
        for(let k=start;k<=stop;k++){
            minSpeed=Math.min(minSpeed,samples[k].speed);maxSpeed=Math.max(maxSpeed,samples[k].speed);
            if(k>start&&samples[k].speed>record.physics.speedThreshold)activeSeconds+=samples[k].time-samples[k-1].time;
        }
        return{sequenceIndex:v.index,instanceId:v.instanceId,modelName:v.modelName,physicalChannelId:v.physicalChannelId,
            baseLayer:v.baseLayer,status:end===null?'right-censored':'ordered-exit-observed',contactStep:start,exitStep:end,
            entrySpeed:a.speed,entryHorizontalSpeed:Math.hypot(a.velocity.x,a.velocity.z),exitSpeed:end===null?null:b.speed,
            exitHorizontalSpeed:end===null?null:Math.hypot(b.velocity.x,b.velocity.z),
            window:{startTime:a.time,endTime:b.time,duration:b.time-a.time,activeSeconds,
                sampledTravelDistance:cumulative[stop]-cumulative[start],heightChange:b.y-a.y,minSpeed,maxSpeed,lastObservedSpeed:b.speed}};
    });
    const descentWindow=descent?windows.find(w=>w.sequenceIndex===descent.index):null,last=samples.at(-1),active=samples.findLast(s=>s.speed>record.physics.speedThreshold);
    const first=record.evaluation.firstUncompletedVisit;
    return finite({candidateId:row.candidateId,taskId:row.taskId,poolId:row.poolId,mechanism:row.mechanism,cohort,
        termination:record.termination,captured:record.evaluation.captured,
        successfulEffectiveMotionTime:record.evaluation.captured?record.evaluation.effectiveMotionTime:null,
        observedEffectiveMotionTime:record.evaluation.effectiveMotionTime,elapsedTime:last.time,sampledTravelDistance:cumulative.at(-1),sampleCount:samples.length,
        functionalEntities:row.static.entities.filter(e=>e.modelName!=='1.glb').length,orderedVisits:visits.length,
        firstReuseIndex,firstDescentIndex:descent?.index??null,plannedPreDescentVisits:prefix.length,
        preDescentPortChordSum:prefix.reduce((sum,v)=>sum+distance(v.input,v.output),0),
        preDescentTurns:turnFacts(prefix),descentReached:descentWindow?descentWindow.contactStep!==null:false,
        descentExitObserved:descentWindow?descentWindow.exitStep!==null:false,descentEntrySpeed:descentWindow?.entrySpeed??null,
        firstUncompletedVisit:first,actualReusedEntities:record.evaluation.actualReusedEntities,
        lastSpeed:last.speed,lastActiveTime:active?.time??null,belowThresholdTailSeconds:active?last.time-active.time:null,
        lastContactLayers:[...new Set(last.contacts.map(id=>row.static.entities.find(e=>e.instanceId===id)?.layer).filter(v=>v!==undefined))],
        stalledBeforeDescent:record.termination==='stalled'&&descentWindow!==null&&descentWindow.contactStep===null,
        stalledBeforeReuse:record.termination==='stalled'&&firstReuseIndex!==null&&first?.sequenceIndex<firstReuseIndex,
        windows,formalTrainingEligible:false});
}
export function summarize(routes){
    need(routes.length===new Set(routes.map(r=>r.candidateId)).size,'duplicate-route');
    const aggregate=rows=>({routes:rows.length,pools:new Set(rows.map(r=>r.poolId)).size,captured:rows.filter(r=>r.captured).length,
        terminations:Object.fromEntries([...new Set(rows.map(r=>r.termination))].sort().map(t=>[t,rows.filter(r=>r.termination===t).length])),
        descentReached:rows.filter(r=>r.descentReached).length,descentExitObserved:rows.filter(r=>r.descentExitObserved).length,
        stalledBeforeDescent:rows.filter(r=>r.stalledBeforeDescent).length,stalledBeforeReuse:rows.filter(r=>r.stalledBeforeReuse).length,
        successfulTime:statistics(rows.filter(r=>r.captured).map(r=>r.successfulEffectiveMotionTime)),
        preDescentChord:statistics(rows.map(r=>r.preDescentPortChordSum)),descentEntrySpeed:statistics(rows.map(r=>r.descentEntrySpeed).filter(v=>v!==null))});
    const group=key=>Object.fromEntries([...new Set(routes.map(key))].sort().map(k=>[k,aggregate(routes.filter(r=>key(r)===k))]));
    return{overall:aggregate(routes),byCohortMechanism:group(r=>r.cohort+':'+r.mechanism),
        byPlannedPrefix:group(r=>r.cohort+':'+r.mechanism+':pre-descent='+r.plannedPreDescentVisits),
        descriptivePrefixContrasts:[17,19].map(n=>({plannedPreDescentVisits:n,...aggregate(routes.filter(r=>r.plannedPreDescentVisits===n))})),
        byTurnRun:group(r=>r.cohort+':max-pre-descent-turn-run='+r.preDescentTurns.maximumConsecutiveTurns),
        interpretation:'Descriptive training-only associations, not independent validation or causal friction estimates. Port chords are not true centerline lengths.',
        eventSemantics:'contactStep to exitStep is an observer window; collisions, seams, free flight and waiting may occur inside it. Missing exits remain censored; unreached visits have null measurements.'};
}
