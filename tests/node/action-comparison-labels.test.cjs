const test=require('node:test'),assert=require('node:assert/strict'),path=require('node:path');
const {pathToFileURL}=require('node:url');const file=pathToFileURL(path.resolve(__dirname,'../../scripts/lib/action-comparison-labels.mjs'));
test('single-profile failures and numerically unstable successes remain unlabelled until clock qualification',async()=>{
    const {completionOutcome}=await import(file);
    assert.equal(completionOutcome({label:{status:'failure'}}).captureLabel,null);
    assert.equal(completionOutcome({label:{status:'success'},qualification:{passed:false}}).classificationMask,false);
    const failure=completionOutcome({label:{status:'failure'},failureQualification:{passed:true}});
    assert.equal(failure.captureLabel,0);assert.equal(failure.successfulTime_s,null);assert.equal(failure.globalActionInfeasibleLabel,null);
});
test('failed new probes do not negate a known successful action or create a zero time target',async()=>{
    const {actionTargets}=await import(file),jobs=[{id:0,label:{status:'failure'},qualification:null}];
    const action={knownSourceWitness:{successfulTime_s:2},rollouts:[{jobId:0},{jobId:0}]};
    const target=actionTargets(action,jobs);
    assert.equal(target.actionFeasibilityKnownPositive,true);assert.equal(target.actionInfeasibleMask,false);
    assert.equal(target.bestNewTime_s,null);assert.equal(target.observedTimeRegressionMask,false);
    assert.equal(target.distinctNewCompletions,1);assert.equal(target.observedNewFailures,1);
});
test('overlapping clock intervals and failure-only actions cannot produce hard time-ranking labels',async()=>{
    const {actionTargets,comparisonPairs}=await import(file);
    const job=(id,time,low,high)=>({id,label:{status:'success',successfulEffectiveMotionTime_s:time},
        qualification:{passed:true,runs:[{time_s:low},{time_s:time},{time_s:high}]}});
    const jobs=[job(0,1.02,1,1.04),job(1,1.03,1.01,1.05),job(2,1.3,1.29,1.31),{id:3,label:{status:'failure'}}];
    const actions=jobs.map(j=>({rollouts:[{jobId:j.id}]}));
    const targets=actions.map(action=>actionTargets(action,jobs));
    const result=comparisonPairs({id:0,stateKey:'same-state',geometryStateKey:'same-geometry',actions},targets,.02);
    assert.equal(result.ranked.length,2);assert(result.ranked.every(pair=>pair.winnerActionId===2));
    assert(result.unresolved.some(pair=>pair.leftActionId===0&&pair.rightActionId===1));
    assert(!result.ranked.some(pair=>pair.loserActionId===3));
});
