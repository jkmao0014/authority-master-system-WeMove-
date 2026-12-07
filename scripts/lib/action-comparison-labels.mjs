// Observed lower bounds under a documented rollout budget, never optimal action values.
export function completionOutcome(job){
    const success=!!job.qualification?.passed,failure=!!job.failureQualification?.passed;
    if(success&&failure)throw Error('Conflicting three-clock completion outcomes');
    return {status:success?'qualified-success':failure?'qualified-complete-plan-failure':'unresolved',
        captureLabel:success?1:failure?0:null,classificationMask:success||failure,
        successfulTime_s:success?job.label.successfulEffectiveMotionTime_s:null,globalActionInfeasibleLabel:null};
}
export function actionTargets(action,jobs){
    const ids=[...new Set(action.rollouts.map(r=>r.jobId).filter(id=>id!=null))];
    const observations=ids.map(id=>jobs[id]);
    const successes=observations.filter(job=>job.qualification?.passed);
    const best=successes.toSorted((a,b)=>b.label.successfulEffectiveMotionTime_s-a.label.successfulEffectiveMotionTime_s||a.id-b.id)[0]??null;
    return {distinctNewCompletions:ids.length,qualifiedNewSuccesses:successes.length,
        observedNewFailures:observations.filter(job=>job.label.status==='failure').length,
        stableNewFailures:observations.filter(job=>job.failureQualification?.passed).length,
        unresolvedNewCompletions:observations.filter(job=>!job.failureQualification?.passed&&!job.qualification?.passed).length,
        searchNoWitnessSlots:action.rollouts.filter(r=>r.jobId==null).length,
        knownSuccessfulSourceWitness:!!action.knownSourceWitness,
        actionFeasibilityKnownPositive:best||action.knownSourceWitness?true:null,
        actionInfeasibleLabel:null,actionInfeasibleMask:false,
        bestNewJobId:best?.id??null,bestNewTime_s:best?.label.successfulEffectiveMotionTime_s??null,
        timeLower_s:best?Math.min(...best.qualification.runs.map(run=>run.time_s)):null,
        timeUpper_s:best?Math.max(...best.qualification.runs.map(run=>run.time_s)):null,
        observedTimeRegressionMask:!!best,targetIsOptimalFutureValue:false,
        targetMeaning:'Best observed successful standardized new probe; source-only witnesses do not contribute to this value. Failure-only results leave global action feasibility unknown.'};
}
export function comparisonPairs(context,targets,margin_s=.02){
    const ranked=[],unresolved=[];
    for(let i=0;i<context.actions.length;i++)for(let j=i+1;j<context.actions.length;j++){
        const a=targets[i],b=targets[j],base={stateKey:context.stateKey,geometryStateKey:context.geometryStateKey,
            contextId:context.id,leftActionId:i,rightActionId:j,requiredMargin_s:margin_s};
        if(!a.observedTimeRegressionMask||!b.observedTimeRegressionMask){
            unresolved.push({...base,rankingMask:false,reason:'one-or-both-actions-have-no-qualified-new-completion'});continue;
        }
        let winner,loser;
        if(a.timeLower_s>b.timeUpper_s+margin_s){winner=i;loser=j;}
        else if(b.timeLower_s>a.timeUpper_s+margin_s){winner=j;loser=i;}
        else{unresolved.push({...base,rankingMask:false,reason:'three-clock-time-intervals-not-separated-by-margin'});continue;}
        ranked.push({...base,rankingMask:true,winnerActionId:winner,loserActionId:loser,
            winnerNewJobId:targets[winner].bestNewJobId,loserNewJobId:targets[loser].bestNewJobId,
            conservativeMargin_s:targets[winner].timeLower_s-targets[loser].timeUpper_s,
            winnerTime_s:targets[winner].bestNewTime_s,loserTime_s:targets[loser].bestNewTime_s,
            targetMeaning:'Comparison of the best observed completions from the fixed new-probe protocol, not a proof of optimal future-action ranking.'});
    }
    return {ranked,unresolved};
}
