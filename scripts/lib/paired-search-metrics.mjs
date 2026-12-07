import assert from 'node:assert/strict';
export const ARMS=['oldRules','newRules'];
export function measureArm(arm,jobs){
    assert(arm&&arm.candidates.every(candidate=>jobs[candidate.jobId].status==='checked'));
    const passed=arm.candidates.filter(candidate=>jobs[candidate.jobId].qualification?.passed)
        .sort((a,b)=>jobs[b.jobId].label.successfulEffectiveMotionTime_s-jobs[a.jobId].label.successfulEffectiveMotionTime_s||a.key.localeCompare(b.key));
    const best=passed[0]??null,job=best?jobs[best.jobId]:null;
    return {candidateCount:arm.candidates.length,qualifiedCandidates:passed.length,
        qualifiedLongCandidates:passed.filter(candidate=>candidate.bodies>=10).length,
        maximumQualifiedBodies:Math.max(0,...passed.map(candidate=>candidate.bodies)),
        firstPredictedQualified:!!arm.candidates[0]&&!!jobs[arm.candidates[0].jobId].qualification?.passed,
        bestTime_s:job?.label.successfulEffectiveMotionTime_s??null,bestBodies:best?.bodies??null,bestJobId:best?.jobId??null,
        interval:job?{lower_s:Math.min(...job.qualification.runs.map(run=>run.time_s)),upper_s:Math.max(...job.qualification.runs.map(run=>run.time_s))}:null};
}
export function comparePair(oldRules,newRules,margin=.02){
    if(!oldRules.interval&&!newRules.interval)return {outcome:'neither-qualified',difference_s:0};
    if(!oldRules.interval)return {outcome:'new-only-qualified',difference_s:newRules.bestTime_s};
    if(!newRules.interval)return {outcome:'old-only-qualified',difference_s:-oldRules.bestTime_s};
    const outcome=newRules.interval.lower_s>oldRules.interval.upper_s+margin?'new-robustly-longer'
        :oldRules.interval.lower_s>newRules.interval.upper_s+margin?'old-robustly-longer':'intervals-not-separated';
    return {outcome,difference_s:newRules.bestTime_s-oldRules.bestTime_s};
}
export function summarizePaired(cases,jobs){
    const checked=cases.filter(row=>ARMS.every(arm=>row.arms[arm]&&row.arms[arm].candidates.every(c=>jobs[c.jobId].status==='checked')));
    const paired=checked.map(row=>{const oldRules=measureArm(row.arms.oldRules,jobs),newRules=measureArm(row.arms.newRules,jobs);
        return {kit:row.kit,seed:row.seed,oldRules,newRules,comparison:comparePair(oldRules,newRules)};});
    const arms={};for(const arm of ARMS){const rows=paired.map(row=>row[arm]),n=rows.length;
        arms[arm]={runs:n,successfulRuns:rows.filter(row=>row.qualifiedCandidates>0).length,
            longSuccessfulRuns:rows.filter(row=>row.qualifiedLongCandidates>0).length,
            firstPredictedSuccessfulRuns:rows.filter(row=>row.firstPredictedQualified).length,
            meanBestTimeIncludingNoSuccessAsZero_s:n?rows.reduce((sum,row)=>sum+(row.bestTime_s??0),0)/n:null,
            meanBestTimeAmongSuccessfulRuns_s:rows.some(row=>row.interval)?rows.filter(row=>row.interval).reduce((sum,row)=>sum+row.bestTime_s,0)/rows.filter(row=>row.interval).length:null,
            maximumQualifiedBodies:Math.max(0,...rows.map(row=>row.maximumQualifiedBodies))};}
    const outcomes={};for(const row of paired)outcomes[row.comparison.outcome]=(outcomes[row.comparison.outcome]??0)+1;
    const kits=[];for(const kit of [...new Set(paired.map(row=>row.kit))].sort((a,b)=>a-b)){
        const rows=paired.filter(row=>row.kit===kit),result={kit,pairedSeeds:rows.length};
        for(const arm of ARMS)result[arm]={successfulSeeds:rows.filter(row=>row[arm].qualifiedCandidates>0).length,
            longSuccessfulSeeds:rows.filter(row=>row[arm].qualifiedLongCandidates>0).length,
            meanBestTimeIncludingNoSuccessAsZero_s:rows.reduce((sum,row)=>sum+(row[arm].bestTime_s??0),0)/rows.length,
            bestAcrossSeeds_s:Math.max(0,...rows.map(row=>row[arm].bestTime_s??0)),
            maximumQualifiedBodies:Math.max(0,...rows.map(row=>row[arm].maximumQualifiedBodies))};kits.push(result);
    }
    return {pairedRuns:paired.length,arms,outcomes,kits,paired};
}
