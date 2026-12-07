// Failed/censored elapsed time is never a successful-duration reward.
export function bestMeasuredCandidate(rows){
    return rows.filter(r=>r.label.status==='success'&&r.label.timeRegressionMask===true&&Number.isFinite(r.label.successfulEffectiveMotionTime_s))
        .sort((a,b)=>b.label.successfulEffectiveMotionTime_s-a.label.successfulEffectiveMotionTime_s||a.candidateId.localeCompare(b.candidateId))[0]??null;
}
