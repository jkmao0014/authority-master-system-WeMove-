// P54-N: pure TRAIN-only review. Never grants training permission or changes a label.
import { stable,finite,hardPairs,MECHANISMS } from './extended-scope-data-protocol.mjs';
import { auditRoute } from './horizon120-prefix-diagnosis.mjs';
import { rawGlobalVector,spatialWalkFingerprint } from './matched-time-geometry.mjs';
import { digest,json } from './physical-pilot-files.mjs';
import { DIAGNOSTIC_PHYSICS } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const VERSION='train-only-physical-label-admission-review-p54n-v1';
export const need=(ok,why)=>{if(!ok)throw Error('P54N-'+why);};
export const POLICY=Object.freeze({actualTrainingAdmission:false,successfulTimeOnlyWhenCaptured:true,
    compareTimeOnlyWhenBothCaptured:true,usefulObservedGapSeconds:0.5,source120sOnly:true,
    diagnosticResultsRemainDiagnostic:true,validationOutcomeReads:0,testOutcomeReads:0,
    oldRemaining96Authorized:false,candidateGenerationAuthorized:0,physicalRunsAuthorized:0,trainingRunsAuthorized:0,
    thresholdsAreReviewDefinitionsNotNewStatisticalPerformanceGates:true,formalTrainingEligible:false});
export function reviewObservation({row,facts,record,cohort,provenance,candidate=null}){
    need(row.reservedRole==='train-new'&&record.reservedRole==='train-new','train-only-before-label-use');
    need(row.candidateId===record.candidateId&&row.candidateId===facts.candidateId,'identity-binding');
    need(['completed','execution-error','not-run'].includes(record.runStatus),'unknown-run-status');finite(record);
    need(stable(row.static.physics)===stable(DIAGNOSTIC_PHYSICS)&&stable(record.physics)===stable(DIAGNOSTIC_PHYSICS),'frozen-120s-physics');
    need(record.formalTrainingEligible===false,'development-only');
    if(candidate)need(record.candidateSHA256===digest(JSON.stringify(candidate)),'candidate-hash');
    const valid=record.runStatus==='completed';
    if(valid){need(!record.executionError&&record.evaluation?.labelMask===true&&typeof record.evaluation.captured==='boolean','valid-label-binding');
        need(record.evaluation.captured===(record.termination==='captured')&&record.evaluation.captureLabel===Number(record.evaluation.captured),'capture-binding');}
    else need(record.evaluation==null,'no-exception-or-notrun-labels');
    const d=valid?auditRoute(row,record,cohort):null,g=rawGlobalVector(row.static);need(g.length===136,'global136');
    const result={candidateId:row.candidateId,taskId:row.taskId,taskFamilyId:row.taskFamilyId,routeFamilyId:row.routeFamilyId,
        routeLineageId:row.routeLineageId,structuralRootId:row.structuralRootId,poolId:row.poolId,mechanism:row.mechanism,cohort,
        reservedRole:'train-new',facts,provenance,staticSHA256:digest(json(row.static)),globalRaw:g,globalRawSHA256:digest(json(g)),
        spatialWalkFingerprint:spatialWalkFingerprint(row.static),runStatus:record.runStatus,termination:record.termination??null,
        captureLabel:valid?record.evaluation.captureLabel:null,captureLabelMask:valid,
        observedEffectiveMotionTime:valid?record.evaluation.effectiveMotionTime:null,
        successfulEffectiveMotionTime:valid&&record.evaluation.captured?record.evaluation.effectiveMotionTime:null,
        successfulTimeLabelMask:valid&&record.evaluation.captured,trajectoryLength:valid?record.evaluation.trajectoryLength:null,
        failureType:valid?record.termination:null,failureAuxLabelMask:valid,executionError:record.executionError??null,
        actualReusedEntities:valid?record.evaluation.actualReusedEntities:[],sampleCount:d?.sampleCount??0,
        firstUncompletedVisit:d?.firstUncompletedVisit??null,plannedPreDescentVisits:d?.plannedPreDescentVisits??null,
        descentReached:d?.descentReached??null,descentExitObserved:d?.descentExitObserved??null,
        sourceDiagnosticOnly:record.diagnosticOnly===true,actualAdmission:'not-admitted-by-this-review',trainingEligible:false,formalTrainingEligible:false};
    finite(result);return result;
}
export function auditPairs(observations,componentById){
    need(new Set(observations.map(r=>r.candidateId)).size===observations.length,'duplicate-observation');
    const pools=new Map();for(const r of observations){need(r.reservedRole==='train-new','pair-train-only');if(!pools.has(r.poolId))pools.set(r.poolId,[]);pools.get(r.poolId).push(r);}
    const pairs=[],rejected=[];
    for(const rows of pools.values()){
        const byId=new Map(rows.map(r=>[r.candidateId,r]));
        for(const ids of hardPairs(rows.map(r=>r.facts))){
            const [a,b]=ids.map(id=>byId.get(id)),globalEqual=stable(a.globalRaw)===stable(b.globalRaw),spatialDifferent=a.spatialWalkFingerprint!==b.spatialWalkFingerprint;
            if(!globalEqual||!spatialDifferent){rejected.push({candidateIds:ids,reason:!globalEqual?'actual-120s-global-mismatch':'same-spatial-path'});continue;}
            const componentId=componentById.get(a.candidateId);need(componentId&&componentId===componentById.get(b.candidateId),'pair-component-binding');
            const observed=a.captureLabelMask&&b.captureLabelMask,both=observed&&a.captureLabel===1&&b.captureLabel===1,
                gap=both?a.successfulEffectiveMotionTime-b.successfulEffectiveMotionTime:null;
            pairs.push({pairId:'p54n-pair-'+digest(json(ids)).slice(0,20),candidateIds:ids,cohorts:[a.cohort,b.cohort],poolId:a.poolId,
                mechanism:a.mechanism,componentId,geometryMatched:true,global136ExactlyEqual:true,spatialPathsDifferent:true,
                crossCohortComparison:a.cohort!==b.cohort,pairDiscovery:'retrospective complete static-pair audit; matching never uses physical outcomes; not a new randomized experiment',
                pairObserved:Boolean(observed),captureContrast:observed?(a.captureLabel?(b.captureLabel?'both-captured':'first-only'):(b.captureLabel?'second-only':'neither-captured')):null,
                timeComparisonMask:Boolean(both),firstMinusSecondSuccessfulTime:gap,
                usableObservedTimePair:Boolean(both&&Math.abs(gap)>=POLICY.usefulObservedGapSeconds),
                actualAdmission:'not-admitted-by-this-review',trainingEligible:false,formalTrainingEligible:false});
        }
    }
    const result={pairs:pairs.sort((a,b)=>a.pairId.localeCompare(b.pairId)),rejected};finite(result);return result;
}
const histogram=items=>items.reduce((out,k)=>(out[k]=(out[k]??0)+1,out),{});
export function coverageSummary(observations,pairs,componentById){
    need(new Set(observations.map(r=>r.candidateId)).size===observations.length,'duplicate-observation');
    const aggregate=rows=>{
        const ids=new Set(rows.map(r=>r.candidateId)),subset=pairs.filter(p=>p.candidateIds.every(id=>ids.has(id))),
            usable=subset.filter(p=>p.usableObservedTimePair),components=new Set(rows.map(r=>componentById.get(r.candidateId))),
            successful=rows.filter(r=>r.successfulTimeLabelMask);
        need(!components.has(undefined),'missing-component');
        return{routes:rows.length,completed:rows.filter(r=>r.runStatus==='completed').length,captured:successful.length,
            physicalFailures:rows.filter(r=>r.captureLabelMask&&r.captureLabel===0).length,
            notRun:rows.filter(r=>r.runStatus==='not-run').length,executionErrors:rows.filter(r=>r.runStatus==='execution-error').length,
            components:components.size,terminations:histogram(rows.filter(r=>r.captureLabelMask).map(r=>r.termination)),
            actualReuseObservedRoutes:rows.filter(r=>r.actualReusedEntities.length>0).length,
            capturedWithActualReuse:successful.filter(r=>r.actualReusedEntities.length>0).length,
            strictSpatialPairs:subset.length,crossCohortPairs:subset.filter(p=>p.crossCohortComparison).length,
            crossCohortUsefulPairs:usable.filter(p=>p.crossCohortComparison).length,
            bothCapturedPairs:subset.filter(p=>p.timeComparisonMask).length,usableObservedTimePairs:usable.length,
            usefulPairComponents:new Set(usable.map(p=>p.componentId)).size,usefulPairPools:new Set(usable.map(p=>p.poolId)).size,
            onlyFailurePairs:subset.filter(p=>p.captureContrast==='neither-captured').length,
            successfulTime:successful.length?{min:Math.min(...successful.map(r=>r.successfulEffectiveMotionTime)),
                max:Math.max(...successful.map(r=>r.successfulEffectiveMotionTime)),mean:successful.reduce((s,r)=>s+r.successfulEffectiveMotionTime,0)/successful.length}:null};
    };
    const entityCounts=[...new Set(observations.map(r=>r.facts.functionalEntities))].sort((a,b)=>a-b);
    return{overall:aggregate(observations),byCohort:Object.fromEntries([...new Set(observations.map(r=>r.cohort))].sort().map(c=>[c,aggregate(observations.filter(r=>r.cohort===c))])),
        byMechanism:Object.fromEntries(MECHANISMS.map(m=>[m,aggregate(observations.filter(r=>r.mechanism===m))])),
        byFunctionalEntities:Object.fromEntries(entityCounts.map(n=>[n,aggregate(observations.filter(r=>r.facts.functionalEntities===n))])),
        byMechanismAndFunctionalEntities:Object.fromEntries(MECHANISMS.flatMap(m=>entityCounts.map(n=>[m+':entities='+n,
            aggregate(observations.filter(r=>r.mechanism===m&&r.facts.functionalEntities===n))]))),
        newDiagnostic36:aggregate(observations.filter(r=>r.cohort!=='old-train72')),
        pairInterpretation:'all pairs are correlated TRAIN-side observations, not independent trials or independent validation; no success-only dataset was created'};
}
