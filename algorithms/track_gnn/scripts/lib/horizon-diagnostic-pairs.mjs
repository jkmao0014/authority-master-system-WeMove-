import { digest,json } from './physical-pilot-files.mjs';
import { stable } from './extended-scope-data-protocol.mjs';
const need=(ok,why)=>{if(!ok)throw Error('P53B-pair:'+why);};
export function compareHorizonPair(oldRecord,newRecord){
    need(oldRecord.runStatus==='completed'&&newRecord.runStatus==='completed','completed-pair-required');
    need(oldRecord.candidateId===newRecord.candidateId&&oldRecord.candidateSHA256===newRecord.candidateSHA256
        &&oldRecord.reservedRole==='train-new'&&newRecord.reservedRole==='train-new','candidate-or-role-mismatch');
    need(oldRecord.physicalContextHash!==newRecord.physicalContextHash&&oldRecord.labelVersion!==newRecord.labelVersion,'context-or-label-not-versioned');
    const dynamic=p=>Object.fromEntries(Object.entries(p).filter(([k])=>!['maxTime','version','labelVersion'].includes(k)));
    need(oldRecord.physics.maxTime===60&&newRecord.physics.maxTime===120&&stable(dynamic(oldRecord.physics))===stable(dynamic(newRecord.physics)),'unauthorized-physics-change');
    need(newRecord.trajectory.length>=oldRecord.trajectory.length,'new-run-shorter-than-old-prefix');
    const oldHash=digest(json(oldRecord.trajectory)),prefixHash=digest(json(newRecord.trajectory.slice(0,oldRecord.trajectory.length)));
    need(prefixHash===oldHash,'first60s-trajectory-not-byte-identical');
    if(oldRecord.termination!=='timeout')need(oldRecord.termination===newRecord.termination
        &&oldRecord.trajectory.length===newRecord.trajectory.length,'early-terminal-outcome-changed');
    const a=oldRecord.evaluation,b=newRecord.evaluation;
    return{candidateId:oldRecord.candidateId,oldPhysicalContextHash:oldRecord.physicalContextHash,newPhysicalContextHash:newRecord.physicalContextHash,
        oldTermination:oldRecord.termination,newTermination:newRecord.termination,oldCaptured:a.captured,newCaptured:b.captured,
        captureBecameObservedAfter60s:!a.captured&&b.captured&&b.elapsedTime>60,
        oldElapsedTime:a.elapsedTime,newElapsedTime:b.elapsedTime,oldObservedEffectiveMotionTime:a.effectiveMotionTime,
        newObservedEffectiveMotionTime:b.effectiveMotionTime,oldSuccessfulEffectiveMotionTime:a.captured?a.effectiveMotionTime:null,
        newSuccessfulEffectiveMotionTime:b.captured?b.effectiveMotionTime:null,oldTimeCensored:a.effectiveMotionTimeCensored,newTimeCensored:b.effectiveMotionTimeCensored,
        oldActualReusedEntities:a.actualReusedEntities,newActualReusedEntities:b.actualReusedEntities,
        oldVisitedFunctionalLayers:a.orderedVisitedFunctionalBaseLayers,newVisitedFunctionalLayers:b.orderedVisitedFunctionalBaseLayers,
        newFirstUncompletedVisit:b.firstUncompletedVisit,newExplicitFailureSequenceIndex:b.failureSequenceIndex,
        prefixSamplesCompared:oldRecord.trajectory.length,oldTrajectorySHA256:oldHash,newPrefixSHA256:prefixHash,
        first60sPrefixByteIdentical:true,physicsExceptHorizonIdentical:true,diagnosticOnly:true,formalTrainingEligible:false};
}
