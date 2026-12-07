// P53-B: approved TRAIN-only120s diagnostic; P51/P53 and their60s labels stay frozen.
import { GENERAL_PHYSICS,validateGeneralSample } from './GeneralOrderedBasinObserver.js';
import { createExtendedContract,initialExtendedState,extendedMotionScope,advanceExtendedState,summarizeExtended,
    EXTENDED_SCOPE_VERSION,LABEL_SEMANTICS_VERSION } from './ExtendedScopeObserver.js';
export { EXTENDED_SCOPE_VERSION };
export const HORIZON_OBSERVER_VERSION='two-layer24-120s-diagnostic-observer-p53b-v1';
export const HORIZON_LABEL_VERSION='ordered-registered-transfers-first-MK-active-scope-120s-diagnostic-p53b-v1';
export const DIAGNOSTIC_PHYSICS=Object.freeze({...GENERAL_PHYSICS,version:'uniform-friction-gravity-120s-diagnostic-p53b-v1',
    maxTime:120,labelVersion:'ordered-first-MK-basin-within-120s-diagnostic-p53b-v1'});
const need=(ok,why)=>{if(!ok)throw Error('P53B-observer:'+why);};
export function createHorizonContract(candidate,basinEvidence,physics=DIAGNOSTIC_PHYSICS){
    need(JSON.stringify(physics)===JSON.stringify(DIAGNOSTIC_PHYSICS),'physics-override');
    // P51 validates real geometry, scope, transfers and basin using the unmodified60s baseline.
    // These static quantities do not depend on horizon. Only the returned observation context changes.
    const base=createExtendedContract(candidate,basinEvidence);
    return{...base,version:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,physics,
        semanticInput:{...base.semanticInput,version:'extended-observer-static-input-120s-diagnostic-p53b-v1',physics,
            observationHorizonSeconds:120,diagnosticOnly:true},diagnosticOnly:true};
}
export const initialHorizonState=initialExtendedState;
export const horizonMotionScope=extendedMotionScope;
export const advanceHorizonState=advanceExtendedState;
export function summarizeHorizon(state,trajectory,termination,effectiveTime,length,contract){
    return{...summarizeExtended(state,trajectory,termination,effectiveTime,length,contract),
        observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,observationHorizonSeconds:120,
        sourceLabelVersion:LABEL_SEMANTICS_VERSION,sourcePhysicsLabelVersion:GENERAL_PHYSICS.labelVersion,
        diagnosticOnly:true,tensorConversionImplemented:false};
}
export function replayHorizon(trajectory,candidate,basinEvidence,termination,physics=DIAGNOSTIC_PHYSICS){
    const c=createHorizonContract(candidate,basinEvidence,physics),state=initialHorizonState(c);
    need(Array.isArray(trajectory)&&trajectory.length>=2,'missing-trajectory');validateGeneralSample(trajectory[0],null,0,c);
    let effective=0,length=0;for(let i=1;i<trajectory.length;i++){
        const p=trajectory[i],prior=trajectory[i-1];validateGeneralSample(p,prior,i,c);
        if(p.speed>physics.speedThreshold&&horizonMotionScope(p,state,c))effective+=p.time-prior.time;
        length+=Math.hypot(p.x-prior.x,p.y-prior.y,p.z-prior.z);advanceHorizonState(state,prior,p,i,c);
    }
    return summarizeHorizon(state,trajectory,termination,effective,length,c);
}
