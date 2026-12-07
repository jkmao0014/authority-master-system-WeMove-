// P51: separate <=24-entity scope. P40 state ordering and timing semantics stay frozen.
import { GENERAL_PHYSICS, validateGeneralSample } from './GeneralOrderedBasinObserver.js';
import { LOWER_LANDING_INTERFACE } from './ReuseThenLandingObserver.js';
import { createExtendedGeneralContract, createExtendedIntermediateContract, createExtendedReuseLandingContract } from './ExtendedScopeContracts.js';
import { UNIFIED_OBSERVER_VERSION, UNIFIED_LABEL_VERSION, initialUnifiedState, unifiedMotionScope,
    advanceUnifiedState, summarizeUnified } from './UnifiedDevelopmentObserver.js';

export const EXTENDED_OBSERVER_VERSION='two-layer-24-entity-observer-p51-v1';
export const EXTENDED_SCOPE_VERSION='two-layer-6-to24-entities-max32-visits-p51-v1';
export const LABEL_SEMANTICS_VERSION=UNIFIED_LABEL_VERSION;
const need=(ok,why)=>{if(!ok)throw Error('P51-observer: '+why);};
export function createExtendedContract(candidate,basinEvidence,physics=GENERAL_PHYSICS){
    need(JSON.stringify(physics)===JSON.stringify(GENERAL_PHYSICS),'physics-override');
    need(candidate.graph.workspace.layers===2,'exactly-two-layer-workspace');
    const transfers=candidate.intermediateTransfers??[];
    need(Array.isArray(transfers)&&transfers.length<=1,'unsupported-intermediate-count');
    const kind=!transfers.length?'ordered-contact-and-terminal':transfers[0].interfaceVersion===LOWER_LANDING_INTERFACE
        ?'reuse-then-lower-landing':'registered-drop-to-receiver';
    const base=!transfers.length?createExtendedGeneralContract(candidate,basinEvidence,physics)
        :kind==='reuse-then-lower-landing'?createExtendedReuseLandingContract(candidate,basinEvidence,physics)
            :createExtendedIntermediateContract(candidate,basinEvidence,physics);
    const c={...base,version:EXTENDED_OBSERVER_VERSION,labelVersion:LABEL_SEMANTICS_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        observerSemanticsVersion:UNIFIED_OBSERVER_VERSION,interfaceKind:kind,intermediate:base.intermediate??null};
    c.semanticInput={version:'extended-observer-static-input-p51-v1',candidateId:candidate.candidateId,
        orderedVisits:base.nodes.map((n,index)=>({index,instanceId:n.instanceId,physicalChannelId:n.physicalChannelId,
            modelName:n.modelName,modeId:n.modeId,input:n.input,output:n.output,baseLayer:n.placement.layer})),
        targetMK:{instanceId:base.end.instanceId,placement:base.end.placement,input:base.end.input},
        transitions:base.nodes.slice(1).map((n,i)=>({fromIndex:i,toIndex:i+1,
            type:base.intermediate?.index===i?'registered-passive-flight':'measured-port-contact',
            requireAirborneThenReceiverContact:base.intermediate?.index===i,hardConstraintPassed:base.intermediate?.index===i?null:true,
            flightRegion:base.intermediate?.index===i?base.intermediate.region:null})),
        terminalTransfer:{type:base.transferType,requireAirborne:base.transferType==='passive-flight',region:base.terminalRegion},
        basinEvidence,physics,sameHoleReuseAllowed:false,firstQualifiedBasinCapture:true,
        scopeVersion:EXTENDED_SCOPE_VERSION,functionalEntityMaximum:24,noOutcomeDerivedInputs:true};
    return c;
}
export const initialExtendedState=initialUnifiedState;
export const extendedMotionScope=unifiedMotionScope;
export const advanceExtendedState=advanceUnifiedState;
export function summarizeExtended(state,trajectory,termination,effectiveTime,length,contract){
    return{...summarizeUnified(state,trajectory,termination,effectiveTime,length,contract),
        observerVersion:EXTENDED_OBSERVER_VERSION,observerSemanticsVersion:UNIFIED_OBSERVER_VERSION,
        scopeVersion:EXTENDED_SCOPE_VERSION,labelVersion:LABEL_SEMANTICS_VERSION,tensorConversionImplemented:true};
}
export function replayExtended(trajectory,candidate,basinEvidence,termination,physics=GENERAL_PHYSICS){
    const c=createExtendedContract(candidate,basinEvidence,physics),state=initialExtendedState(c);
    need(Array.isArray(trajectory)&&trajectory.length>=2,'missing-trajectory');validateGeneralSample(trajectory[0],null,0,c);
    let effective=0,length=0;for(let i=1;i<trajectory.length;i++){
        const p=trajectory[i],prior=trajectory[i-1];validateGeneralSample(p,prior,i,c);
        if(p.speed>physics.speedThreshold&&extendedMotionScope(p,state,c))effective+=p.time-prior.time;
        length+=Math.hypot(p.x-prior.x,p.y-prior.y,p.z-prior.z);advanceExtendedState(state,prior,p,i,c);
    }
    return summarizeExtended(state,trajectory,termination,effective,length,c);
}
