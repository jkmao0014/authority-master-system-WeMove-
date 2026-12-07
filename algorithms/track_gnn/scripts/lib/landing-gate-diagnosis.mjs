// Read-only event instrumentation. Never changes predicates, labels, trajectories or physics.
import { DIRS } from '../../assets/vendor/motion-design/Math.js';
import { crossedChannelExit } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { closedReuseEnvelope } from '../../assets/vendor/motion-design/ClosedPhysicalReuseSearch.js';
import { initialHorizonState,advanceHorizonState,horizonMotionScope,summarizeHorizon } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import { finite } from './horizon120-prefix-diagnosis.mjs';
import { stable } from './extended-scope-data-protocol.mjs';
export const VERSION='saved-trajectory-landing-gate-diagnosis-p54k-v1';
export const need=(ok,why)=>{if(!ok)throw Error('P54K-'+why);};
export function gateEvidence(previous,current,node,physics){
    if(!node.output)return null;
    need([previous,current,node.output].every(p=>['x','y','z'].every(k=>Number.isFinite(p[k])))
        &&[physics.radiusCells,physics.gateHorizontalTolerance,physics.gateHeightTolerance].every(Number.isFinite),'finite-gate-input');
    const d=DIRS[node.mode.outputDir],p=node.output,
        before=(previous.x-p.x)*d.x+(previous.z-p.z)*d.z,
        after=(current.x-p.x)*d.x+(current.z-p.z)*d.z;
    if(!(before<=1e-8&&after>=0&&after>before))return null;
    const t=-before/(after-before),at={x:previous.x+(current.x-previous.x)*t,y:previous.y+(current.y-previous.y)*t,z:previous.z+(current.z-previous.z)*t},
        sideways=Math.abs((at.x-p.x)*d.z-(at.z-p.z)*d.x),heightError=at.y-p.y-physics.radiusCells,
        horizontalPass=sideways<=physics.gateHorizontalTolerance,heightPass=Math.abs(heightError)<=physics.gateHeightTolerance,
        accepted=horizontalPass&&heightPass;
    need(accepted===crossedChannelExit(previous,current,node,physics),'independent-gate-parity');
    return finite({interpolation:t,interpolationWithinSampleSegment:t>=0&&t<=1,forwardBefore:before,forwardAfter:after,at,
        sidewaysDistance:sideways,signedHeightError:heightError,absoluteHeightError:Math.abs(heightError),
        horizontalTolerance:physics.gateHorizontalTolerance,heightTolerance:physics.gateHeightTolerance,
        horizontalMargin:physics.gateHorizontalTolerance-sideways,heightMargin:physics.gateHeightTolerance-Math.abs(heightError),
        horizontalPass,heightPass,accepted,currentContacts:[...current.contacts],currentSpeed:current.speed});
}
export function exitPosition(sample,node,physics){
    need(node.output&&DIRS[node.mode.outputDir],'nonterminal-exit-required');
    const d=DIRS[node.mode.outputDir],p=node.output;
    return finite({remainingAlongExitAxis:(p.x-sample.x)*d.x+(p.z-sample.z)*d.z,
        sidewaysDistance:Math.abs((sample.x-p.x)*d.z-(sample.z-p.z)*d.x),
        signedHeightError:sample.y-p.y-physics.radiusCells,
        point:{x:sample.x,y:sample.y,z:sample.z},speed:sample.speed,contacts:[...sample.contacts]});
}
export function diagnose(record,contract,row){
    need(row.reservedRole==='train-new'&&record.reservedRole==='train-new','train-only');
    need(row.candidateId===record.candidateId&&contract.candidateId===record.candidateId,'candidate-binding');
    need(record.runStatus==='completed'&&!record.executionError,'completed-record-only');
    finite(record);const state=initialHorizonState(contract),trajectory=record.trajectory,nodes=contract.nodes,
        transfer=contract.intermediate,receiverIndex=transfer?transfer.index+1:null,
        focusIndices=new Set([receiverIndex,record.evaluation.firstUncompletedVisit?.sequenceIndex,record.evaluation.failureSequenceIndex,nodes.length-1]
            .filter(i=>Number.isInteger(i)&&i>=0&&i<nodes.length)),
        gates=[],transitions=[],futureTriggers=[],ambiguousSimultaneousExits=[];
    let effective=0,length=0;
    for(let step=1;step<trajectory.length;step++){
        const previous=trajectory[step-1],p=trajectory[step],beforeIndex=state.index,beforePhase=state.phase,
            beforeVisit=state.visits[beforeIndex],beforeContact=beforeVisit?.contactStep,beforeReleased=state.released,
            current=nodes[beforeIndex],currentCross=current?gateEvidence(previous,p,current,contract.physics):null,
            landingEligible=beforePhase==='intermediate-flight'&&state.intermediateTransfer.airborneStep!==null
                &&p.contacts.includes(current.instanceId)&&closedReuseEnvelope(p,current,contract.physics),
            contactEligible=beforeContact!==null||(p.contacts.includes(current.instanceId)&&closedReuseEnvelope(p,current,contract.physics)),
            currentWouldAdvance=!beforeReleased&&Boolean(currentCross?.accepted)
                &&(beforePhase==='ordered-contact'&&contactEligible||landingEligible);
        const triggers=[];
        if(!beforeReleased)for(let i=beforeIndex+1;i<nodes.length;i++){
            const n=nodes[i],latched=state.futureContacts[i]||(p.contacts.includes(n.instanceId)&&closedReuseEnvelope(p,n,contract.physics));
            if(latched){const evidence=gateEvidence(previous,p,n,contract.physics);if(evidence?.accepted)triggers.push({index:i,instanceId:n.instanceId,evidence});}
        }
        for(const i of focusIndices){
            const evidence=gateEvidence(previous,p,nodes[i],contract.physics);if(evidence)gates.push({step,time:p.time,sequenceIndex:i,
                instanceId:nodes[i].instanceId,phaseBefore:beforePhase,indexBefore:beforeIndex,observedContactStep:state.visits[i].contactStep,...evidence});
        }
        if(p.speed>contract.physics.speedThreshold&&horizonMotionScope(p,state,contract))effective+=p.time-previous.time;
        length+=Math.hypot(p.x-previous.x,p.y-previous.y,p.z-previous.z);
        advanceHorizonState(state,previous,p,step,contract);
        if(triggers.length)futureTriggers.push({step,time:p.time,indexBefore:beforeIndex,phaseBefore:beforePhase,
            currentWouldAdvance,triggers,failureTypeAfter:state.failureType,failureSequenceIndexAfter:state.failureSequenceIndex,
            sample:{...p},previousSample:{...previous}});
        if(triggers.length&&currentWouldAdvance)ambiguousSimultaneousExits.push({step,currentIndex:beforeIndex,futureIndices:triggers.map(t=>t.index)});
        if(state.index!==beforeIndex||state.phase!==beforePhase||beforeVisit?.contactStep!==beforeContact||state.captured||state.failureType){
            transitions.push({step,time:p.time,indexBefore:beforeIndex,indexAfter:state.index,phaseBefore:beforePhase,phaseAfter:state.phase,
                previousCurrentContactStep:beforeContact,currentContactStepAfter:beforeVisit?.contactStep??null,
                currentExitStepAfter:beforeVisit?.exitStep??null,failureType:state.failureType,failureSequenceIndex:state.failureSequenceIndex,
                contacts:[...p.contacts],speed:p.speed,position:{x:p.x,y:p.y,z:p.z}});
        }
    }
    const replay=summarizeHorizon(state,trajectory,record.termination,effective,length,contract);
    need(stable(replay)===stable(record.evaluation),'instrumented-replay-mismatch');
    const first=record.evaluation.firstUncompletedVisit,focus=first?nodes[first.sequenceIndex]:null,last=trajectory.at(-1),
        landingStep=record.evaluation.intermediateTransfer?.landedStep??null,
        receiverGates=receiverIndex===null?[]:gates.filter(g=>g.sequenceIndex===receiverIndex&&landingStep!==null&&g.step>=landingStep),
        firstVisit=first?record.evaluation.visits[first.sequenceIndex]:null,
        gateRefusal=record.termination==='wrong-order'&&first?.sequenceIndex===receiverIndex
            &&receiverGates.length>0&&receiverGates.every(g=>g.horizontalPass&&!g.heightPass);
    let diagnosis;
    if(record.evaluation.captured)diagnosis='captured-reference';
    else if(landingStep===null)diagnosis='before-receiver-no-landing';
    else if(gateRefusal)diagnosis='receiver-exit-plane-height-rejected-before-future-exit';
    else if(record.termination==='stalled')diagnosis='post-landing-low-speed-uncompleted-exit';
    else if(record.termination==='timeout')diagnosis='post-landing-observation-horizon-censored';
    else diagnosis='other-requires-manual-evidence-review';
    const terminalEvidence=focus?exitPosition(last,focus,contract.physics):null,
        contactSample=firstVisit?.contactStep!==null&&firstVisit?.contactStep!==undefined?trajectory[firstVisit.contactStep]:null;
    return finite({candidateId:record.candidateId,mechanism:row.mechanism,termination:record.termination,diagnosis,
        originalLabelUnchanged:true,successfulEffectiveMotionTime:record.evaluation.captured?record.evaluation.effectiveMotionTime:null,
        observedEffectiveMotionTime:record.evaluation.effectiveMotionTime,elapsedTime:last.time,
        receiverIndex,landingStep,landingSample:landingStep===null?null:trajectory[landingStep],
        firstUncompletedVisit:first,firstUncompletedContactSample:contactSample,
        terminalExitPosition:terminalEvidence,receiverExitCrossingsAfterLanding:receiverGates,
        eventTransitions:transitions,focusGateCrossings:gates,futureExitFailureTriggers:futureTriggers,
        ambiguousSimultaneousExits,qualifiedEpsilonExtrapolations:gates.filter(g=>g.accepted&&!g.interpolationWithinSampleSegment),
        instrumentedReplayExactlyMatches:true,newPhysicalRuns:0,optimizerSteps:0,formalTrainingEligible:false});
}
export function summarizeDiagnoses(cases){
    need(cases.length===new Set(cases.map(c=>c.candidateId)).size,'duplicate-candidate');
    const histogram=items=>items.reduce((out,k)=>(out[k]=(out[k]??0)+1,out),{});
    return{routes:cases.length,diagnoses:histogram(cases.map(c=>c.diagnosis)),
        heightRejectedCases:cases.filter(c=>c.diagnosis==='receiver-exit-plane-height-rejected-before-future-exit').map(c=>({candidateId:c.candidateId,
            receiverIndex:c.receiverIndex,crossings:c.receiverExitCrossingsAfterLanding.map(g=>({step:g.step,time:g.time,
                signedHeightError:g.signedHeightError,heightTolerance:g.heightTolerance,heightMargin:g.heightMargin,
                sidewaysDistance:g.sidewaysDistance,currentContacts:g.currentContacts})),
            futureFailure:c.futureExitFailureTriggers.map(t=>({step:t.step,indexBefore:t.indexBefore,currentWouldAdvance:t.currentWouldAdvance,failureIndex:t.failureSequenceIndexAfter}))})),
        postLandingUncompletedCases:cases.filter(c=>['post-landing-low-speed-uncompleted-exit','post-landing-observation-horizon-censored'].includes(c.diagnosis))
            .map(c=>({candidateId:c.candidateId,termination:c.termination,firstUncompletedVisit:c.firstUncompletedVisit,
                terminalExitPosition:c.terminalExitPosition,elapsedTime:c.elapsedTime})),
        replayMismatchCount:cases.filter(c=>!c.instrumentedReplayExactlyMatches).length,
        simultaneousCurrentAndFutureExitCases:cases.filter(c=>c.ambiguousSimultaneousExits.length>0).map(c=>c.candidateId),
        qualifiedEpsilonExtrapolationCases:cases.filter(c=>c.qualifiedEpsilonExtrapolations.length>0).map(c=>c.candidateId),
        interpretation:'Rules explain the saved labels; no demonstrated implementation error in these cases. This is not proof of real-world calibration or a causal friction estimate.',
        parameterOrLabelChangeAuthorized:false,readyForTraining:false,testOpened:false,formalTrainingEligible:false};
}
