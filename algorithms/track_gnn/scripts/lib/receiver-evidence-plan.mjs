// P54-AK: recorded samples only; no new dynamics, tolerances or training labels.
import {diagnose} from './landing-gate-diagnosis.mjs';
import {stable} from './extended-scope-data-protocol.mjs';
import {finite} from './horizon120-prefix-diagnosis.mjs';
export const VERSION='saved-drop-receiver-evidence-curve-plan-p54ak-v1';
export const need=(ok,why)=>{if(!ok)throw Error('P54AK-'+why);};
export const DROP='registered-drop-to-ground-receiver',CURVE='straight-fed-curved-return';
export function trainingRowView(row,graph){
    need(graph.reservedRole==='train-new'&&row.candidateId===graph.candidateId&&row.mechanism===graph.mechanism,'frozen-TRAIN-membership');
    need(['train-new','unassigned-before-capacity-and-labels'].includes(row.reservedRole),'explicit-nontrain-static-role');
    return{...row,reservedRole:'train-new'};
}
export function envelopeContext(envelope){
    const values=[envelope.contextHash,envelope.physicalContextHash].filter(v=>v!==undefined);
    need(values.length>0&&values.every(v=>typeof v==='string'&&/^[0-9a-f]{64}$/.test(v))&&new Set(values).size===1,'envelope-context-fields');
    return values[0];
}

export function arrivalEvidence(record,contract){
    const transfer=record.evaluation.intermediateTransfer,step=transfer?.landedStep??null;
    if(step===null)return{registeredLanding:false,landingStep:null,beforeLanding:null,atLanding:null,receiverQualifiedExit:null};
    need(Number.isInteger(step)&&step>0&&step<record.trajectory.length,'landing-step-range');
    const receiverIndex=contract.intermediate.index+1,receiver=contract.nodes[receiverIndex],visit=record.evaluation.visits[receiverIndex];
    need(visit.channelId===transfer.to&&receiver.channelId===transfer.to,'receiver-channel-binding');
    const select=s=>({time:s.time,x:s.x,y:s.y,z:s.z,speed:s.speed,velocity:{...s.velocity},contacts:[...s.contacts]});
    const previous=record.trajectory[step-1],landing=record.trajectory[step];
    need(previous.time<landing.time&&landing.contacts.includes(receiver.instanceId),'recorded-qualified-landing');
    const exitStep=visit.exitStep;
    need(exitStep===null||Number.isInteger(exitStep)&&exitStep>=step&&exitStep<record.trajectory.length,'receiver-exit-step-range');
    return finite({registeredLanding:true,receiverIndex,receiverInstanceId:receiver.instanceId,landingStep:step,
        beforeLanding:select(previous),atLanding:select(landing),
        receiverQualifiedExit:exitStep===null?null:{step:exitStep,...select(record.trajectory[exitStep]),
            timeSinceLanding:record.trajectory[exitStep].time-landing.time},
        measurementMeaning:'observer-registered first landing sample and immediately previous stored step; not measured impact restitution or per-block friction'});
}

export function gateCategory(record,detail){
    if(record.evaluation.captured)return'captured-reference';
    if(detail.landingStep===null)return'before-receiver-no-landing';
    if(record.evaluation.visits[detail.receiverIndex].exitStep!==null)return'after-qualified-receiver-exit';
    const gates=detail.receiverExitCrossingsAfterLanding;
    if(!gates.length)return'landed-no-forward-receiver-exit-plane-crossing';
    if(gates.every(g=>g.horizontalPass&&!g.heightPass))return'receiver-plane-height-only-rejected';
    if(gates.some(g=>g.accepted))return'geometric-exit-crossing-needs-state-eligibility-review';
    if(gates.every(g=>!g.horizontalPass&&g.heightPass))return'receiver-plane-lateral-only-rejected';
    return'receiver-plane-mixed-geometric-rejection';
}

export function analyzeRecordedRoute(record,contract,row){
    need(row.mechanism===DROP&&row.reservedRole==='train-new'&&record.reservedRole==='train-new','TRAIN-drop-only');
    need(row.candidateId===record.candidateId&&contract.candidateId===record.candidateId,'candidate-binding');
    need(record.runStatus==='completed'&&!record.executionError,'valid-completed-source');
    const original=stable(record),detail=diagnose(record,contract,row),arrival=arrivalEvidence(record,contract);
    need(stable(record)===original,'source-mutated');
    return finite({candidateId:record.candidateId,termination:record.termination,captured:record.evaluation.captured,
        category:gateCategory(record,detail),arrival,detail,originalEvaluationUnchanged:true,
        newPhysicalRuns:0,modelForwards:0,optimizerSteps:0,formalTrainingEligible:false});
}

export function summarize(cases){
    need(cases.length===new Set(cases.map(c=>c.candidateId)).size,'unique-candidates');
    const hist=rows=>rows.reduce((out,key)=>(out[key]=(out[key]??0)+1,out),{}),
        distribution=values=>values.length?{n:values.length,min:Math.min(...values),max:Math.max(...values),mean:values.reduce((a,b)=>a+b,0)/values.length}:{n:0,min:null,max:null,mean:null};
    const groups={};
    for(const key of ['captured','not-captured']){
        const rows=cases.filter(c=>c.captured===(key==='captured')),landed=rows.filter(c=>c.arrival.registeredLanding);
        groups[key]={routes:rows.length,landed:landed.length,qualifiedReceiverExits:landed.filter(c=>c.arrival.receiverQualifiedExit!==null).length,
            preLandingSpeed:distribution(landed.map(c=>c.arrival.beforeLanding.speed)),
            registeredLandingSpeed:distribution(landed.map(c=>c.arrival.atLanding.speed)),
            preLandingVerticalVelocity:distribution(landed.map(c=>c.arrival.beforeLanding.velocity.y))};
    }
    return finite({routes:cases.length,captured:cases.filter(c=>c.captured).length,notCaptured:cases.filter(c=>!c.captured).length,
        categories:hist(cases.map(c=>c.category)),terminations:hist(cases.map(c=>c.termination)),groups,
        replayExactlyMatches:cases.every(c=>c.detail.instrumentedReplayExactlyMatches),
        ambiguousSameStepCurrentFuture:cases.filter(c=>c.detail.ambiguousSimultaneousExits.length).map(c=>c.candidateId),
        cases:cases.map(c=>({candidateId:c.candidateId,category:c.category,
            receiverIndex:c.detail.receiverIndex,landingStep:c.detail.landingStep,
            receiverExitCrossings:c.detail.receiverExitCrossingsAfterLanding.map(g=>({step:g.step,time:g.time,
                signedHeightError:g.signedHeightError,sidewaysDistance:g.sidewaysDistance,heightMargin:g.heightMargin,
                heightPass:g.heightPass,horizontalPass:g.horizontalPass,accepted:g.accepted})),
            terminalExitPosition:c.detail.terminalExitPosition})),
        interpretation:'Descriptive fixed-TRAIN evidence, not causal friction estimation, label repair or real-world calibration.',
        dynamicEvidenceMayEnterStaticDesignInputs:false,physicsOrObserverChangesAuthorized:false,
        newPhysicalRuns:0,optimizerSteps:0,testOpened:false,formalTrainingEligible:false});
}

export function curvePlan(proposal,entries,closure,trainIds,basinEvidence,makeContract,physics){
    need(proposal.physicsExecutionAuthorized===false&&proposal.readyForPhysics===false,'AJ-proposal-not-execution');
    const byId=new Map(entries.map(e=>[e.row.candidateId,e])),seen=new Set(),batches=[];
    for(const [index,pool] of proposal.proposedCurveCoveragePools.entries()){
        need(pool.mechanism===CURVE&&pool.knownSameMechanismCaptured===0&&pool.candidateIds.length===4,'fixed-uncovered-curve-pool');
        const rows=[];
        for(const id of pool.candidateIds){
            need(!seen.has(id)&&!trainIds.has(id),'not-old-labelled-or-duplicate');seen.add(id);
            const e=byId.get(id),assignment=closure.assignments[id];
            need(e&&e.row.reservedRole==='train-new'&&e.row.mechanism===CURVE&&e.facts.runStatus==='not-run','unlabelled-TRAIN-only');
            need(assignment.reservedRole==='train-new'&&assignment.componentId===pool.componentId,'fixed-current-component');
            const contract=makeContract(e.candidate,basinEvidence);
            need(stable(contract.physics)===stable(physics),'frozen120-physics');
            rows.push({candidateId:id,slotId:pool.slotId,componentId:pool.componentId,
                functionalEntities:e.facts.functionalEntities,orderedVisits:contract.nodes.length,
                geometryVerified:true,contractVersion:contract.version,observerLabelVersion:contract.labelVersion,
                sourceRunStatus:'not-run',expectedCaptured:null,formalTrainingEligible:false});
        }
        batches.push({batch:index+1,slotId:pool.slotId,orderedCandidateIds:[...pool.candidateIds],rows});
    }
    need(stable([...seen].sort())===stable([...proposal.proposedCandidateIds].sort()),'AJ-proposed-IDs-preserved');
    return{status:'static-plan-only-no-execution-interface',batches,plannedCandidateIds:[...seen],plannedTrials:seen.size,
        observationHorizonSeconds:120,physics,trialIndex:0,allFourCandidatesPerPool:true,
        reusePolicy:'Only identical candidateId AND actual execution-context hash may be reused; reject context drift. No old result reassignment.',
        successNotGuaranteed:true,failureRetentionRequired:true,trainingAfterLabelsAuthorized:false,
        actualExecutionContextCreated:false,physicalTrialsAuthorized:0,readyForPhysics:false,
        requiresSeparateRuntimeLedgerPreflightAndExplicitExecutionApproval:true,
        newValidationCandidatesIncluded:0,testOpened:false,formalTrainingEligible:false};
}
