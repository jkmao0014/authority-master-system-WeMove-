import * as RAPIER from '../../src/rapier.es.js';
import { resolve } from 'node:path';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { initializeChannelRapier } from './physical-channel-rapier.mjs';
import { UNIFORM_CHANNEL_PHYSICS as physics } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { DIRS,stableStringify } from '../../assets/vendor/motion-design/Math.js';
import { validateClosedReuseCandidate,initialClosedReuseState,advanceClosedReuseState,closedReuseScope,CLOSED_REUSE_OBJECTIVE } from '../../assets/vendor/motion-design/ClosedPhysicalReuseSearch.js';

const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z),canonical=x=>stableStringify(JSON.parse(JSON.stringify(x)));
export async function runClosedReuseTrial(candidate,{root,evidence}={}){
    validateClosedReuseCandidate(candidate,evidence);await initializeChannelRapier();const c=physics,s=c.cellSize;
    const world=new RAPIER.World({x:0,y:c.gravityCells*s,z:0});world.timestep=c.timeStep;
    const meshes=new Map(),colliders=new Map(),triangleEvidence=[],colliderFriction=[];
    try{
        for(const entity of candidate.graph.entities){
            const mesh=loadGlbCollisionMesh(resolve(root,'assets/models/edited',entity.modelName));meshes.set(entity.instanceId,mesh);
            const proof=entity.modelName==='4.glb'?evidence.fourEvidence:evidence.curveEvidence[entity.modelName];
            if(proof&&proof.assetSHA256!==mesh.sha256)throw Error('collision-mesh-does-not-match-measured-evidence');
            const body=world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation((entity.col+.5)*s,(entity.layer+.5)*s,(entity.row+.5)*s)
                .setRotation({x:0,y:Math.sin(entity.rotation/2),z:0,w:Math.cos(entity.rotation/2)}));
            const collider=world.createCollider(RAPIER.ColliderDesc.trimesh(mesh.vertices,mesh.indices).setFriction(c.friction).setRestitution(c.restitution),body);
            colliders.set(entity.instanceId,collider);colliderFriction.push(collider.friction());
            triangleEvidence.push({instanceId:entity.instanceId,sha256:mesh.sha256,triangles:mesh.triangleCount});
        }
        const first=candidate.graph.nodes.find(n=>n.channelId===candidate.walk[0]),d=DIRS[first.mode.inputTravelDir];
        const initialPosition={x:first.input.x+d.x*c.startInsetCells,y:first.placement.layer+.5+meshes.get(first.instanceId).bounds.max[1]/s+c.radiusCells*c.startRadiusLift,z:first.input.z+d.z*c.startInsetCells};
        const ball=world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(initialPosition.x*s,initialPosition.y*s,initialPosition.z*s)
            .setLinvel(d.x*c.initialSpeedCells*s,0,d.z*c.initialSpeedCells*s).setCcdEnabled(true).setLinearDamping(c.linearDamping).setAngularDamping(c.angularDamping));
        const bc=world.createCollider(RAPIER.ColliderDesc.ball(c.radiusCells*s).setMass(c.mass).setFriction(c.friction).setRestitution(c.restitution),ball);
        const touches=id=>{let result=false;world.contactPair(bc,colliders.get(id),m=>{if(m.numContacts()>0||m.numSolverContacts()>0)result=true;});return result;};
        const state=initialClosedReuseState(candidate),trajectory=[{time:0,...initialPosition,speed:c.initialSpeedCells,phase:state.phase,index:0,contacts:[],effective:false}];
        let prior=initialPosition,time=0,lastMotion=0,effectiveMotionTime=0,trajectoryLength=0,failureType='timeout';
        for(let step=1;step<=Math.ceil(c.maxTime/c.timeStep);step++){
            // Initialization above is the only position/velocity assignment.
            world.step();time=step*c.timeStep;const p=ball.translation(),v=ball.linvel(),position={x:p.x/s,y:p.y/s,z:p.z/s},speed=Math.hypot(v.x,v.y,v.z)/s;
            if(![position.x,position.y,position.z,speed].every(Number.isFinite))throw Error('nonfinite-physics-state');
            const contacts=[...colliders.keys()].filter(touches),effective=speed>c.speedThreshold&&closedReuseScope(position,state,candidate,c);
            if(effective)effectiveMotionTime+=c.timeStep;trajectoryLength+=distance(prior,position);if(speed>c.speedThreshold)lastMotion=time;
            advanceClosedReuseState(state,prior,position,contacts,step,candidate,c);
            trajectory.push({time,...position,speed,contacts,effective,phase:state.phase,index:state.index});
            if(state.captured){failureType=null;break;}
            if(position.y< -1||position.x<0||position.z<0||position.x>candidate.task.workspace.cols||position.z>candidate.task.workspace.rows){failureType='fell-out';break;}
            if(time-lastMotion>c.stallWait){failureType='stalled';break;}prior=position;
        }
        return{candidateId:candidate.candidateId,taskId:candidate.taskId,runStatus:'completed',engine:'Rapier3D',engineVersion:RAPIER.version(),state,
            captured:state.captured,captureLabel:Number(state.captured),labelMask:true,labelSource:'real-rapier-height-verified-reuse-development-p6-v1',
            captureLabelMeaning:'captured-within-frozen-30-second-horizon',evaluationHorizonSeconds:c.maxTime,
            effectiveMotionTimeCensored:failureType==='timeout',
            labelMasks:{captureWithinHorizon:true,observedEffectiveMotionTime:true,completedCaptureTime:state.captured,uncensoredEffectiveMotionTime:failureType!=='timeout'},
            time,effectiveMotionTime,trajectoryLength,score:effectiveMotionTime*(state.captured?1:.25),failureType,
            failurePhase:state.captured?null:state.phase,failureSequenceIndex:state.captured?null:state.index,
            failureModelName:state.captured?null:state.phase==='contact'?candidate.graph.nodes.find(n=>n.channelId===candidate.walk[state.index]).modelName:'airborne-or-MK',
            failurePosition:state.captured?null:trajectory.at(-1),trajectory,initialPosition,initialSpeedCells:c.initialSpeedCells,startVerticalMode:c.startVerticalMode,
            colliderFriction,ballFriction:bc.friction(),triangleEvidence,physicsVersion:c.version,geometryVersion:candidate.graph.geometryVersion,
            objectiveVersion:CLOSED_REUSE_OBJECTIVE,gnnInvoked:false,formalTrainingEligible:false,executionError:null};
    }finally{world.free();}
}
export function validateClosedReuseRecord(record,candidate,physicalContextHash){
    if(record.candidateId!==candidate.candidateId||record.taskId!==candidate.taskId||record.physicalContextHash!==physicalContextHash||record.trialIndex!==0)throw Error('closed-reuse-context-mismatch');
    if(record.formalTrainingEligible!==false||record.gnnInvoked!==false)throw Error('invalid-development-state');
    if(record.runStatus==='execution-error'){
        if(record.captured!==null||record.captureLabel!==null||record.labelMask!==false||!record.executionError)throw Error('execution-error-label-must-be-masked');return true;
    }
    if(record.runStatus!=='completed'||record.engine!=='Rapier3D'||record.physicsVersion!==physics.version||record.geometryVersion!==candidate.graph.geometryVersion
        ||record.initialSpeedCells!==physics.initialSpeedCells||record.objectiveVersion!==CLOSED_REUSE_OBJECTIVE||typeof record.captured!=='boolean'
        ||record.captureLabel!==Number(record.captured)||record.labelMask!==true||record.executionError!==null)throw Error('invalid-closed-physical-label');
    if(![record.time,record.effectiveMotionTime,record.trajectoryLength,record.score].every(v=>Number.isFinite(v)&&v>=0))throw Error('invalid-physical-metrics');
    if(record.evaluationHorizonSeconds!==physics.maxTime||record.time>physics.maxTime+1e-8||record.captureLabelMeaning!=='captured-within-frozen-30-second-horizon'
        ||record.effectiveMotionTimeCensored!==(record.failureType==='timeout')
        ||canonical(record.labelMasks)!==canonical({captureWithinHorizon:true,observedEffectiveMotionTime:true,completedCaptureTime:record.captured,uncensoredEffectiveMotionTime:record.failureType!=='timeout'})
        ||record.failureType==='timeout'&&Math.abs(record.time-physics.maxTime)>1e-8)throw Error('invalid-horizon-or-censoring-label');
    if(!Array.isArray(record.trajectory)||record.trajectory.length<2)throw Error('missing-trajectory');
    const state=initialClosedReuseState(candidate),ids=new Set(candidate.graph.entities.map(e=>e.instanceId));let motion=0,length=0;
    for(let i=0;i<record.trajectory.length;i++){
        const p=record.trajectory[i];if(![p.time,p.x,p.y,p.z,p.speed].every(Number.isFinite)||p.speed<0||!Array.isArray(p.contacts)
            ||p.contacts.some(id=>!ids.has(id))||new Set(p.contacts).size!==p.contacts.length)throw Error('invalid-trajectory');
        if(!i){if(p.time!==0||p.phase!=='contact'||p.index!==0||p.effective!==false)throw Error('invalid-initial-sample');continue;}
        const prior=record.trajectory[i-1];if(Math.abs(p.time-i*physics.timeStep)>1e-8||state.captured)throw Error('invalid-trajectory-time');
        const effective=p.speed>physics.speedThreshold&&closedReuseScope(p,state,candidate,physics);
        if(effective!==p.effective)throw Error('invalid-effective-motion-sample');if(effective)motion+=physics.timeStep;length+=distance(prior,p);
        advanceClosedReuseState(state,prior,p,p.contacts,i,candidate,physics);
        if(state.phase!==p.phase||state.index!==p.index)throw Error('invalid-physical-progress');
    }
    if(canonical(state)!==canonical(record.state)||state.captured!==record.captured)throw Error('physical-reuse-replay-mismatch');
    if(Math.abs(motion-record.effectiveMotionTime)>1e-8||Math.abs(length-record.trajectoryLength)>1e-8
        ||Math.abs(record.time-record.trajectory.at(-1).time)>1e-8||Math.abs(record.score-motion*(record.captured?1:.25))>1e-8)throw Error('trajectory-metric-mismatch');
    if(record.captured?(!state.completedPhysicalReuse||state.visits.length!==candidate.plannedVisitCount||record.failureType!==null)
        :(!['stalled','fell-out','timeout'].includes(record.failureType)||!record.failurePosition))throw Error('invalid-capture-or-failure-evidence');
    if(record.colliderFriction.length!==candidate.graph.entities.length||[...record.colliderFriction,record.ballFriction].some(f=>!Number.isFinite(f)||Math.abs(f-physics.friction)>1e-6))throw Error('friction-changed');
    return true;
}
