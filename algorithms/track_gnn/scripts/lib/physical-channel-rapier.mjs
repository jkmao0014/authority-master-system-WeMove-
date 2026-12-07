import * as RAPIER from '../../src/rapier.es.js';
import { resolve } from 'node:path';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { UNIFORM_CHANNEL_PHYSICS, validateChannelWalk, crossedChannelExit } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { DIRS } from '../../assets/vendor/motion-design/Math.js';

let initialized;
export async function initializeChannelRapier(){initialized??=RAPIER.init();await initialized;}
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z);
const inEnvelope=(p,n,c)=>Math.abs(p.x-n.placement.col-.5)<=.7&&Math.abs(p.z-n.placement.row-.5)<=.7
    &&p.y>=Math.min(n.input.y,n.output?.y??n.input.y)+c.radiusCells-.2
    &&p.y<=Math.max(n.input.y,n.output?.y??n.input.y)+c.radiusCells+.25;

export async function runPhysicalChannelTrial(fixture,{root,physics=UNIFORM_CHANNEL_PHYSICS}={}){
    await initializeChannelRapier();
    const walk=validateChannelWalk(fixture.graph,fixture.walk,{requireMK:fixture.complete});
    const c=physics,s=c.cellSize;
    const world=new RAPIER.World({x:0,y:c.gravityCells*s,z:0});world.timestep=c.timeStep;
    const triangleEvidence=[],colliderFriction=[],meshes=new Map();
    try{
        for(const entity of fixture.graph.entities){
            const mesh=loadGlbCollisionMesh(resolve(root,'assets/models/edited',entity.modelName));
            meshes.set(entity.instanceId,mesh);
            const body=world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation((entity.col+.5)*s,(entity.layer+.5)*s,(entity.row+.5)*s)
                .setRotation({x:0,y:Math.sin((entity.rotation||0)/2),z:0,w:Math.cos((entity.rotation||0)/2)}));
            const collider=world.createCollider(RAPIER.ColliderDesc.trimesh(mesh.vertices,mesh.indices).setFriction(c.friction).setRestitution(c.restitution),body);
            triangleEvidence.push({instanceId:entity.instanceId,modelName:entity.modelName,sha256:mesh.sha256,triangles:mesh.triangleCount});
            colliderFriction.push(collider.friction());
        }
        const first=walk.sequence[0],direction=DIRS[first.mode.inputTravelDir];
        if(first.mode.entryLane!=='top')throw Error('lower-channel-release-initialization-pending');
        // Port height is a geometry reference, NOT the groove floor. Preserve
        // RobustRapierEvaluator's above-visible-bounds release, preventing overlap.
        const surfaceY=first.placement.layer+.5+meshes.get(first.instanceId).bounds.max[1]/s;
        const initialPosition={x:first.input.x+direction.x*c.startInsetCells,y:surfaceY+c.radiusCells*c.startRadiusLift,z:first.input.z+direction.z*c.startInsetCells};
        const ball=world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(initialPosition.x*s,initialPosition.y*s,initialPosition.z*s)
            .setLinvel(direction.x*c.initialSpeedCells*s,0,direction.z*c.initialSpeedCells*s).setCcdEnabled(true)
            .setLinearDamping(c.linearDamping).setAngularDamping(c.angularDamping));
        const ballCollider=world.createCollider(RAPIER.ColliderDesc.ball(c.radiusCells*s).setMass(c.mass).setFriction(c.friction).setRestitution(c.restitution),ball);
        const trajectory=[{time:0,...initialPosition,speed:c.initialSpeedCells,visitIndex:0}];
        const visits=[{sequenceIndex:0,channelId:first.channelId,instanceId:first.instanceId,time:0}];
        let previous=initialPosition,index=0,lastProgress=0,offRouteTime=0,effectiveMotionTime=0,trajectoryLength=0,captured=false,probeCompleted=false,reason='timeout',time=0;
        for(let step=1;step<=Math.ceil(c.maxTime/c.timeStep);step++){
            world.step();time=step*c.timeStep;
            const raw=ball.translation(),velocity=ball.linvel();
            const position={x:raw.x/s,y:raw.y/s,z:raw.z/s},speed=Math.hypot(velocity.x,velocity.y,velocity.z)/s;
            if(![position.x,position.y,position.z,speed].every(Number.isFinite))throw Error('nonfinite-physics-state');
            trajectoryLength+=distance(previous,position);
            const onRoute=walk.sequence.some(n=>inEnvelope(position,n,c));
            if(onRoute&&speed>c.speedThreshold)effectiveMotionTime+=c.timeStep;
            offRouteTime=onRoute?0:offRouteTime+c.timeStep;
            const current=walk.sequence[index];
            // Never set velocity/translation after initialization; gravity/contact drive all motion.
            if(index<walk.sequence.length-1&&crossedChannelExit(previous,position,current,c)){
                index++;lastProgress=time;
                visits.push({sequenceIndex:index,channelId:walk.sequence[index].channelId,instanceId:walk.sequence[index].instanceId,time});
            }
            trajectory.push({time,...position,speed,visitIndex:index});
            const target=walk.sequence[index];
            if(!fixture.complete&&index===walk.sequence.length-1&&crossedChannelExit(previous,position,target,c)){
                probeCompleted=true;reason='probe-exit-observed';break;
            }
            if(target.terminal&&index===walk.sequence.length-1){
                const center={x:target.placement.col+.5,y:target.input.y+c.radiusCells,z:target.placement.row+.5};
                if(Math.hypot(position.x-center.x,position.z-center.z)<=c.captureRadius&&Math.abs(position.y-center.y)<=c.captureHeightTolerance){captured=true;reason='captured';break;}
            }
            if(position.y< -1.5||position.x< -1||position.z< -1||position.x>fixture.graph.workspace.cols+1||position.z>fixture.graph.workspace.rows+1){reason='fell-out';break;}
            if(offRouteTime>1){reason='off-route';break;}
            if(speed<=c.speedThreshold&&time-lastProgress>=c.stallWait){reason='stalled';break;}
            previous=position;
        }
        return {engine:'Rapier3D',engineVersion:RAPIER.version(),runStatus:'completed',experimentKind:fixture.experimentKind,
            captured,probeCompleted,captureLabel:fixture.complete?Number(captured):null,effectiveMotionTime,trajectoryLength,
            score:effectiveMotionTime*(captured?1:.25),failureType:captured||probeCompleted?null:reason,time,
            failureChannelId:captured?null:walk.sequence[index].channelId,failureSequenceIndex:captured?null:index,
            failureModelName:captured?null:walk.sequence[index].modelName,failurePosition:captured?null:trajectory.at(-1),
            visits,trajectory,initialPosition,initialSpeedCells:c.initialSpeedCells,startVerticalMode:c.startVerticalMode,
            colliderFriction,ballFriction:ballCollider.friction(),triangleEvidence,
            labelMask:fixture.complete,labelSource:fixture.complete?'real-rapier-channel-gates-v1':'diagnostic-prefix-not-a-training-label',
            physicsVersion:c.version,geometryVersion:fixture.graph.geometryVersion,objectiveVersion:c.labelVersion,
            formalTrainingEligible:false,executionError:null};
    }finally{world.free();}
}
