import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {createRenderedSimulation} from './rendered-simulation-v1.mjs';
import {renderedEngine,BUNDLE} from './rendered-catalog-v1.mjs';
import {createObserver} from './rendered-ordered-observer-v1.mjs';
import {derivePlatformLabel} from './platform-dataset-labels.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const BALL=Object.freeze({radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
export const canonicalStatic=s=>{s=structuredClone(s);s.physics.initialSpeedCells=BALL.initial_speed_mps/.048;s.physics.friction=BALL.friction;return s;};
// Exact physical route deduplication retains absolute placement and model identity.
export function physicalKey(s){return sha(stable({entities:s.entities,visits:s.visits,transitions:s.transitions,workspace:s.workspace,
 initialPosition:s.initialPosition,basinEvidence:s.basinEvidence,basinRule:s.basinRule,channelProofSHA256:s.channelProofSHA256}));}
// Conservative full-layout template grouping: ignore stock/model substitutions and rigid
// horizontal transforms. Keep heights, geometric port positions and entity reuse order.
export function familyKey(s){const first=s.entities.find(e=>e.instanceId===s.visits[0].instanceId),q=x=>Math.round(x*1e4)/1e4,variants=[];
 for(const mirror of [1,-1])for(let yaw=0;yaw<4;yaw++){
  const transform=(x,z)=>{let a=x*mirror,b=z;for(let i=0;i<yaw;i++)[a,b]=[-b,a];return[q(a),q(b)];};
  const point=p=>{if(!p)return null;const[x,z]=transform(p.x-first.col-.5,p.z-first.row-.5);return[x,q(p.y-first.layer),z];},ids=new Map();
  const walk=s.visits.map(v=>{const e=s.entities.find(e=>e.instanceId===v.instanceId);if(!ids.has(e.instanceId))ids.set(e.instanceId,ids.size);
   const[x,z]=transform(e.col-first.col,e.row-first.row);return[ids.get(e.instanceId),x,z,e.layer-first.layer,point(v.input),point(v.output),v.terminal];});
  variants.push(stable(walk));
 }
 return sha(variants.sort()[0]);
}
export function roleForFamily(key){const n=parseInt(key.slice(0,8),16)%100;return n<70?'fit':n<85?'development':'reserved-development';}
export function fixedLabel(r,protocolHash){assert.deepEqual(r.simulation.ball,BALL);
 const base=derivePlatformLabel(r,{environmentHash:r.environmentHash,profile:{ball:BALL},protocolHash}),captureTime=r.observation.capture?.time??Infinity,
 transfers=r.simulation.transitions.filter(t=>t.kind==='free_flight'&&t.start_s<captureTime&&t.from_instance!==t.to_instance);
 if(base.status==='success'&&transfers.length)return{...base,version:'rendered-v085-no-transfer-label-v1',status:'failure',captureLabel:0,classificationMask:true,
  successfulEffectiveMotionTime_s:null,timeRegressionMask:false,captureTime_s:null,reason:'undeclared-inter-block-flight',orderedStatus:base.status,interBlockFlights:transfers.length};
 return{...base,version:'rendered-v085-no-transfer-label-v1',orderedStatus:base.status,interBlockFlights:transfers.length};
}
export async function dataRuntime(){const rt=await createRenderedSimulation(),engine=await renderedEngine(),cache=new Map(),
 environment={version:'rendered-v085-environment-v1',baseEnvironmentHash:rt.environmentHash,baseEnvironment:rt.environment,observerVersion:rt.environment.observerVersion,
  gravity_mps2:[0,0,-9.81],actualBall:BALL,qualification:'audited-development-data-only'},environmentHash=sha(stable(environment));
 async function simulate(s,id){s=canonicalStatic(s);const scheme=structuredClone(rt.contextForCandidate(s).scheme);scheme.ball={...BALL};rt.WTrack.validate(scheme);
  const meshes=scheme.instances.map(i=>{const m=rt.modelMap.get(scheme.definitions[i.definition_ref].model_id);if(!cache.has(m.id)){const b=readFileSync(resolve(BUNDLE,'apps/web/public',m.mesh_url));assert.equal(sha(b),m.mesh_sha256);
   const f=new Float32Array(b.buffer,b.byteOffset,b.length/4),p=[];for(let j=0;j<f.length;j+=6)p.push(f[j],f[j+1],f[j+2]);cache.set(m.id,p);}return{...i,positions:cache.get(m.id)};});
  const observer=createObserver(s,BALL),trace=[],digest=createHash('sha256');let parameters;const check=rt.WTrack.check(scheme),simulation=await engine.simulate(scheme,meshes,
   {start:rt.WTrack.endpoint(scheme,scheme.start),finish:rt.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},()=>{},sample=>{
    if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...frame}=sample;trace.push(frame);digest.update(JSON.stringify(frame)+'\n');observer.observe(frame);});
  assert.deepEqual(simulation.ball,BALL);assert.deepEqual(parameters.gravity,[0,0,-9.81]);
  return{static:s,record:{version:'rendered-v085-record-v1',candidateId:id,environment,environmentHash,sourceHash:sha(stable(s)),scheme,simulation,
   observation:observer.summarize(simulation),trace,parameters,stepSHA256:digest.digest('hex'),runStatus:'completed',executionError:null,trainingEligible:false}};
 }
 return{rt,environment,environmentHash,simulate};
}
