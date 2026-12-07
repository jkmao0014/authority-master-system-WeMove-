// New rounds use the shared numerical engine. Historical round adapters stay pinned.
import assert from 'node:assert/strict';import {readFileSync} from 'node:fs';import {resolve} from 'node:path';import {createHash} from 'node:crypto';
import {liveRuntime as legacyRuntime,liveDeployment as legacyDeployment} from './rendered-live-v1.mjs';import {unifiedNumericsEngine,NUMERICS_VERSION,NUMERICS} from './rendered-unified-numerics-v1.mjs';import {BUNDLE} from './rendered-catalog-v1.mjs';import {createObserver} from './rendered-ordered-observer-v1.mjs';import {BALL} from './rendered-v085-data-v1.mjs';import {sha,stable,PROJECT_ROOT as root} from './platform-simulation.mjs';
export {NUMERICS_VERSION};let cached;
export function numericsDeployment(){
 const pointer=JSON.parse(readFileSync(resolve(root,'assets/data/rendered-kit16/v1/numerics-v1.json'))),bytes=readFileSync(resolve(root,pointer.qualificationFile));assert.equal(sha(bytes),pointer.qualificationSHA256);const q=JSON.parse(bytes);assert(q.passed&&q.settings.solver_frequency_hz===3840);
 const d=legacyDeployment(),manifest=JSON.parse(readFileSync(resolve(root,'assets/vendor/wemove-numerics/v1/manifest.json')));
 return{...d,completionVersion:NUMERICS_VERSION,nativeEngineSHA256:manifest.files['marble-sim.mjs'],numericalSettings:NUMERICS,physicsParametersChanged:true,numericsWeightsRetrained:false,historicalValidatedLayers:d.validatedLayers,validatedLayers:[],
 note:'当前统一仿真：重力9.81，初速度0.85 m/s，摩擦0.2，恢复系数0.05；求解步长1/3840秒，网格接缝处理已开启。GNN权重保留，尚未在新环境重训或评估；新候选必须仿真复核，多层效果待验证。'};
}
export function liveNumericsRuntime(){return cached??=(async()=>{
 const base=await legacyRuntime(),engine=await unifiedNumericsEngine(),deployment=numericsDeployment(),environment={...base.environment,version:'rendered-live-unified-numerics-environment-v1',baseEnvironmentHash:base.environmentHash,nativeEngineSHA256:deployment.nativeEngineSHA256,numerics:NUMERICS,completionPolicy:engine.COMPLETION_POLICY,stopPolicy:engine.STOP_POLICY},environmentHash=sha(stable(environment)),cache=new Map(),rt={...base,environment,environmentHash};
 rt.contextForCandidate=s=>({...base.contextForCandidate(s),environmentHash});
 rt.simulateCandidate=async(s,{candidateId=s.candidateId}={})=>{const context=rt.contextForCandidate(s),scheme=context.scheme,check=base.WTrack.check(scheme),meshes=scheme.instances.map(i=>{const m=base.modelMap.get(scheme.definitions[i.definition_ref].model_id);if(!cache.has(m.id)){const b=readFileSync(resolve(BUNDLE,'apps/web/public',m.mesh_url));assert.equal(sha(b),m.mesh_sha256);const f=new Float32Array(b.buffer,b.byteOffset,b.length/4),positions=[];for(let k=0;k<f.length;k+=6)positions.push(f[k],f[k+1],f[k+2]);cache.set(m.id,positions);}return{...i,positions:cache.get(m.id)};}),observer=createObserver(s,BALL),trace=[],hash=createHash('sha256');let parameters;
  const simulation=await engine.simulate(scheme,meshes,{start:base.WTrack.endpoint(scheme,scheme.start),finish:base.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},()=>{},sample=>{if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...f}=sample;trace.push(f);hash.update(JSON.stringify(f)+'\n');observer.observe(f);});
  assert.deepEqual(simulation.ball,BALL);assert.deepEqual(parameters.gravity,[0,0,-9.81]);assert.equal(parameters.dt,Math.fround(1/3840));assert.equal(parameters.iterations,8);assert.equal(simulation.physics_profile_id,NUMERICS_VERSION);
  return{version:'rendered-live-unified-numerics-record-v1',candidateId,environment,environmentHash,sourceHash:context.sourceHash,scheme,simulation,observation:observer.summarize(simulation),trace,parameters,stepSHA256:hash.digest('hex'),runStatus:'completed',executionError:null,trainingEligible:false};
 };return rt;
})();}
