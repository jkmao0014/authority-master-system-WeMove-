// Offline representation regression; never changes production physics or labels.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {COMPLETION_BUNDLE,completionManifest} from './rendered-completion-engine-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';
import {create3DObserver,label3D} from './rendered-3d-observer-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const STABILITY_ARMS=Object.freeze([
  {id:'raw-native',order:'native',flags:0},
  {id:'raw-reverse',order:'reverse',flags:0},
  {id:'raw-shuffle',order:'shuffle',flags:0},
  {id:'flags-native',order:'native',flags:152},
  {id:'flags-reverse',order:'reverse',flags:152},
  {id:'flags-shuffle',order:'shuffle',flags:152},
  {id:'canonical-raw',order:'canonical',flags:0},
  {id:'canonical-flags',order:'canonical',flags:152},
]);
export const STABILITY_SEED=20261201;
export const affectedModel=id=>/^rendered\/(?:[2-9]|1[0-2])$/.test(id);

export function reorderTriangles(positions,order,seed=STABILITY_SEED){
  assert.equal(positions.length%9,0);assert(['native','reverse','shuffle','canonical'].includes(order));
  if(order==='native')return positions.slice();
  let triangles=Array.from({length:positions.length/9},(_,i)=>positions.slice(i*9,i*9+9));
  if(order==='reverse')triangles.reverse();
  if(order==='shuffle'){
    let x=seed>>>0;for(let i=triangles.length-1;i>0;i--){x^=x<<13;x^=x>>>17;x^=x<<5;const j=(x>>>0)%(i+1);[triangles[i],triangles[j]]=[triangles[j],triangles[i]];}
  }
  if(order==='canonical')triangles.sort((a,b)=>{for(let i=0;i<9;i++)if(!Object.is(a[i],b[i]))return a[i]===0&&b[i]===0?(Object.is(a[i],-0)?-1:1):a[i]-b[i];return 0;});
  return triangles.flat();
}

export function stabilityMeshes(scheme,arm){
  return nativeProbeMeshes(scheme).map(m=>{
    const modelId=scheme.definitions[m.definition_ref].model_id;
    return{...m,positions:affectedModel(modelId)?reorderTriangles(m.positions,arm.order,STABILITY_SEED):m.positions};
  });
}

export function stabilityEngineCode(arm){
  completionManifest();assert([0,152].includes(arm.flags));
  let code=readFileSync(resolve(COMPLETION_BUNDLE,'marble-sim.mjs'),'utf8').replaceAll('\r\n','\n');
  const once=(a,b)=>{assert.equal(code.split(a).length,2);code=code.replace(a,b);};
  once("'./rapier.mjs'",JSON.stringify(pathToFileURL(resolve(COMPLETION_BUNDLE,'rapier.mjs')).href));
  if(arm.flags===152){
    const native='PHYSICS_PROFILE.internal_edges_models.includes(scheme.definitions[item.definition_ref]?.model_id) ? PHYSICS_PROFILE.internal_edges_flags : 0';
    once(native,`/^rendered\\/(?:[2-9]|1[0-2])$/.test(scheme.definitions[item.definition_ref]?.model_id)?152:(${native})`);
  }
  return code;
}

export function planFromSingleLayer(value,id){
  const r=value.record,s=value.static,c=renderedCatalog();assert(s&&s.workspace.layers===1);
  const entities=r.scheme.instances.map(instance=>{
    const model=c.modelMap.get(r.scheme.definitions[instance.definition_ref].model_id),e=s.entities.find(e=>e.instanceId===instance.id);
    assert(e);const quarter=((Math.round(e.rotation/(Math.PI/2))%4)+4)%4;
    const matrices=[[[1,0,0],[0,1,0],[0,0,1]],[[0,-1,0],[1,0,0],[0,0,1]],[[-1,0,0],[0,-1,0],[0,0,1]],[[0,1,0],[-1,0,0],[0,0,1]]];
    return{id:instance.id,model:model.name,center_mm:instance.position_m.map(x=>x*1000),r:matrices[quarter],quaternion_xyzw:instance.quaternion_xyzw};
  });
  const visits=s.visits.map(v=>({id:v.instanceId,input:v.inputPortId,output:v.outputPortId??null}));
  assert.equal(visits[0].id,r.scheme.start.instance_id);assert.equal(visits.at(-1).id,r.scheme.finish.instance_id);
  assert.equal(entities.find(e=>e.id===visits.at(-1).id).model,'MK');
  return{id,title:'单层接触回归 '+id,family:'single-layer-historical-contact-regression',entities,visits};
}

export async function simulateStability(plan,scheme,arm){
  const code=stabilityEngineCode(arm),engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
  const c=renderedCatalog(),observer=create3DObserver(plan),trace=[],digest=createHash('sha256');let parameters;
  const meshes=stabilityMeshes(scheme,arm),check=c.WTrack.check(scheme);
  const simulation=await engine.simulate(scheme,meshes,{start:c.WTrack.endpoint(scheme,scheme.start),finish:c.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},()=>{},sample=>{
    if(sample.parameters)parameters=sample.parameters;
    const{parameters:ignored,...frame}=sample;trace.push(frame);digest.update(JSON.stringify(frame)+'\n');observer.observe(frame);
  });
  const manifest=completionManifest(),representation={...arm,affectedModels:'rendered/2..12, including supports; originalMK and solid1 untouched',shuffleSeed:STABILITY_SEED,codeSHA256:sha(code)};
  const environment={version:'rendered-contact-stability-environment-v1',parentNativeEngineSHA256:manifest.nativeEngineSHA256,rapierSHA256:manifest.rapierSHA256,representation,gravity:[0,0,-9.81],ball:scheme.ball};
  const record={id:plan.id,plan,scheme,environment,environmentHash:sha(stable(environment)),simulation,trace,parameters,stepSHA256:digest.digest('hex'),observation:observer.summarize(simulation),trainingEligible:false};
  return{record,label:{...label3D(record),trainingEligible:false,qualification:'Retrospective balanced diagnostic regression of representation changes; not an independent model test, physical truth or new training admission.'},representation,meshPins:meshes.map(m=>({id:m.id,SHA256:sha(Buffer.from(new Float32Array(m.positions).buffer)),triangles:m.positions.length/9})),diagnosticOnly:true,trainingEligible:false};
}
