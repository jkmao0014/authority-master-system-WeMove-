// Diagnostic copy of the pinned engine; passive manifold access plus named controls.
// The production engine, meshes, physics profile and old labels remain untouched.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {COMPLETION_BUNDLE,completionManifest} from './rendered-completion-engine-v1.mjs';
import {BUNDLE,renderedCatalog} from './rendered-catalog-v1.mjs';
import {create3DObserver,label3D,localPoint} from './rendered-3d-observer-v1.mjs';
import {worldPort} from './rendered-two-layer-plans-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

const once=(text,a,b)=>{assert.equal(text.split(a).length,2,a);return text.replace(a,b);};
const cache=new Map();
export function probeEngineCode(control={}){
  completionManifest();
  let code=readFileSync(resolve(COMPLETION_BUNDLE,'marble-sim.mjs'),'utf8').replaceAll('\r\n','\n');
  code=once(code,"'./rapier.mjs'",JSON.stringify(pathToFileURL(resolve(COMPLETION_BUNDLE,'rapier.mjs')).href));
  code=once(code,'progress = () => {}, observe = () => {}) {','progress = () => {}, observe = () => {}, diagnose = () => {}) {');
  code=once(code,'      const onBlock = currentContacts[0];','      diagnose({step:step+1,world,body,sphere,ids});\n      const onBlock = currentContacts[0];');
  if(control.receiverFriction!==undefined){
    assert(control.receiverFriction>=0&&control.receiverFriction<=1);
    code=once(code,'        .setFriction(scheme.ball.friction).setRestitution(scheme.ball.restitution), body);',
      `        .setFriction(item.id==='receiver'?${control.receiverFriction}:scheme.ball.friction).setRestitution(scheme.ball.restitution), body);`);
  }
  if(control.receiverRestitution!==undefined){
    assert(control.receiverFriction===undefined);
    code=once(code,'        .setFriction(scheme.ball.friction).setRestitution(scheme.ball.restitution), body);',
      `        .setFriction(scheme.ball.friction).setRestitution(item.id==='receiver'?${control.receiverRestitution}:scheme.ball.restitution), body);`);
  }
  if(control.receiverFlags!==undefined){
    assert([16,152].includes(control.receiverFlags));
    const native='PHYSICS_PROFILE.internal_edges_models.includes(scheme.definitions[item.definition_ref]?.model_id) ? PHYSICS_PROFILE.internal_edges_flags : 0';
    code=once(code,native,`item.id==='receiver'?${control.receiverFlags}:(${native})`);
  }
  return code;
}

export function nativeProbeMeshes(scheme,control={}){
  const c=renderedCatalog();
  return scheme.instances.map(i=>{
    const m=c.modelMap.get(scheme.definitions[i.definition_ref].model_id);
    if(!cache.has(m.id)){
      const bytes=readFileSync(resolve(BUNDLE,'apps/web/public',m.mesh_url));assert.equal(sha(bytes),m.mesh_sha256);
      const floats=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4),positions=[];
      for(let j=0;j<floats.length;j+=6)positions.push(floats[j],floats[j+1],floats[j+2]);cache.set(m.id,positions);
    }
    let positions=cache.get(m.id);
    if(i.id==='receiver'&&control.reverseReceiverTriangles){
      const reversed=[];for(let j=positions.length-9;j>=0;j-=9)reversed.push(...positions.slice(j,j+9));positions=reversed;
    }
    return {...i,positions};
  });
}

export function receiverMeasurements(record){
  const {trace,plan,observation:o}=record,receiver=plan.entities.find(e=>e.id==='receiver'),visit=plan.visits.find(v=>v.id==='receiver');
  const output=worldPort(receiver,visit.output),from=o.visits[0].exitStep??0;
  const rows=trace.map((f,step)=>{
    const p=localPoint(f.p,receiver),vout=f.v.reduce((s,x,i)=>s+x*output.normal[i],0);
    return{step,t:f.t,local_mm:p,outputProgress_mm:f.p.reduce((s,x,i)=>s+(x*1000-output.position_mm[i])*output.normal[i],0),
      speed_mps:Math.hypot(...f.v),outwardSpeed_mps:vout,height_mm:f.p[2]*1000,
      mechanicalEnergyPerMass_Jpkg:.5*f.v.reduce((s,x)=>s+x*x,0)+.2*record.scheme.ball.radius_m**2*f.w.reduce((s,x)=>s+x*x,0)+9.81*f.p[2]};
  });
  const until=o.visits[1].exitStep??rows.length-1,after=rows.slice(from,until+1),maximum=after.reduce((a,b)=>a.outputProgress_mm>b.outputProgress_mm?a:b);
  const firstReturn=rows.find((x,i)=>i>maximum.step&&i<=until&&x.outputProgress_mm<maximum.outputProgress_mm-.1&&x.outwardSpeed_mps<-.005);
  const firstRiser=trace.findIndex(f=>f.contacts.includes('riser'));
  return{receiver:receiver.model,sourceExitStep:from,receiverExitStep:o.visits[1].exitStep,receiverPassed:o.visits[1].exitStep!==null,
    orderedCapture:o.captureObserved,maximum,firstReturn:firstReturn??null,firstRiserContactStep:firstRiser<0?null:firstRiser,
    atSourceExit:rows[from],atFirstRiser:firstRiser<0?null:rows[firstRiser],last:rows.at(-1),rows};
}

export async function probeReceiver(plan,scheme,control={}){
  const c=renderedCatalog(),code=probeEngineCode(control),codeSHA256=sha(code);
  const engine=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
  const observer=create3DObserver(plan),trace=[],digest=createHash('sha256'),details=[];
  const meshes=nativeProbeMeshes(scheme,control),check=c.WTrack.check(scheme);let parameters,mass_kg,inertia_kgm2;
  const simulation=await engine.simulate(scheme,meshes,{start:c.WTrack.endpoint(scheme,scheme.start),finish:c.WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},()=>{},sample=>{
    if(sample.parameters)parameters=sample.parameters;
    const {parameters:ignored,...frame}=sample;trace.push(frame);digest.update(JSON.stringify(frame)+'\n');observer.observe(frame);
  },x=>{
    if(mass_kg===undefined){mass_kg=x.body.mass();const a=x.body.principalInertia();inertia_kgm2=[a.x,a.y,a.z];}
    if(x.step>120)return; // Dense passive contact evidence through the first reversal.
    const manifolds=[];
    x.world.contactPairsWith(x.sphere,other=>x.world.contactPair(x.sphere,other,(m,flipped)=>{
      const id=x.ids.get(other.handle);if(!['receiver','source','riser','riser-support'].includes(id))return;
      const contacts=Array.from({length:m.numContacts()},(_,i)=>({distance_m:m.contactDist(i),normalImpulse_Ns:m.contactImpulse(i),tangentX_Ns:m.contactTangentImpulseX(i),tangentY_Ns:m.contactTangentImpulseY(i)}));
      if(!m.numSolverContacts()&&!contacts.some(c=>c.normalImpulse_Ns>0))return;
      const n=m.normal();manifolds.push({id,triangle:flipped?m.subshape1():m.subshape2(),normalFromSurface:[n.x,n.y,n.z].map(v=>flipped?v:-v),contacts,
        solverContacts:Array.from({length:m.numSolverContacts()},(_,j)=>{const p=m.solverContactPoint(j);return{point_m:[p.x,p.y,p.z],distance_m:m.solverContactDist(j),friction:m.solverContactFriction(j),restitution:m.solverContactRestitution(j)};})});
    }));
    details.push({step:x.step,manifolds});
  });
  const environment={version:'rendered-receiver-passive-probe-v1',nativeEngineSHA256:completionManifest().nativeEngineSHA256,rapierSHA256:completionManifest().rapierSHA256,
    codeSHA256,control,ball:scheme.ball,gravity_mps2:[0,0,-9.81],qualification:'Diagnostic-only controls, never training or live deployment.'};
  const record={id:plan.id,plan,scheme,environment,environmentHash:sha(stable(environment)),simulation,parameters,trace,stepSHA256:digest.digest('hex'),observation:observer.summarize(simulation),trainingEligible:false};
  return{record,label:{...label3D(record),trainingEligible:false,qualification:'Diagnostic route outcome only. Some controls intentionally disconnect ports or change contact representation; not admission as a valid candidate.'},details,mass_kg,inertia_kgm2,measurements:receiverMeasurements(record),diagnosticOnly:true,trainingEligible:false};
}
