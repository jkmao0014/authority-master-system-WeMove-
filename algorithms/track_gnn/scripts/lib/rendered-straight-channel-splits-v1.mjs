import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {cubeRotations,quaternion,applyR,modelQuery} from './rendered-two-layer-plans-v1.mjs';
import {certifyPath} from './rendered-mesh-query-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const VERSION='original-straight-channel-interior-port-splits-v1';
const tolerance=.00002;
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0);
let channels;

// Split only an existing registered straight witness at an existing interior
// port in the same connected component. Meshes, port positions and stock stay
// authoritative. This registers a possible passage, not its dynamic outcome.
export function straightChannelSplits(){
 if(channels)return channels;
 const catalog=renderedCatalog(),unique=new Map();
 for(const proof of catalog.proof.models){
  const model=catalog.modelMap.get(proof.modelId);
  for(const original of proof.channels.filter(c=>!c.terminal&&c.path.kind==='straight'&&c.path.points.length===2)){
   const [a,b]=original.path.points;
   const delta=b.map((x,i)=>x-a[i]),length2=dot(delta,delta);
   const first=model.ports.find(p=>p.id===original.inputPortId);
   if(length2===0)continue;
   for(const port of model.ports){
    if(port.id===original.inputPortId||port.id===original.outputPortId||port.component!==first.component)continue;
    const point=port.position_m.map(x=>x*1000),offset=point.map((x,i)=>x-a[i]);
    const fraction=dot(offset,delta)/length2;
    if(fraction<=0||fraction>=1)continue;
    if(Math.hypot(...offset.map((x,i)=>x-fraction*delta[i]))>tolerance)continue;
    for(const end of [original.inputPortId,original.outputPortId]){
     const endpoint=model.ports.find(p=>p.id===end),points=[point,endpoint.position_m.map(x=>x*1000)];
     const proof=certifyPath(modelQuery(model.name).query,points,{radius:8,step:.2});
     if(!proof.passed)continue;
     const key=stable([model.name,port.id,end]);
     unique.set(key,{model:model.name,input:port.id,output:end,points,kind:'straight',
      provenance:VERSION,originalChannel:[original.inputPortId,original.outputPortId],
      continuousLowerBound_mm:proof.continuousLowerBound_mm});
    }
   }
  }
 }
 channels=[...unique.values()].sort((a,b)=>stable(a).localeCompare(stable(b)));
 return channels;
}

export function splitForwardModes(){
 const modes=new Map();
 for(const channel of straightChannelSplits())for(const reverse of [false,true])for(const r of cubeRotations()){
  const localPoints=reverse?[...channel.points].reverse():channel.points;
  const points=localPoints.map(p=>applyR(r,p));
  if(points.some((p,i)=>i&&p[2]>points[i-1][2]+.000011))continue;
  const input=reverse?channel.output:channel.input,output=reverse?channel.input:channel.output;
  const model=renderedCatalog().modelMap.get('rendered/'+channel.model);
  const ip=model.ports.find(p=>p.id===input),op=model.ports.find(p=>p.id===output);
  const inormal=applyR(r,ip.normal),onormal=applyR(r,op.normal);
  if(inormal[2]<0||onormal[2]>0)continue;
  const id=sha(stable([channel.model,r,input,output]));
  modes.set(id,{id,model:channel.model,r,quaternion_xyzw:quaternion(r),input,output,
   ip:applyR(r,ip.position_m.map(x=>x*1000)),op:applyR(r,op.position_m.map(x=>x*1000)),inormal,onormal,
   localPoints,kind:channel.kind,provenance:VERSION,originalChannel:channel.originalChannel});
 }
 return [...modes.values()].sort((a,b)=>a.id.localeCompare(b.id));
}
