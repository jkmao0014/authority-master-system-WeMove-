// Geometry/route identity independent of kit, native IDs, global XY translation and yaw.
import {sha,stable} from './platform-simulation.mjs';
export function physicalKey(input){const variants=[];for(let yaw=0;yaw<4;yaw++){const rot=p=>{let[x,y,z]=p;for(let i=0;i<yaw;i++)[x,y]=[-y,x];return[x,y,z].map(x=>Math.round(x*1e4)/1e4);};
 const body=e=>[e.model,rot(e.center_mm),[0,1,2].map(k=>rot(e.rotation.map(row=>row[k])))],map=new Map(input.entities.map(e=>[e.id,body(e)])),port=p=>p?[rot(p.position_mm),rot(p.normal)]:null;
 variants.push(stable({bodies:[...map.values()].sort((a,b)=>stable(a).localeCompare(stable(b))),visits:input.visits.map(v=>[map.get(v.entityId),port(v.input),port(v.output)]),release:rot(input.task.releasePosition_mm),releaseNormal:rot(input.task.releaseNormal)}));}return sha(variants.sort()[0]);}
