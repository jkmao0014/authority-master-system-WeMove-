// Bounded backward search of actual channel poses. No simulation steering or free supports.
import assert from 'node:assert/strict';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {I,cubeRotations,applyR,quaternion,worldPort,pointWorld,modelQuery,poseBearing,certifyLayoutPath,planScheme} from './rendered-two-layer-plans-v1.mjs';
import {kitStock,fitsStock} from './rendered-bore-join-audit-v1.mjs';
import {certifyPath} from './rendered-mesh-query-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';
const T=.00002,near=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<T,cell=p=>p.map(x=>Math.round(x*10000)/10000).join(','),add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]);
const bearingMemo=new Map();export function bearing(e,face){const k=e.model+stable(e.r)+face;if(!bearingMemo.has(k))bearingMemo.set(k,poseBearing(e,face));return bearingMemo.get(k);}
export function reverseModes(riserProof){
 assert(certifyPath(modelQuery('11').query,riserProof.points,{step:.2}).passed);
 const catalog=renderedCatalog(),channels=[];
 for(const proof of catalog.proof.models)for(const c of proof.channels)if(!c.terminal)channels.push({model:catalog.modelMap.get(proof.modelId).name,input:c.inputPortId,output:c.outputPortId,points:c.path.points,kind:c.path.kind,provenance:'registered'});
 channels.push({model:'11',input:'x+:1',output:'z+:1',points:riserProof.points,kind:'centre-to-top-elbow',provenance:'original11-certified-grid-corridor'});
 const unique=new Map();let attempted=0;
 for(const c of channels)for(const reverse of [false,true])for(const r of cubeRotations()){
  attempted++;const input=reverse?c.output:c.input,output=reverse?c.input:c.output,points=(reverse?[...c.points].reverse():c.points).map(p=>applyR(r,p));
  if(points.some((p,i)=>i&&p[2]>points[i-1][2]+.000011))continue;
  const m=modelQuery(c.model).model,ip0=m.ports.find(p=>p.id===input),op0=m.ports.find(p=>p.id===output),ip=applyR(r,ip0.position_m.map(x=>x*1000)),op=applyR(r,op0.position_m.map(x=>x*1000)),inormal=applyR(r,ip0.normal),onormal=applyR(r,op0.normal);
  if(inormal[2]<0||onormal[2]>0)continue;
  const mode={model:c.model,input,output,r,ip,op,inormal,onormal,points,localPoints:reverse?[...c.points].reverse():c.points,kind:c.kind,provenance:c.provenance};
  const e={model:c.model,r},rank=(bearing(e,'bottom').passed?0:2)+(bearing(e,'top').passed?0:1)+(stable(r)===stable(I)?-.5:0),k=stable([c.model,ip,op,inormal,onormal]);
  // Keep one bearing-preferred roll per identical model/posed channel state.
  if(!unique.has(k)||rank<unique.get(k).rank)unique.set(k,{...mode,rank});
 }
 return{attempted,modes:[...unique.values()].sort((a,b)=>stable([a.model,a.ip,a.op,a.r]).localeCompare(stable([b.model,b.ip,b.op,b.r]))),rollCoverage:'One bearing-preferred roll per identical model/posed endpoints; finite subset, not exhaustive.'};
}
function keyFor(entities,visits){
 const finish=entities.find(e=>e.id==='finish'),byId=new Map(entities.map(e=>[e.id,e]));
 const variants=[];for(let yaw=0;yaw<4;yaw++){
  const rot=p=>{let a=p[0],b=p[1];for(let i=0;i<yaw;i++)[a,b]=[-b,a];return[a,b,p[2]].map(x=>Math.round(x*10000)/10000);};
  variants.push(stable(visits.map(v=>{const e=byId.get(v.id),ip=worldPort(e,v.input),op=v.output?worldPort(e,v.output):null;return[e.model,rot(sub(e.center_mm,finish.center_mm)),rot(sub(ip.position_mm,finish.center_mm)),rot(ip.normal),op?rot(sub(op.position_mm,finish.center_mm)):null,op?rot(op.normal):null];})));
 }return sha(variants.sort()[0]);
}
export function reverseSearch(kits,riserProof,config={maximumVisits:7,maximumExpanded:4500,beam:900,maximumRawPerDepthLayer:64}){
 const originalInfo=reverseModes(riserProof);const info={...originalInfo,modes:originalInfo.modes.filter(m=>m.kind==='centre-to-top-elbow'||m.kind==='quarter-arc'||m.kind==='straight'&&near(m.ip,m.inormal.map(x=>x*24))&&near(m.op,m.onormal.map(x=>x*24))&&near(m.inormal,m.onormal.map(x=>-x)))},stocks=kits.map(kitStock),mk={id:'finish',model:'MK',center_mm:[312,-312,24],r:I,quaternion_xyzw:[0,0,0,1]},initial={entities:[mk],visits:[{id:'finish',input:'z+:1',output:null}]},counters={expanded:0,aligned:0,occupied:0,stock:0,supportCount:0,bearing:0,duplicate:0,beamDropped:0,rawDropped:0};
 const raw=[],seenRaw=new Set(),bucketCount=new Map(),levels=[];let frontier=[initial],stopped=false;
 for(let depth=1;depth<=config.maximumVisits&&frontier.length;depth++){
  const next=[],seenNext=new Set();
  for(const node of frontier){if(counters.expanded>=config.maximumExpanded){stopped=true;break;}counters.expanded++;const first=node.visits[0],target=worldPort(node.entities.find(e=>e.id===first.id),first.input);
   for(const mode of info.modes){if(!near(mode.onormal,target.normal.map(x=>-x)))continue;const centre=sub(target.position_mm,mode.op).map(x=>24+48*Math.round((x-24)/48));if(!near(add(centre,mode.op),target.position_mm)||centre[2]<24||centre[2]>168)continue;counters.aligned++;
    const existing=node.entities.find(e=>cell(e.center_mm)===cell(centre));
    if(existing&&(existing.id==='finish'||existing.model!==mode.model||stable(existing.r)!==stable(mode.r))){counters.occupied++;continue;}
    if(existing&&node.visits.some(v=>v.id===existing.id&&((v.input===mode.input&&v.output===mode.output)||(v.input===mode.output&&v.output===mode.input))))continue;
    const id=existing?.id??'part-'+depth,e=existing??{id,model:mode.model,center_mm:centre,r:mode.r,quaternion_xyzw:quaternion(mode.r)};
    if(e.center_mm[2]>24&&!bearing(e,'bottom').passed){counters.bearing++;continue;}
    const entities=existing?node.entities:[e,...node.entities],visits=[{id,input:mode.input,output:mode.output,kind:mode.kind,provenance:mode.provenance,witness:mode.localPoints,
      closedVertical:mode.kind==='straight'&&near(mode.ip,[0,0,24])&&near(mode.op,[0,0,-24])&&mode.inormal[2]===1&&mode.onormal[2]===-1},...node.visits];
    if(!stocks.some(s=>fitsStock(entities,s))){counters.stock++;continue;}
    const cells=new Set(entities.map(e=>cell(e.center_mm)));for(const e of entities)for(let z=24;z<e.center_mm[2];z+=48)cells.add(cell([e.center_mm[0],e.center_mm[1],z]));if(cells.size>16){counters.supportCount++;continue;}
    // Existing active supports need compatible load-bearing corner patches.
    if(entities.some(a=>a.center_mm[2]>24&&entities.some(b=>near(b.center_mm,add(a.center_mm,[0,0,-48]))&&!bearing(b,'top').passed))){counters.bearing++;continue;}
    const key=keyFor(entities,visits);if(seenNext.has(key)){counters.duplicate++;continue;}seenNext.add(key);
    const maxLayer=Math.max(...entities.map(e=>e.center_mm[2]))/48+.5,curves=visits.filter(v=>v.kind!=='straight'&&v.output).length,node2={entities,visits,key,maxLayer,curves};next.push(node2);
    if(maxLayer>=2&&curves>0&&visits.length>=3&&!seenRaw.has(key)){
     const bucket=depth+':'+maxLayer,n=bucketCount.get(bucket)??0;if(n>=config.maximumRawPerDepthLayer){counters.rawDropped++;continue;}bucketCount.set(bucket,n+1);seenRaw.add(key);raw.push({...node2,id:'reverse-'+key.slice(0,18)});
    }
   }
  }
  // Balance heights and channel families; do not let short2-layer prefixes consume the frontier.
  const buckets=new Map();for(const n of next){const k=n.maxLayer+':'+Math.min(n.curves,4)+':'+n.visits[0].kind;if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(n);}
  for(const xs of buckets.values())xs.sort((a,b)=>a.key.localeCompare(b.key));frontier=[];const groups=[...buckets.entries()].sort(([a],[b])=>a.localeCompare(b)).map(([,xs])=>xs);let i=0;
  while(frontier.length<config.beam&&groups.some(xs=>xs.length)){const xs=groups[i++%groups.length];if(xs.length)frontier.push(xs.shift());}
  counters.beamDropped+=next.length-frontier.length;levels.push({depth,proposals:next.length,retained:frontier.length,raw:raw.length});if(stopped)break;
 }
 return{config,modeCount:info.modes.length,modeAttempted:info.attempted,rollCoverage:info.rollCoverage,counters,levels,rawCandidates:raw,exhaustive:false,stoppedByExpansionBudget:stopped,
  scope:'Retrospective primitive restriction after48 pilot failures: full centred closed straight bores, registered quarter-arcs, original11 certified centre/top elbow only; excludes other open-grid/branch witnesses. Backward from actual upright groundMK top port. Whole48mm lattice,2..4layers, stock of at least one real kit, counted supports, bounded visits/beam/expansions. Compatible existing cubes may be reused via distinct channels. No claim of coverage of all possible block poses or routes.'};
}
let supportPoses;
export function qualifyReverseStatic(raw,kits,{maximumSupportAssignments=64,maximumSupportPops=512}={}){
 const entities=raw.entities,byId=new Map(entities.map(e=>[e.id,e])),first=raw.visits[0],port=worldPort(byId.get(first.id),first.input),release=add(port.position_mm,port.normal.map(x=>x*(port.normal[2]>.5?9:-12.8))),path=[release];
 for(const v of raw.visits.slice(0,-1))path.push(...v.witness.map(p=>pointWorld(byId.get(v.id),p)));
 const mk=byId.get('finish');path.push([mk.center_mm[0],mk.center_mm[1],mk.center_mm[2]+renderedCatalog().proof.basin.floorLocalY+8+.5]);
 const compact=p=>({passed:p.passed,continuousLowerBound_mm:p.continuousLowerBound_mm,samples:p.samples.length,groundClearance_mm:p.groundClearance_mm});
 const active=certifyLayoutPath(entities,path,{step:.2});if(!active.passed)return{passed:false,reason:'active-clearance',clearance:compact(active)};
 const missing=new Map();for(const e of entities)for(let z=24;z<e.center_mm[2];z+=48){const p=[e.center_mm[0],e.center_mm[1],z];if(!entities.some(e=>cell(e.center_mm)===cell(p)))missing.set(cell(p),p);}
 if(entities.length+missing.size>16)return{passed:false,reason:'support-total'};
 if(!supportPoses){supportPoses=[];for(const model of renderedCatalog().catalog.models)if(model.name!=='MK')for(const r of cubeRotations()){const e={model:model.name,r,quaternion_xyzw:quaternion(r)};if(bearing(e,'top').passed&&bearing(e,'bottom').passed)supportPoses.push(e);}supportPoses.sort((a,b)=>(a.model==='1'?-1:0)-(b.model==='1'?-1:0)||Number(a.model)-Number(b.model)||stable(a.r).localeCompare(stable(b.r)));}
 // Expanded-cube broad phase skips unnecessary per-pose distance checks.
 // Every accepted leaf still receives the original full raw-mesh union proof.
 function outsideExpandedCube(centre){
  const half=32.101;
  for(let j=1;j<path.length;j++){let lo=0,hi=1;const a=path[j-1],b=path[j];
   for(let k=0;k<3;k++){const d=b[k]-a[k],min=centre[k]-half,max=centre[k]+half;if(Math.abs(d)<1e-12){if(a[k]<min||a[k]>max){lo=2;break;}}else{const aa=(min-a[k])/d,bb=(max-a[k])/d;lo=Math.max(lo,Math.min(aa,bb));hi=Math.min(hi,Math.max(aa,bb));}}
   if(lo<=hi)return false;
  }return true;
 }
 const centres=[...missing.values()].sort((a,b)=>a[2]-b[2]||a[0]-b[0]||a[1]-b[1]),options=centres.map((p,i)=>{const xs=supportPoses.map(e=>({...e,id:'support-'+i,center_mm:p}));return outsideExpandedCube(p)?xs:xs.filter(e=>certifyLayoutPath([e],path,{step:.2}).passed);});
 if(options.some(xs=>!xs.length))return{passed:false,reason:'no-clear-bearing-support-pose'};
 let found=null,pops=0,assignments=0;
 for(const kit of kits.filter(k=>fitsStock(entities,kitStock(k)))){const remaining=kitStock(kit);for(const e of entities)remaining[e.model]--;const selected=[];
  function visit(i){if(found||pops++>=maximumSupportPops||assignments>=maximumSupportAssignments)return;if(i===centres.length){assignments++;const all=[...entities,...selected],proof=certifyLayoutPath(all,path,{step:.2});if(proof.passed)found={entities:all,clearance:compact(proof)};return;}for(const e of options[i]){if(!remaining[e.model])continue;remaining[e.model]--;selected.push(e);visit(i+1);selected.pop();remaining[e.model]++;if(found)return;}}
  visit(0);if(found||pops>=maximumSupportPops||assignments>=maximumSupportAssignments)break;
 }
 if(!found)return{passed:false,reason:pops>=maximumSupportPops||assignments>=maximumSupportAssignments?'support-budget':'support-stock',pops,assignments};
 const visits=raw.visits.map(v=>({...v})),firstId=visits[0].id;
 // The numerical runner uses the scheme start id, not a prescribed model/source id.
 const plan={id:raw.id,title:'MK反向搜索 · '+raw.maxLayer+'层 · '+visits.map(v=>found.entities.find(e=>e.id===v.id).model).join('→'),family:'reverse-monotone-descent',entities:found.entities,visits};
 const fits=kits.filter(k=>fitsStock(plan.entities,kitStock(k))).map(k=>({id:k.id,name:k.name})),joins=[];for(let i=1;i<visits.length;i++){const a=visits[i-1],b=visits[i],pa=worldPort(plan.entities.find(e=>e.id===a.id),a.output),pb=worldPort(plan.entities.find(e=>e.id===b.id),b.input);joins.push({gap_mm:Math.hypot(...sub(pa.position_mm,pb.position_mm)),opposed:near(pa.normal,pb.normal.map(x=>-x))});}assert(joins.every(j=>j.gap_mm<T&&j.opposed));
 return{passed:true,candidate:{id:raw.id,plan,scheme:planScheme(plan),observer:'batch',evidence:{staticQualified:true,fitsKits:fits,parts:plan.entities.length,activeLayers:raw.maxLayer,curvedVisits:raw.curves,reusedVisits:visits.length-new Set(visits.map(v=>v.id)).size,release_mm:release,joins,clearance:found.clearance,path_mm:path,sourceId:firstId,supportAssignments:assignments,supportPops:pops,trainingEligible:false}},pops,assignments};
}
