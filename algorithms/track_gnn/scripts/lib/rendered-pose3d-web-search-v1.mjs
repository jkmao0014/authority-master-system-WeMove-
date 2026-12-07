// Starts and bearing prerequisites are derived solely from original mesh channels and current stock.
// No teacher layouts, training rows, physics outcomes or known complete routes are read here.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {forwardModes,appendForwardVariants,alignedModes} from './rendered-forward-pose3d-v3.mjs';
import {bearing,qualifyReverseStatic} from './rendered-reverse-descent-v3.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {I,worldPort,pointWorld,certifyLayoutPath,planScheme} from './rendered-two-layer-plans-v1.mjs';
import {finishCandidate as finishTop} from './rendered-pose3d-continuation-v2.mjs';
import {boundedSearch,nativeKey} from './rendered-pose3d-search-v2.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {PROJECT_ROOT as root,sha,stable} from './platform-simulation.mjs';
export const VERSION='rendered-pose3d-empty-scene-search-v1';
export const LIMITS=Object.freeze({rootModeAttemptsPerLayer:16,rootsPerLayer:4,rootSupportVariants:2,rootSupportPops:48,
 modesPerExpansion:12,bearingVariants:3,supportPops:48,candidatesPerSeed:2,candidatesPerLayer:4,maximumVisits:64,placedCompletionPops:24});
export function validatePose3dInput(raw){
 const allowed=['geometryFamily','inventory','startModel','maxLayers','minimumLayers','budget','beamWidth','seed','cols','rows','lengthMode','structureMode','allowReuse','experimentalConsent'];
 assert(Object.keys(raw).every(k=>allowed.includes(k)),'存在不支持的搜索参数');
 assert(raw.geometryFamily==='rendered'&&raw.lengthMode==='auto'&&raw.structureMode==='auto'&&raw.allowReuse===true&&raw.experimentalConsent===true,'请使用渲染版自动块数搜索');
 for(const[k,a,b]of[['maxLayers',1,4],['budget',32,2048],['beamWidth',1,8],['seed',0,2147483647],['cols',6,18],['rows',6,18]])assert(Number.isInteger(raw[k])&&raw[k]>=a&&raw[k]<=b,k+'超出范围');
 const names=[...Array.from({length:12},(_,i)=>String(i+1)),'MK'],inventory={};
 assert(raw.inventory&&Object.keys(raw.inventory).every(k=>names.some(m=>m+'.glb'===k)),'库存型号无效');
 for(const m of names){inventory[m]=raw.inventory[m+'.glb']??0;assert(Number.isInteger(inventory[m])&&inventory[m]>=0&&inventory[m]<=16,'库存数量无效');}
 assert.equal(Object.values(inventory).reduce((a,b)=>a+b,0),16,'当前三维模型要求16块套装');assert.equal(inventory['1'],1);assert.equal(inventory.MK,1);
 const startModel=raw.startModel??'auto';assert(startModel==='auto'||names.slice(1,-1).some(m=>m+'.glb'===startModel),'起点须为自动或2～12号');
 if(startModel!=='auto')assert(inventory[startModel.slice(0,-4)]>0,'起点库存不足');
 const minimumLayers=raw.minimumLayers??1;assert(Number.isInteger(minimumLayers)&&minimumLayers>=1&&minimumLayers<=raw.maxLayers);
 return{...raw,startModel,minimumLayers,nativeInventory:inventory};
}
let modes;
export function webForwardModes(){
 if(!modes){const file=resolve(root,'output/rendered-downward-finish/v2/97b98fd4-6f92-464c-b5bc-a7cdf5a987bf/plan.json');
  modes=forwardModes(JSON.parse(readFileSync(file)).candidate.evidence.newChannelProofs.riser11);}
 return modes;
}
const same=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<.00002;
function visit(e,m){return{id:e.id,input:m.input,output:m.output,kind:m.kind,provenance:m.provenance,witness:m.localPoints,
 closedVertical:m.kind==='straight'&&['2','3','4','5','6'].includes(m.model)&&same(m.ip,[0,0,24])&&same(m.op,[0,0,-24])&&m.inormal[2]===1&&m.onormal[2]===-1};}
export function portAlignedBearingRoot(empty,proposal,allModes){
 const source=proposal.entity,out=worldPort(source,proposal.visit.output);
 if(out.normal[2]!==-1||!same(out.position_mm,[source.center_mm[0],source.center_mm[1],source.center_mm[2]-24])||out.position_mm[2]<48-.00002)return null;
 const remaining={...empty.inventory};remaining[source.model]--;const entities=[source];
 for(let z=source.center_mm[2]-48;z>24;z-=48){
  const m=[...allModes].filter(m=>remaining[m.model]>0&&m.kind==='straight'&&['2','3','4','5','6'].includes(m.model)&&m.inormal[2]===1&&m.onormal[2]===-1&&same(m.ip,[0,0,24])&&same(m.op,[0,0,-24])&&bearing({model:m.model,r:m.r},'top').passed&&bearing({model:m.model,r:m.r},'bottom').passed)
   .sort((a,b)=>Number(a.model)-Number(b.model)||a.id.localeCompare(b.id))[0];
  if(!m)return null;entities.push({id:'initial-bearing-'+z,model:m.model,r:m.r,quaternion_xyzw:m.quaternion_xyzw,center_mm:[source.center_mm[0],source.center_mm[1],z]});remaining[m.model]--;
 }
 if(remaining.MK<1)return null;entities.push({id:'finish',model:'MK',r:I,quaternion_xyzw:[0,0,0,1],center_mm:[source.center_mm[0],source.center_mm[1],24]});
 const ip=worldPort(source,proposal.visit.input),path=[ip.position_mm.map((x,i)=>x+ip.normal[i]*(ip.normal[2]>.5?9:-12.8)),...proposal.visit.witness.map(p=>pointWorld(source,p))],proof=certifyLayoutPath(entities,path,{step:.2});
 if(!proof.passed||entities.length>16)return null;
 return{state:{...empty,entities,visits:[proposal.visit]},evidence:{source:'only first proposed source mode and current stock; bearing ports align down the support column',
  method:'registered-port-aligned-bearing-column',parts:entities.length,partialPathLowerBound_mm:proof.continuousLowerBound_mm}};
}
export function seedPortfolio(input,layers,allModes=webForwardModes(),limits=LIMITS){
 const p=validatePose3dInput(input),empty={inventory:p.nativeInventory,entities:[],visits:[]},
  center=[48*Math.floor(p.cols/2)+24,-48*Math.floor(p.rows/2)-24,48*layers-24];
 const unique=new Map();for(const m of allModes){if(!p.nativeInventory[m.model]||p.startModel!=='auto'&&m.model+'.glb'!==p.startModel)continue;
  // With monotone channels an output below the lowest ground MK entry cannot recover.
  if(center[2]+m.op[2]<48-.00002)continue;
  if(layers>1&&!bearing({model:m.model,r:m.r},'bottom').passed)continue;
  const k=stable([m.model,m.ip,m.op,m.inormal,m.onormal]),rank=(bearing({model:m.model,r:m.r},'bottom').passed?0:2)+(bearing({model:m.model,r:m.r},'top').passed?0:1);
  if(!unique.has(k)||rank<unique.get(k).rank||rank===unique.get(k).rank&&m.id<unique.get(k).m.id)unique.set(k,{m,rank});}
 // First cover distinct channel-direction families, then distinct models/poses. Never use learned labels here.
 const direction=m=>m.kind==='straight'&&same(m.ip,[0,0,24])&&same(m.op,[0,0,-24])&&m.inormal[2]===1&&m.onormal[2]===-1?'0:bore':m.onormal[2]===-1?'1:descent':m.kind==='straight'?'2:straight':'3:curve';
 const buckets=new Map();for(const {m}of [...unique.values()].sort((a,b)=>direction(a.m).localeCompare(direction(b.m))||sha(p.seed+':root:'+a.m.id).localeCompare(sha(p.seed+':root:'+b.m.id)))){
  const k=direction(m)+':'+m.model;if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(m);}
 const families=new Map();for(const[k,ms]of buckets){const family=k.split(':').slice(0,2).join(':');if(!families.has(family))families.set(family,[]);families.get(family).push(ms);}
 // Interleave direction families so vertical starting channels do not crowd out horizontal starts.
 let orderedModes=[];const familyLists=[...families.values()].map(gs=>{const out=[];for(let r=0;gs.some(xs=>xs[r]);r++)for(const xs of gs)if(xs[r])out.push(xs[r]);return out;});
 for(let r=0;familyLists.some(xs=>xs[r]);r++)for(const xs of familyLists)if(xs[r])orderedModes.push(xs[r]);
 const roots=[],seen=new Set(),attempts=[];
 for(const m of orderedModes.slice(0,limits.rootModeAttemptsPerLayer)){
  const entity={id:'start',model:m.model,center_mm:center,r:m.r,quaternion_xyzw:m.quaternion_xyzw},proposal={modeId:m.id,entity,visit:visit(entity,m),alreadyPlaced:false};
  const column=portAlignedBearingRoot(empty,proposal,allModes),variants=[...(column?[column]:[]),...appendForwardVariants(empty,proposal,allModes,{maximumVariants:limits.rootSupportVariants,maximumSupportPops:limits.rootSupportPops})];
  attempts.push({modeId:m.id,model:m.model,input:m.input,output:m.output,legalVariants:variants.length});
  // Prefer a bearing layout whose already placed channels can receive this first output.
  // This is a current-port check, not a known suffix or a physical-outcome lookup.
  const continuationCount=s=>{const last=s.visits.at(-1),op=worldPort(s.entities.find(e=>e.id===last.id),last.output),mk=s.entities.find(e=>e.id==='finish');
   return(mk&&same(op.position_mm,worldPort(mk,'z+:1').position_mm)&&op.normal[2]===-1?100:0)+alignedModes(s,allModes).filter(x=>x.alreadyPlaced).length;};
  variants.sort((a,b)=>Number(b.evidence.method==='registered-port-aligned-bearing-column')-Number(a.evidence.method==='registered-port-aligned-bearing-column')||continuationCount(b.state)-continuationCount(a.state));
  for(const x of variants.slice(0,1)){const k=nativeKey(x.state);if(seen.has(k))continue;seen.add(k);roots.push({key:k,state:x.state,evidence:x.evidence,modeId:m.id});}
  if(roots.length>=limits.rootsPerLayer)break;
 }
 return{layers,roots,attempts,availableRootModes:unique.size,modeAttemptLimit:limits.rootModeAttemptsPerLayer,rootLimit:limits.rootsPerLayer,
  source:'empty scene + original catalog channels + actual inventory and bearing checks; no supplied layout or teacher suffix',exhaustive:false};
}
export function finishWebCandidate(state,kit,{cols=18,rows=18,maxLayers=4}={}){
 const last=state.visits.at(-1);if(!last?.output)return null;const out=worldPort(state.entities.find(e=>e.id===last.id),last.output);
 if(out.normal[2]===-1)return finishTop(state,kit);
 const catalog=renderedCatalog(),mkModel=catalog.modelMap.get('rendered/MK'),channels=catalog.proof.models.find(m=>m.modelId==='rendered/MK').channels;
 for(const ch of channels){const port=mkModel.ports.find(p=>p.id===ch.inputPortId);if(!same(port.normal,out.normal.map(x=>-x)))continue;
  const center=out.position_mm.map((x,i)=>x-port.position_m[i]*1000);
  if(Math.abs(center[2]-24)>.00002||center.some(x=>Math.abs((x-24)/48-Math.round((x-24)/48))>1e-6)||center[0]<24||center[0]>cols*48-24||center[1]>-24||center[1]<-rows*48+24)continue;
  const old=state.entities.find(e=>same(e.center_mm,center));if(old&&(old.model!=='MK'||old.id!=='finish'||stable(old.r)!==stable(I)))continue;
  if(!old&&state.entities.some(e=>e.model==='MK'))continue;
  const mk=old??{id:'finish',model:'MK',center_mm:center,r:I,quaternion_xyzw:[0,0,0,1]},entities=old?state.entities:[...state.entities,mk],visits=[...state.visits,{id:'finish',input:port.id,output:null}],
   raw={id:'web3d-'+sha(stable({entities,visits})).slice(0,20),entities,visits,maxLayer:Math.max(...entities.map(e=>(e.center_mm[2]+24)/48)),curves:visits.filter(v=>v.output&&v.kind!=='straight').length};
  if(raw.maxLayer>maxLayers)continue;
  // Side-entry MK uses its registered bent terminal witness, not a diagonal shortcut
  // from the last channel exit straight to the basin floor.
  const inventory=Object.fromEntries(kit.data.items.map(i=>[i.definition.model_id.replace('rendered/',''),i.quantity])),used={};
  for(const e of entities)used[e.model]=(used[e.model]??0)+1;
  if(entities.length>16||Object.entries(used).some(([m,n])=>n>(inventory[m]??0)))continue;
  let supported=true;for(const e of entities)if(e.center_mm[2]>24){const below=entities.find(b=>same(b.center_mm,[e.center_mm[0],e.center_mm[1],e.center_mm[2]-48]));if(!below||!bearing(e,'bottom').passed||!bearing(below,'top').passed)supported=false;}
  if(!supported)continue;
  const first=state.visits[0],start=worldPort(entities.find(e=>e.id===first.id),first.input),path=[start.position_mm.map((x,i)=>x+start.normal[i]*(start.normal[2]>.5?9:-12.8))];
  for(const v of state.visits){const e=entities.find(e=>e.id===v.id);path.push(...v.witness.map(p=>pointWorld(e,p)));}
  path.push(...ch.path.points.map(p=>pointWorld(mk,p)));const proof=certifyLayoutPath(entities,path,{step:.2});if(!proof.passed)continue;
  const plan={id:raw.id,title:'三维GNN侧口终点候选',family:'catalog-forward-with-side-MK',entities,visits};
  return{id:raw.id,plan,scheme:planScheme(plan),observer:'batch',evidence:{staticQualified:true,activeLayers:raw.maxLayer,parts:entities.length,
   release_mm:path[0],path_mm:path,terminalWitness:'unchanged original catalog MK '+port.id,
   clearance:{passed:true,continuousLowerBound_mm:proof.continuousLowerBound_mm,samples:proof.samples.length,groundClearance_mm:proof.groundClearance_mm},trainingEligible:false}};
 }
 return null;
}
export function nativeKit(input){const p=validatePose3dInput(input),{modelMap}=renderedCatalog();return{id:'stock-'+sha(stable(p.nativeInventory)).slice(0,20),name:'当前16块库存',data:{schema_version:'block-kit@1',capacity:16,items:Object.entries(p.nativeInventory).filter(([,n])=>n>0).map(([m,n])=>({definition:{kind:'catalog',model_id:'rendered/'+m,model_sha256:modelMap.get('rendered/'+m).sha256},quantity:n}))}};}
export function finishViaPlacedChannels(start,kit,modes,area,{maximumPops=LIMITS.placedCompletionPops}={}){
 const queue=[start],seen=new Set();let pops=0;
 while(queue.length&&pops<maximumPops){const state=queue.shift(),key=stable(state.visits.map(v=>[v.id,v.input,v.output]));if(seen.has(key))continue;seen.add(key);pops++;
  const candidate=finishWebCandidate(state,kit,area);if(candidate)return{candidate,pops};
  if(state.visits.length>=LIMITS.maximumVisits-1)continue;
  for(const x of alignedModes(state,modes).filter(x=>x.alreadyPlaced).sort((a,b)=>a.modeId.localeCompare(b.modeId)))queue.push({...state,visits:[...state.visits,x.visit]});
 }
 return{candidate:null,pops};
}
export function candidateStock(candidate){
 const plan=candidate.plan,used={};for(const e of plan.entities)used[e.model]=(used[e.model]??0)+1;
 const ids=new Set(plan.entities.map(e=>e.id)),active=new Set(plan.visits.map(v=>v.id));assert.equal(ids.size,plan.entities.length);
 return{totalEntities:ids.size,functionalEntities:active.size,supportEntities:ids.size-active.size,routeVisits:plan.visits.length,
  actualLayers:new Set(plan.entities.map(e=>e.center_mm[2])).size,routeLayers:new Set(plan.visits.map(v=>plan.entities.find(e=>e.id===v.id).center_mm[2])).size,
  used,unused:16-ids.size};
}
export async function searchPose3dWeb(raw,{score,progress=()=>{}}){
 const p=validatePose3dInput(raw),allModes=webForwardModes(),kit=nativeKit(raw),seeds=[],trials=[];
 for(let layer=p.minimumLayers;layer<=p.maxLayers;layer++){const portfolio=seedPortfolio(raw,layer,allModes);trials.push({...portfolio,roots:portfolio.roots.map(({state,...r})=>({...r,bodies:state.entities.length,models:state.entities.map(e=>e.model)}))});
  for(const [index,s]of portfolio.roots.entries())seeds.push({...s,index,layers:layer});progress({phase:'initial-layouts',layers:layer,roots:portfolio.roots.length});}
 const candidates=new Map(),searches=[];
 let remainingBudget=p.budget;
 for(const [index,s]of seeds.entries()){
  const budget={expansions:Math.floor(remainingBudget/(seeds.length-index)),beam:p.beamWidth,...LIMITS,candidateLimit:LIMITS.candidatesPerSeed},
   area={cols:p.cols,rows:p.rows,maxLayers:s.layers};let placedCompletionPops=0;
  const dependencies={
    align:(state,ms)=>alignedModes(state,ms).filter(x=>x.entity.center_mm[0]>=24&&x.entity.center_mm[0]<=p.cols*48-24&&x.entity.center_mm[1]<=-24&&x.entity.center_mm[1]>=-p.rows*48+24&&x.entity.center_mm[2]<=48*s.layers-24),
    finish:(state,k)=>{const result=finishViaPlacedChannels(state,k,allModes,area);placedCompletionPops+=result.pops;return result.candidate;}};
  const start=performance.now(),result=await boundedSearch(s.state,kit,allModes,{arm:'gnn',score,budget,dependencies});
  remainingBudget-=result.counts.expanded;
  searches.push({layers:s.layers,rootIndex:s.index,rootKey:s.key,elapsed_s:(performance.now()-start)/1000,placedCompletionPops,...result});
  for(const c of result.candidates)if(!candidates.has(c.key))candidates.set(c.key,{...c,layers:s.layers,...candidateStock(c.candidate)});
  progress({phase:'search-root',layers:s.layers,root:s.index,candidates:result.candidates.length,expanded:result.counts.expanded});
 }
 const entries=[],retention=[];
 for(let layer=p.minimumLayers;layer<=p.maxLayers;layer++){
  const rows=[...candidates.values()].filter(c=>c.layers===layer).sort((a,b)=>b.prediction.score-a.prediction.score||a.key.localeCompare(b.key)),chosen=[];
  // Retain score-best plus a body-count-diverse coverage portfolio; measured time still decides the best.
  if(rows.length){chosen.push(rows[0]);const largest=[...rows].sort((a,b)=>b.totalEntities-a.totalEntities||b.prediction.score-a.prediction.score||a.key.localeCompare(b.key))[0];if(largest.key!==rows[0].key)chosen.push(largest);}
  for(const distinct of [true,false])for(const c of rows){if(chosen.length>=LIMITS.candidatesPerLayer)break;if(chosen.some(x=>x.key===c.key)||distinct&&chosen.some(x=>x.totalEntities===c.totalEntities))continue;chosen.push(c);}
  entries.push(...chosen);retention.push({layers:layer,found:rows.length,retained:chosen.map(c=>c.key)});
 }
 return{version:VERSION,entries,searches,trials,retention,diagnostics:{version:VERSION,fromEmptyScene:true,teacherSeedsUsed:false,trainingExamplesUsedForPlanning:false,budget:p.budget,
  expanded:searches.reduce((n,s)=>n+s.counts.expanded,0),rootLayouts:seeds.length,rootSearches:searches.length,
  layerCounts:Object.fromEntries([1,2,3,4].map(l=>[l,entries.filter(e=>e.layers===l).length])),
  limits:LIMITS,placedCompletionPops:searches.reduce((n,s)=>n+s.placedCompletionPops,0),allRoutesEnumerated:false,physicsRuns:0,stockTotal:16,oneSolidSupportInStock:true,functionalBodiesMayBear:true,
  qualification:'Finite catalog-mode/root/bearing/beam/expansion/retention portfolios. Root layouts are static enumeration; subsequent placement actions are selected by the full3D GNN. A separately counted bounded closure walk may visit existing bearing channels and join MK, without placing new nonterminal bodies. Supports are actual stock. No guarantee of all16 usage, successful physics, all layers found, or global optimum.'}};
}
