import assert from 'node:assert/strict';
import {posedNode} from './diverse-channel-registry.mjs';
import {appendRendered,expandRendered,materializeRendered,renderedWire} from './rendered-search-v1.mjs';
import {physicalKey,familyKey,roleForFamily} from './rendered-v085-data-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

const round=x=>JSON.parse(JSON.stringify(x,(k,v)=>typeof v==='number'?Math.round(v*1e8)/1e8:v));
export function siblingAction(child){const n=child.nodes.at(-1),e=n.entity;return round({kind:child.operations.at(-1).kind,
 entity:{id:e.instanceId,modelName:e.modelName,col:e.col,row:e.row,layer:e.layer,rotationQuarter:Math.round(e.rotation/(Math.PI/2))%4},
 visit:{entityId:e.instanceId,modelName:e.modelName,input:n.input,output:n.output,inputDir:n.mode.inputTravelDir,outputDir:n.mode.outputDir,terminal:false},
 transition:{type:'measured-port-contact',requireAirborneThenReceiverContact:false,flightRegion:null}});}
export function reconstructSiblingParent(g,s,registry,rt){
 const task={target:15,inventory:s.inventory,workspace:s.workspace,releasePosition:s.initialPosition};let state={nodes:[],operations:[],flights:[]};
 for(const v of s.visits.slice(0,g.state.visits.length)){const e=s.entities.find(e=>e.instanceId===v.instanceId),m=registry.modes.find(m=>m.id===v.modeId);assert(e&&m);state=appendRendered(state,posedNode(e,m),task);assert(state);}
 assert.deepEqual(renderedWire(state,task,rt),g.state);return{task,state};
}
export function siblingRouteAllowed(s,blockedPrefixes,blockedFamilies){
 if(roleForFamily(familyKey({entities:s.entities,visits:s.visits.slice(0,Math.min(3,s.visits.length-1))}))!=='fit')return false;
 if(blockedFamilies.has(familyKey(s)))return false;
 for(let i=1;i<s.visits.length-1;i++)if(blockedPrefixes.has(familyKey({entities:s.entities,visits:s.visits.slice(0,i)})))return false;
 return true;
}

// Fit-only adaptation of known successful parent states. No model or new physics
// outcomes enter this bounded static completion search or its frozen selection.
export function generateSiblingRoutes(g,s,registry,rt,{seed=20261126,beamWidth=12,maxTail=3,maxActions=12,perAction=2,
 oldPhysical=new Set(),seenPhysical=new Set(),blockedPrefixes=new Set(),blockedFamilies=new Set()}={}){
 const{task,state}=reconstructSiblingParent(g,s,registry,rt),all=expandRendered(state,task,registry).filter(c=>!c.nodes.at(-1).mode.terminal),branches=[];
 let expanded=0,rejectedIsolation=0,duplicates=0;
 for(const child of all){const action=siblingAction(child),actionId=sha(stable({state:g.state,action})),pool=new Map();let frontier=[child];
  for(let depth=0;depth<=maxTail&&frontier.length;depth++){
   const next=[];for(const p of frontier){expanded++;for(const c of expandRendered(p,task,registry)){
    if(c.nodes.at(-1).mode.terminal){const full=materializeRendered(c,task,rt),key=physicalKey(full);if(oldPhysical.has(key)||seenPhysical.has(key)){duplicates++;continue;}
     if(!siblingRouteAllowed(full,blockedPrefixes,blockedFamilies)){rejectedIsolation++;continue;}
     const turns=c.nodes.slice(state.nodes.length).filter(n=>n.mode.inputTravelDir!==n.mode.outputDir).length;
     pool.set(key,{static:full,physicalKey:key,turns,hash:sha(seed+':'+key),bodies:full.entities.length});
    }else if(depth<maxTail){const n=c.nodes.at(-1),turns=c.nodes.slice(state.nodes.length).filter(n=>n.mode.inputTravelDir!==n.mode.outputDir).length;
     next.push({state:c,turns,key:sha(stable(c.nodes.map(n=>[n.entity,n.mode.id]))),bucket:[n.entity.modelName,n.mode.entryLane,n.mode.exitLane,n.mode.outputDir].join(':')});}
   }}
   const buckets=new Map();for(const x of next.sort((a,b)=>a.turns-b.turns||sha(seed+a.key).localeCompare(sha(seed+b.key)))){if(!buckets.has(x.bucket))buckets.set(x.bucket,[]);buckets.get(x.bucket).push(x.state);}
   frontier=[];for(let rank=0;frontier.length<Math.min(beamWidth,next.length)&&[...buckets.values()].some(a=>a[rank]);rank++)for(const a of buckets.values())if(a[rank]&&frontier.length<beamWidth)frontier.push(a[rank]);
  }
  if(pool.size)branches.push({action,actionId,bucket:child.nodes.at(-1).entity.modelName,choices:[...pool.values()].sort((a,b)=>a.turns-b.turns||a.hash.localeCompare(b.hash))});
 }
 // Different model types first, then further poses/channels. Two completions per
 // next action, preferring different body counts, do not count as two actions.
 const buckets=new Map();for(const b of branches.sort((a,b)=>sha(seed+a.actionId).localeCompare(sha(seed+b.actionId)))){if(!buckets.has(b.bucket))buckets.set(b.bucket,[]);buckets.get(b.bucket).push(b);}
 const chosen=[];for(let rank=0;chosen.length<Math.min(maxActions,branches.length);rank++)for(const a of buckets.values())if(a[rank]&&chosen.length<maxActions)chosen.push(a[rank]);
 const selected=[];for(const b of chosen){let lastBodies=null;for(let i=0;i<perAction;i++){
  const available=b.choices.filter(c=>!seenPhysical.has(c.physicalKey));if(!available.length)break;
  const c=available.find(c=>c.bodies!==lastBodies)??available[0];seenPhysical.add(c.physicalKey);lastBodies=c.bodies;
  selected.push({...c,parentStateId:g.stateId,prefixLength:g.state.visits.length,action:b.action,actionId:b.actionId});
 }}
 return{selected,counts:{legalNextActions:all.length,completableActions:branches.length,selectedActions:new Set(selected.map(c=>c.actionId)).size,expanded,rejectedIsolation,duplicates},allRoutesEnumerated:false};
}

export function positiveSiblingPairs(observations,margin=.02){let pairs=0;const a=observations.filter(o=>o.reward_s>0);for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++)if(Math.abs(a[i].reward_s-a[j].reward_s)>=margin)pairs++;return pairs;}
