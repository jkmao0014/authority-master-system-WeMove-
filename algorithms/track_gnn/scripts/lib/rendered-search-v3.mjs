// Experimental policy revision. Frozen geometry helpers and existing scoring
// features are reused; no physical labels or model-specific rewards in search.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {renderedRegistry} from './rendered-catalog-v1.mjs';
import {posedNode} from './diverse-channel-registry.mjs';
import {validateRenderedInput,appendRendered,expandRendered,renderedWire,materializeRendered} from './rendered-search-v1.mjs';
import {siblingAction} from './rendered-v085-sibling-v1.mjs';
import {lengthDiverseCompletions} from './automatic-functional-count-v1.mjs';
const walk=s=>sha(stable(s.nodes.map(n=>[n.entity,n.mode.id])));

export function selectScoredCompletions(complete,seed,limit=4){
 assert(Number.isInteger(limit)&&limit>0);if(!complete.size)return[];
 const legacy=lengthDiverseCompletions([...complete].map(([k,c])=>[k,c.state]),seed),baseline=legacy[0][0],selected=[baseline],lengths=new Set([complete.get(baseline).state.nodes.reduce((s,n)=>s.add(n.entity.instanceId),new Set()).size]);
 const bodies=c=>new Set(c.state.nodes.map(n=>n.entity.instanceId)).size;
 const sorted=[...complete].filter(([k,c])=>k!==baseline&&Number.isFinite(c.score)).sort(([ka,a],[kb,b])=>b.score-a.score||sha(seed+':completion:'+ka).localeCompare(sha(seed+':completion:'+kb)));
 for(const distinct of [true,false])for(const[k,c]of sorted){if(selected.length>=limit)break;if(selected.includes(k)||distinct&&lengths.has(bodies(c)))continue;selected.push(k);lengths.add(bodies(c));}
 for(const[k]of legacy){if(selected.length>=limit)break;if(!selected.includes(k))selected.push(k);}
 return selected.map(k=>[k,complete.get(k)]);
}

export async function designRenderedCoverage(raw,rt,{scoreFactory,modelId,actionPolicy='all',retentionPolicy='scored-length',signal}={}){
 assert(typeof scoreFactory==='function'&&typeof modelId==='string');assert(['all','legacy24'].includes(actionPolicy));assert(['scored-length','length-hash'].includes(retentionPolicy));
 const p=validateRenderedInput(raw),registry=renderedRegistry(),jobs=[],skipped=[];
 for(let layers=p.minimumLayers;layers<=p.maxLayers;layers++){
  const task={...p,workspace:{cols:p.cols,rows:p.rows,layers}},mode=registry.modes.find(m=>m.modelName===p.startModel&&m.entryLane==='top'&&m.inputTravelDir===0&&m.outputDir===0),
   node=posedNode({instanceId:'e0',modelName:p.startModel,col:1,row:Math.floor(p.rows/2),layer:layers-1,rotation:mode.rotation},mode),state=appendRendered({nodes:[],flights:[],operations:[]},node,task);
  if(!state){skipped.push({layers,reason:'库存或支撑不足'});continue;}
  task.releasePosition={x:node.input.x+.008*1.6/.048,y:node.input.y+.008/.048,z:node.input.z};jobs.push({task,state});
 }
 assert(jobs.length);const scorer=await scoreFactory(signal),entries=[],trials=[],seen=new Set();
 try{for(let ji=0;ji<jobs.length;ji++){
  const{task}=jobs[ji],cap=Math.floor(p.budget/jobs.length)+(ji<p.budget%jobs.length?1:0),complete=new Map(),visited=new Set(),deferred=new Map(),trace=[],scores=new Map();
  let frontier=[jobs[ji].state],pops=0,scored=0,dropped=0,generated=0,scoreSeconds=0,deferredRejected=0;
  while((frontier.length||deferred.size)&&pops<cap){if(signal?.aborted)throw Error('搜索已取消');
   if(!frontier.length){const xs=[...deferred.values()].sort((a,b)=>b.state.nodes.length-a.state.nodes.length||b.score-a.score||a.key.localeCompare(b.key)).slice(0,p.beamWidth);for(const x of xs)deferred.delete(x.key);frontier=xs.map(x=>x.state);}
   const parents=[];
   for(const state of frontier){if(pops>=cap)break;const key=walk(state);if(visited.has(key))continue;visited.add(key);pops++;
    const children=new Map(expandRendered(state,task,registry).map(s=>[walk(s),s])),actions=[];
    for(const[k,s]of children)if(s.nodes.at(-1).mode.terminal)complete.set(k,{state:s,score:scores.get(key)??null,parentKey:key,scoreSource:scores.has(key)?'last-nonterminal-action-value-proxy':'root-no-action-score'});else actions.push({key:k,state:s,tie:sha(p.seed+k),action:siblingAction(s)});
    generated+=actions.length;actions.sort((a,b)=>a.tie.localeCompare(b.tie));let kept=actions;
    if(actionPolicy==='legacy24'){const buckets=new Map();for(const a of actions){const m=a.action.entity.modelName;if(!buckets.has(m))buckets.set(m,[]);buckets.get(m).push(a);}kept=[];for(let i=0;kept.length<Math.min(24,actions.length);i++)for(const xs of buckets.values())if(xs[i]&&kept.length<24)kept.push(xs[i]);}
    dropped+=actions.length-kept.length;parents.push({key,state,children:kept});
   }
   if(!parents.length)break;const request={parents:parents.map(parent=>({key:parent.key,state:renderedWire(parent.state,task,rt),actions:parent.children.map(({key,action,tie})=>({key,action,tie}))}))};
   const reply=await scorer.score(request);assert.equal(reply.scores.length,parents.length);scoreSeconds+=reply.scoreSeconds??0;const available=[];
   for(let i=0;i<parents.length;i++){const parent=parents[i];assert.equal(reply.scores[i].length,parent.children.length);const rows=parent.children.map((c,j)=>({...c,score:reply.scores[i][j]}));assert(rows.every(r=>Number.isFinite(r.score)));
    for(const row of rows)scores.set(row.key,row.score);rows.sort((a,b)=>b.score-a.score||a.tie.localeCompare(b.tie));available.push(rows.filter(r=>!visited.has(r.key)));scored+=rows.length;}
   const selected=[];for(let rank=0;selected.length<p.beamWidth&&available.some(xs=>xs[rank]);rank++)for(const xs of available)if(xs[rank]&&selected.length<p.beamWidth&&!selected.some(x=>x.key===xs[rank].key))selected.push(xs[rank]);
   const active=new Set(selected.map(x=>x.key));for(const xs of available)for(const x of xs)if(!active.has(x.key)){if(deferred.size<3072)deferred.set(x.key,x);else if(!deferred.has(x.key))deferredRejected++;}
   for(const k of active)deferred.delete(k);frontier=selected.map(x=>x.state);trace.push({request,reply,selected:selected.map(x=>x.key),pops});
  }
  const selected=retentionPolicy==='length-hash'?lengthDiverseCompletions([...complete].map(([k,c])=>[k,c.state]),p.seed).slice(0,4).map(([k])=>[k,complete.get(k)]):selectScoredCompletions(complete,p.seed);
  const retention=[...complete].map(([key,c])=>({key,score:c.score,scoreSource:c.scoreSource,parentKey:c.parentKey,bodies:new Set(c.state.nodes.map(n=>n.entity.instanceId)).size,selected:selected.some(([k])=>k===key)}));
  for(const[key,c]of selected){const s=materializeRendered(c.state,task,rt),fingerprint=sha(stable(s));if(seen.has(fingerprint))continue;seen.add(fingerprint);const context=rt.contextForCandidate(s);assert(rt.WTrack.simulationReady(context.scheme).ready);
   entries.push({candidateId:'rendered-web-'+fingerprint.slice(0,24),environmentHash:rt.environmentHash,static:s,prediction:{kind:'prefix-search',modelId,selectionPolicy:retentionPolicy,valueProxy:c.score,valueProxyKind:c.scoreSource,notCalibratedProbability:true}});}
  trials.push({layers:task.workspace.layers,budget:cap,counts:{pops,scored,completeFound:complete.size,actionCandidatesDropped:dropped,generated,scoreSeconds,deferredCandidatesDropped:deferredRejected},trace,retention});
 }}finally{await scorer.close();}
 return{entries,trials,modelId,environmentHash:rt.environmentHash,diagnostics:{version:'rendered-search-coverage-v1',actionPolicy,retentionPolicy,budget:p.budget,expanded:trials.reduce((n,t)=>n+t.counts.pops,0),skipped,physicsRuns:0,allRoutesEnumerated:false,
  qualification:'All currently legal actions can be scored; beam/expansion/deferred-pool/retention budgets still limit route coverage. Completed-track proxy is last nonterminal action value, not a trained complete-route score.'}};
}
