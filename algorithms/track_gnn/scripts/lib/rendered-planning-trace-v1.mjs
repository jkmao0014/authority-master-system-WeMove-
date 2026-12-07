// Reconstruct the saved search tree, including every completed but discarded route.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {posedNode} from './diverse-channel-registry.mjs';
import {validateRenderedInput,appendRendered,expandRendered,renderedWire,materializeRendered} from './rendered-search-v1.mjs';
import {selectScoredCompletions} from './rendered-search-v3.mjs';
export const pathKey=s=>sha(stable(s.nodes.map(n=>[n.entity,n.mode.id])));
export function rebuildSearchPool(saved,rt,registry){
 assert.equal(saved.trials.length,1);const p=validateRenderedInput(saved.task.input),layers=saved.trials[0].layers,task={...p,workspace:{cols:p.cols,rows:p.rows,layers}},mode=registry.modes.find(m=>m.modelName===p.startModel&&m.entryLane==='top'&&m.inputTravelDir===0&&m.outputDir===0),node=posedNode({instanceId:'e0',modelName:p.startModel,col:1,row:Math.floor(p.rows/2),layer:layers-1,rotation:mode.rotation},mode),root=appendRendered({nodes:[],flights:[],operations:[]},node,task);assert(root);
 task.releasePosition={x:node.input.x+.008*1.6/.048,y:node.input.y+.008/.048,z:node.input.z};const states=new Map([[pathKey(root),root]]),complete=new Map(),events=new Map(),expanded=new Set(),scores=new Map(),selectedEver=new Set();
 for(const [round,frame]of saved.trials[0].trace.entries()){
  for(const [i,parent]of frame.request.parents.entries()){const state=states.get(parent.key);assert(state);assert(!expanded.has(parent.key));expanded.add(parent.key);assert.deepEqual(renderedWire(state,task,rt),parent.state);const children=new Map(expandRendered(state,task,registry).map(s=>[pathKey(s),s]));
   for(const [k,s]of children){states.set(k,s);if(s.nodes.at(-1).mode.terminal)complete.set(k,{state:s,score:scores.get(parent.key)??null,parentKey:parent.key,scoreSource:scores.has(parent.key)?'last-nonterminal-action-value-proxy':'root-no-action-score'});}
   assert.equal(parent.actions.length,[...children.values()].filter(s=>!s.nodes.at(-1).mode.terminal).length);
   const ranked=parent.actions.map((a,j)=>({...a,score:frame.reply.scores[i][j]})).sort((a,b)=>b.score-a.score||a.tie.localeCompare(b.tie));
   for(const [rank,a]of ranked.entries()){assert(children.has(a.key));scores.set(a.key,a.score);events.set(a.key,{parentKey:parent.key,round,score:a.score,rank:rank+1,legalActions:ranked.length,selectedNow:frame.selected.includes(a.key)});}
  }for(const k of frame.selected)selectedEver.add(k);
 }
 assert.equal(expanded.size,saved.trials[0].counts.pops);assert.equal(complete.size,saved.trials[0].counts.completeFound);const retained=selectScoredCompletions(complete,p.seed);
 assert.deepEqual([...complete].map(([key,c])=>({key,score:c.score,scoreSource:c.scoreSource,parentKey:c.parentKey,bodies:new Set(c.state.nodes.map(n=>n.entity.instanceId)).size,selected:retained.some(([k])=>k===key)})),saved.trials[0].retention);
 assert.deepEqual(retained.map(([,c])=>materializeRendered(c.state,task,rt)),saved.entries.map(e=>e.static));return{task,states,complete,events,expanded,selectedEver,retained};
}
export function routePrefixes(s,registry){let state={nodes:[],operations:[],flights:[]};const task={target:15,inventory:s.inventory,workspace:s.workspace,releasePosition:s.initialPosition},keys=[];
 for(const v of s.visits){const e=s.entities.find(e=>e.instanceId===v.instanceId),m=registry.modes.find(m=>m.id===v.modeId);state=appendRendered(state,posedNode(e,m),task);assert(state);keys.push(pathKey(state));}return keys;
}
export function locateKnownRoute(keys,pool){const full=keys.at(-1);if(pool.complete.has(full))return{stage:pool.retained.some(([k])=>k===full)?'retained':'completion-filter',completeKey:full,score:pool.complete.get(full).score};
 for(let i=0;i<keys.length-1;i++)if(!pool.expanded.has(keys[i])){const event=pool.events.get(keys[i]);assert(event,'Legal route child never scored');return{stage:pool.selectedEver.has(keys[i])?'selected-budget-ended':'deferred-not-expanded',lostPrefixVisits:i+1,completeKey:full,childKey:keys[i],...event};}
 assert.fail('Expanded terminal parent without completed route');
}
