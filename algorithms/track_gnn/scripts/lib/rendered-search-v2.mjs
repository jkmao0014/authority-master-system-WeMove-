// Partial-state/action GNN search on certified rendered channels; no outcome lookup.
import assert from 'node:assert/strict';
import {sha,stable} from './platform-simulation.mjs';
import {renderedRegistry} from './rendered-catalog-v1.mjs';
import {posedNode} from './diverse-channel-registry.mjs';
import {supportLayout} from './platform-progressive-generation.mjs';
import {uniqueEntities,holeKey} from './multilevel-channel-reuse.mjs';
import {lengthDiverseCompletions} from './automatic-functional-count-v1.mjs';
import {renderedKitDeployment,renderedKitScorer} from './rendered-kit-deployment-v1.mjs';
export const MODELS=['1.glb',...Array.from({length:11},(_,i)=>(i+2)+'.glb'),'MK.glb'];
const DIRS=[[1,0],[0,1],[-1,0],[0,-1]],round=x=>JSON.parse(JSON.stringify(x,(k,v)=>typeof v==='number'?Math.round(v*1e8)/1e8:v));
export function validateRenderedInput(raw){
    const allowed=['geometryFamily','inventory','startModel','maxLayers','minimumLayers','budget','beamWidth','seed','cols','rows','lengthMode','structureMode','allowReuse','experimentalConsent'];
    assert(Object.keys(raw).every(k=>allowed.includes(k)),'Unknown rendered search parameter');assert.equal(raw.geometryFamily,'rendered');assert.equal(raw.lengthMode,'auto');
    for(const[k,a,b]of[['maxLayers',1,4],['budget',32,2048],['beamWidth',1,8],['seed',0,2147483647],['cols',6,18],['rows',6,18]])assert(Number.isInteger(raw[k])&&raw[k]>=a&&raw[k]<=b,k+' out of range');
    assert(raw.experimentalConsent===true&&raw.allowReuse===true&&raw.structureMode==='auto');
    assert(raw.inventory&&Object.keys(raw.inventory).every(m=>MODELS.includes(m)));
    const inventory=Object.fromEntries(MODELS.map(m=>[m,raw.inventory[m]??0]));assert(Object.values(inventory).every(n=>Number.isInteger(n)&&n>=0&&n<=100));
    assert.equal(inventory['MK.glb'],1);assert(['2.glb','4.glb'].includes(raw.startModel)&&inventory[raw.startModel]>0);
    const minimumLayers=raw.minimumLayers??1;assert(Number.isInteger(minimumLayers)&&minimumLayers>=1&&minimumLayers<=raw.maxLayers);
    return{...raw,inventory,minimumLayers,target:Math.min(100,Object.entries(inventory).reduce((n,[m,v])=>n+(m==='1.glb'?0:v),0))};
}
export function appendRendered(state,node,task){
    const old=uniqueEntities(state.nodes),existing=old.find(e=>e.instanceId===node.entity.instanceId),last=state.nodes.at(-1);
    if(existing&&stable(existing)!==stable(node.entity))return null;
    if(state.nodes.some(n=>holeKey(n)===holeKey(node))||state.nodes.filter(n=>n.entity.instanceId===node.entity.instanceId).length>=4)return null;
    const entities=existing?old:[...old,node.entity],layout=supportLayout(entities,task);if(!layout||state.nodes.length>=4*(task.target-1)+1)return null;
    if(last){if(last.mode.terminal||node.mode.inputTravelDir!==last.mode.outputDir||!last.output)return null;
        const d=DIRS[last.mode.outputDir];if(node.entity.col!==last.entity.col+d[0]||node.entity.row!==last.entity.row+d[1])return null;
        if(Math.hypot(...['x','y','z'].map(k=>last.output[k]-node.input[k]))>1e-5)return null;}
    if(node.mode.terminal){if(node.entity.layer!==0||entities.length>task.target)return null;}
    else if(entities.length>=task.target)return null;
    return{nodes:[...state.nodes,node],flights:[],operations:[...state.operations,{kind:existing?'reuse-existing-channel':'place-new-entity'}]};
}
export function expandRendered(state,task,registry){
    const last=state.nodes.at(-1);if(!last||last.mode.terminal)return[];
    const d=DIRS[last.mode.outputDir],col=last.entity.col+d[0],row=last.entity.row+d[1],entities=uniqueEntities(state.nodes),out=[];
    for(const mode of registry.modes){if(mode.inputTravelDir!==last.mode.outputDir||!(task.inventory[mode.modelName]>0))continue;
        const layer=Math.round(last.output.y-mode.geometryPorts.input.point.y);if(Math.abs(last.output.y-mode.geometryPorts.input.point.y-layer)>1e-5)continue;
        const existing=entities.find(e=>e.col===col&&e.row===row&&e.layer===layer);
        if(existing&&(existing.modelName!==mode.modelName||Math.abs(existing.rotation-mode.rotation)>1e-7))continue;
        const entity=existing??{instanceId:'e'+entities.length,modelName:mode.modelName,col,row,layer,rotation:mode.rotation};
        const child=appendRendered(state,posedNode(entity,mode),task);if(child)out.push(child);
    }
    return out;
}
function visit(n,index){return{index,instanceId:n.entity.instanceId,entityId:n.entity.instanceId,modelName:n.entity.modelName,input:n.input,output:n.output,
    inputDir:n.mode.inputTravelDir,outputDir:n.mode.outputDir??null,terminal:n.mode.terminal,inputPortId:n.mode.inputPortId,outputPortId:n.mode.outputPortId,
    physicalChannelId:holeKey(n),modeId:n.mode.id,baseLayer:n.entity.layer};}
function transition(){return{type:'measured-port-contact',requireAirborneThenReceiverContact:false,flightRegion:null};}
export function renderedWire(state,task,rt){
    const placed=uniqueEntities(state.nodes).map(e=>({id:e.instanceId,modelName:e.modelName,col:e.col,row:e.row,layer:e.layer,rotationQuarter:Math.round(e.rotation/(Math.PI/2))%4}));
    const layout=supportLayout(uniqueEntities(state.nodes),task);assert(layout);
    const supports=layout.supports.map(e=>({id:e.instanceId,modelName:e.modelName,col:e.col,row:e.row,layer:e.layer,rotationQuarter:0}));
    return round({task:{environmentHash:rt.environmentHash,workspace:task.workspace,inventory:task.inventory,targetFunctionalEntities:task.target,
        releasePosition:task.releasePosition,physics:physics(rt.profile)},placed,supports,
        visits:state.nodes.map((n,i)=>{const v=visit(n,i);return{entityId:v.entityId,modelName:v.modelName,input:v.input,output:v.output,inputDir:v.inputDir,outputDir:v.outputDir,terminal:v.terminal};}),
        transitions:state.nodes.slice(1).map(transition),remainingInventory:Object.fromEntries(MODELS.map(m=>[m,task.inventory[m]-(layout.counts[m]??0)])),remainingFunctionalEntities:task.target-placed.length});
}
function action(child){const n=child.nodes.at(-1),e=n.entity,v=visit(n,child.nodes.length-1);return round({kind:child.operations.at(-1).kind,
    entity:{id:e.instanceId,modelName:e.modelName,col:e.col,row:e.row,layer:e.layer,rotationQuarter:Math.round(e.rotation/(Math.PI/2))%4},
    visit:{entityId:e.instanceId,modelName:e.modelName,input:v.input,output:v.output,inputDir:v.inputDir,outputDir:v.outputDir,terminal:false},transition:transition()});}
function physics(profile){const b=profile.ball;return{cellSize:48,gravityCells:-9.81/.048,initialSpeedCells:b.initial_speed_mps/.048,friction:b.friction,restitution:b.restitution,
    radiusCells:b.radius_m/.048,mass:7800*4*Math.PI*b.radius_m**3/3,linearDamping:.005,angularDamping:.04,timeStep:1/240,maxTime:45,stallWait:.5,speedThreshold:.025,
    gateHorizontalTolerance:.25,gateHeightTolerance:.16,captureRadius:.3,captureHeightTolerance:.16};}
const walk=s=>sha(stable(s.nodes.map(n=>[n.entity,n.mode.id])));
export function materializeRendered(state,task,rt){
    const layout=supportLayout(uniqueEntities(state.nodes),task);assert(layout&&state.nodes.at(-1).mode.terminal);
    const end=state.nodes.at(-1),last=state.nodes.at(-2),mk=end.entity;
    const region={minX:Math.min(last.output.x,end.input.x,mk.col)-.3,maxX:Math.max(last.output.x,end.input.x,mk.col+1)+.3,
        minZ:Math.min(last.output.z,end.input.z,mk.row)-.3,maxZ:Math.max(last.output.z,end.input.z,mk.row+1)+.3,
        minY:mk.layer+rt.proof.basin.floorCellHeight+.008/.048-.16,maxY:Math.max(last.output.y,end.input.y)+.008/.048+.16};
    return{geometryFamily:'rendered',entities:layout.entities,visits:state.nodes.map(visit),transitions:state.nodes.slice(1).map((n,i)=>({fromIndex:i,toIndex:i+1,...transition(),flightRegion:n.mode.terminal?region:null})),
        inventory:task.inventory,workspace:task.workspace,physics:physics(rt.profile),initialPosition:task.releasePosition,
        basinEvidence:rt.proof.basin,basinRule:{captureRadiusCells:.3,captureHeightToleranceCells:.16,floorContactToleranceCells:.02,ballRadiusCells:.008/.048,cellSize:48},
        channelProofSHA256:rt.proof.proofSHA256};
}
export async function designRendered(raw,arm,rt,{signal,scoreFactory=renderedKitScorer}={}){
    assert(['stepwise-paired','stepwise-base'].includes(arm));const p=validateRenderedInput(raw),model=renderedKitDeployment(),registry=renderedRegistry(),jobs=[],skipped=[];
    if(model.directory){assert.equal(model.environmentHash,rt.environmentHash);assert(Object.values(p.inventory).reduce((a,b)=>a+b,0)===16&&p.inventory['1.glb']===1&&MODELS.every(m=>p.inventory[m]>=1),'新模型当前针对全型号16块套装（1号支撑仅1块）训练');}
    for(let layers=p.minimumLayers;layers<=p.maxLayers;layers++){
        const task={...p,workspace:{cols:p.cols,rows:p.rows,layers}},mode=registry.modes.find(m=>m.modelName===p.startModel&&m.entryLane==='top'&&m.inputTravelDir===0&&m.outputDir===0);
        assert(mode);const node=posedNode({instanceId:'e0',modelName:p.startModel,col:1,row:Math.floor(p.rows/2),layer:layers-1,rotation:mode.rotation},mode);
        const state=appendRendered({nodes:[],flights:[],operations:[]},node,task);if(!state){skipped.push({layers,reason:'库存或支撑不足'});continue;}
        // Endpoint-based release uses a ball center, not a channel floor reference.
        task.releasePosition={x:node.input.x+.008*1.6/.048,y:node.input.y+.008/.048,z:node.input.z};jobs.push({task,state});
    }
    assert(jobs.length,'允许层数的起点均无法满足套装库存和支撑');
    const scorer=await scoreFactory(signal),entries=[],trials=[],seen=new Set();
    try{for(let ji=0;ji<jobs.length;ji++){
        const{task}=jobs[ji],cap=Math.floor(p.budget/jobs.length)+(ji<p.budget%jobs.length?1:0),complete=new Map(),visited=new Set(),deferred=new Map(),trace=[];
        let frontier=[jobs[ji].state],pops=0,scored=0,dropped=0;
        while((frontier.length||deferred.size)&&pops<cap){if(signal?.aborted)throw Error('搜索已取消');
            if(!frontier.length){const xs=[...deferred.values()].sort((a,b)=>b.state.nodes.length-a.state.nodes.length||b.score-a.score||a.key.localeCompare(b.key)).slice(0,p.beamWidth);for(const x of xs)deferred.delete(x.key);frontier=xs.map(x=>x.state);}
            const parents=[];
            for(const state of frontier){if(pops>=cap)break;const key=walk(state);if(visited.has(key))continue;visited.add(key);pops++;
                const children=new Map(expandRendered(state,task,registry).map(s=>[walk(s),s])),actions=[];
                for(const[k,s]of children)if(s.nodes.at(-1).mode.terminal)complete.set(k,s);else actions.push({key:k,state:s,tie:sha(p.seed+k),action:action(s)});
                // Cover different available model types before repeating a model's poses.
                actions.sort((a,b)=>a.tie.localeCompare(b.tie));const buckets=new Map();for(const a of actions){const m=a.action.entity.modelName;if(!buckets.has(m))buckets.set(m,[]);buckets.get(m).push(a);}
                const kept=[];for(let i=0;kept.length<Math.min(24,actions.length);i++)for(const xs of buckets.values())if(xs[i]&&kept.length<24)kept.push(xs[i]);
                dropped+=actions.length-kept.length;parents.push({key,state,children:kept});
            }
            if(!parents.length)break;
            const request={parents:parents.map(parent=>({key:parent.key,state:renderedWire(parent.state,task,rt),actions:parent.children.map(({key,action,tie})=>({key,action,tie}))}))};
            const reply=await scorer.score(request);assert.equal(reply.scores.length,parents.length);
            const available=[];for(let i=0;i<parents.length;i++){const parent=parents[i];assert.equal(reply.scores[i].length,parent.children.length);
                const rows=parent.children.map((c,j)=>({...c,score:reply.scores[i][j]}));assert(rows.every(r=>Number.isFinite(r.score)));
                rows.sort((a,b)=>b.score-a.score||a.tie.localeCompare(b.tie));available.push(rows.filter(r=>!visited.has(r.key)));scored+=rows.length;}
            const selected=[];for(let rank=0;selected.length<p.beamWidth&&available.some(xs=>xs[rank]);rank++)for(const xs of available)if(xs[rank]&&selected.length<p.beamWidth&&!selected.some(x=>x.key===xs[rank].key))selected.push(xs[rank]);
            const active=new Set(selected.map(x=>x.key));for(const xs of available)for(const x of xs)if(!active.has(x.key)&&deferred.size<3072)deferred.set(x.key,x);
            for(const key of active)deferred.delete(key);frontier=selected.map(x=>x.state);trace.push({request,reply,selected:selected.map(x=>x.key),pops});
        }
        for(const[key,state]of lengthDiverseCompletions([...complete],p.seed).slice(0,4)){
            const s=materializeRendered(state,task,rt),fingerprint=sha(stable(s));if(seen.has(fingerprint))continue;seen.add(fingerprint);
            // Validate exact catalog definitions, port IDs, and platform readiness before admission.
            const context=rt.contextForCandidate(s);assert(rt.WTrack.simulationReady(context.scheme).ready);
            entries.push({candidateId:'rendered-web-'+fingerprint.slice(0,24),environmentHash:rt.environmentHash,static:s,
                prediction:{kind:'prefix-search',modelId:model.modelId,geometryFamily:'rendered',transferOnly:model.transferOnly,unknownModelTypes:model.unknownModelTypes,
                    policy:model.directory?'rendered-kit16-v1':'rendered-mesh-v1',lengthMode:'auto',functionalEntities:uniqueEntities(state.nodes).length,actualLayers:new Set(state.nodes.map(n=>n.entity.layer)).size}});
        }
        trials.push({layers:task.workspace.layers,budget:cap,counts:{pops,scored,completeFound:complete.size,actionCandidatesDropped:dropped},trace});
    }}finally{await scorer.close();}
    return{entries,trials,modelId:model.modelId,environmentHash:rt.environmentHash,diagnostics:{version:'rendered-stepwise-v2',geometryFamily:'rendered',
        budget:p.budget,expanded:trials.reduce((n,t)=>n+t.counts.pops,0),skipped,layerCounts:Object.fromEntries([1,2,3,4].map(n=>[n,entries.filter(e=>e.prediction.actualLayers===n).length])),
        physicsRuns:0,allRoutesEnumerated:false,transferOnly:model.transferOnly,weightsRetrained:!model.transferOnly,unknownModelTypes:model.unknownModelTypes,
        channelCoverage:'certified horizontal-face contact paths only; no new airborne transfers; unresolved channels stay disabled',
        note:model.directory?'按16块渲染版库存重训，12号有独立型号及库存特征；不含飞行，仍需物理比较。':'旧edited训练权重作渲染版迁移排序，12号使用UNK类别；尚未评估此分布上的排序性能。'}};
}
