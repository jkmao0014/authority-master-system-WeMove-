import { supportedChannelModes,validateChannelWalk } from './PhysicalChannelPlanning.js';
import { measuredFourLowerModes,measuredPortConnection } from './MeasuredPhysicalChannels.js';
import { nonuniformChannelModes,buildNonuniformPhysicalGraph,NONUNIFORM_ASSET_HASHES } from './NonuniformPhysicalChannels.js';
import { DIRS,stableStringify } from './Math.js';
import { sha256Hex } from './FreeDurationDataset.js';
import { crossedChannelExit } from './PhysicalChannelPlanning.js';

export const CLOSED_REUSE_VERSION='closed-physical-reuse-search-p6-v1';
export const CLOSED_REUSE_OBJECTIVE='ordered-entity-reuse-then-passive-MK-p6-v1';
const SEEDS=[['9.glb',0,0],['10.glb',0,0],['4.glb',0,0],['7.glb',3,0]];
const hash=x=>sha256Hex(stableStringify(x));
export function validateClosedReuseTask(task){
    if(task.version!=='physical-closed-reuse-task-p6-v1')throw Error('invalid-closed-reuse-version');
    if(![task.workspace?.cols,task.workspace?.rows,task.workspace?.layers].every(n=>Number.isInteger(n)&&n>=2&&n<=30))throw Error('invalid-workspace');
    if(task.workspace.cols<5||task.workspace.rows<5)throw Error('workspace-does-not-contain-fixed-start');
    for(const key of ['maxFunctionalEntities','maxVisits','geometryBudgetPerSeed','candidateLimitPerSeed','maxPhysicalCandidates'])
        if(!Number.isInteger(task[key])||task[key]<1)throw Error('invalid-search-limit');
    if(task.maxFunctionalEntities>12||task.maxVisits>16||task.geometryBudgetPerSeed>20000||task.candidateLimitPerSeed>12||task.maxPhysicalCandidates>48)throw Error('search-domain-too-large');
    if(!task.inventory||!Object.values(task.inventory).every(n=>Number.isInteger(n)&&n>=0))throw Error('invalid-inventory');
    if(Object.keys(task.inventory).some(n=>!['1.glb','2.glb','3.glb','4.glb','5.glb','6.glb','7.glb','8.glb','9.glb','10.glb','11.glb','MK.glb'].includes(n)))throw Error('unsupported-inventory-model');
    if(task.physics||task.friction!=null||task.initialSpeedCells!=null)throw Error('physics-is-frozen');return true;
}
const cell=e=>`${e.col},${e.row},${e.layer}`;
function placedNode(entity,mode){
    const world=p=>({x:entity.col+.5+p.x,y:entity.layer+p.y,z:entity.row+.5+p.z});
    const key=p=>[p.x,p.y,p.z].map(x=>Number(x.toFixed(8))).join(',');
    return{channelId:`${entity.instanceId}@${mode.id}`,physicalChannelId:`${entity.instanceId}:${[key(mode.geometryPorts.input.point),key(mode.geometryPorts.output.point)].sort().join('|')}`,
        instanceId:entity.instanceId,modelName:entity.modelName,modeId:mode.id,mode,placement:{...entity,mode,modeId:mode.id},
        input:world(mode.geometryPorts.input.point),output:world(mode.geometryPorts.output.point),terminal:false};
}
export function closedReuseModePool(task,evidence){
    validateClosedReuseTask(task);const pool=[];
    for(const modelName of Object.keys(task.inventory).filter(n=>task.inventory[n]>0&&!['1.glb','MK.glb'].includes(n)).sort())for(const rotation of [0,Math.PI/2,Math.PI,-Math.PI/2]){
        const modes=supportedChannelModes({modelName,rotation}).filter(m=>!NONUNIFORM_ASSET_HASHES[modelName]||m.entryLane!=='middle');
        if(NONUNIFORM_ASSET_HASHES[modelName]){
            if(!evidence.curveEvidence?.[modelName])throw Error('missing-nonuniform-evidence');modes.push(...nonuniformChannelModes(rotation,evidence.curveEvidence[modelName]));
        }
        if(modelName==='4.glb')modes.push(...measuredFourLowerModes(rotation,evidence.fourEvidence));
        for(const mode of modes)if(mode.geometryPorts?.input&&mode.geometryPorts?.output)pool.push({modelName,rotation,mode});
    }return pool;
}
function assemble(task,entities,walk,evidence,seedIndex){
    const current=walk.at(-1),d=DIRS[current.mode.outputDir];
    const end={instanceId:'end',modelName:'MK.glb',col:current.placement.col+d.x,row:current.placement.row+d.z,layer:0,
        rotation:[0,-Math.PI/2,Math.PI,Math.PI/2][current.mode.outputDir]};
    if(end.col<0||end.row<0||end.col>=task.workspace.cols||end.row>=task.workspace.rows
        ||entities.some(e=>e.col===end.col&&e.row===end.row))return null;
    const all=[...entities,end,...entities.map(e=>({instanceId:`support-${e.instanceId}`,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0}))];
    if(entities.length>(task.inventory['1.glb']||0)||!task.inventory['MK.glb'])return null;
    const graph=buildNonuniformPhysicalGraph({entities:all,inventory:task.inventory,workspace:task.workspace},evidence);
    const ids=walk.map(n=>n.channelId),audit=validateChannelWalk(graph,ids,{requireMK:false});
    if(!audit.reusedEntities.includes('shared'))throw Error('missing-reuse-in-assembled-route');
    const terminal=graph.nodes.find(n=>n.instanceId==='end'&&n.mode.inputTravelDir===current.mode.outputDir);
    if(!terminal||current.output.y<=terminal.input.y)return null;
    const proposedFlight={from:ids.at(-1),to:terminal.channelId,type:'passive-flight-candidate',geometryStatus:'requires-rapier',hardConstraintPassed:null};
    const taskFamilyId=`p6-family-${hash({workspace:task.workspace,inventory:task.inventory}).slice(0,16)}`;
    return{version:CLOSED_REUSE_VERSION,candidateId:`p6-${hash({entities:all,walk:ids,proposedFlight,geometryVersion:graph.geometryVersion}).slice(0,20)}`,
        taskId:`${taskFamilyId}-bounded-reuse`,taskFamilyId,routeLineageId:'p6-shared-top-to-shared-independent-lower',seedIndex,
        task:structuredClone(task),graph,walk:ids,endChannelId:terminal.channelId,proposedFlight,
        functionalEntityCount:entities.length+1,plannedVisitCount:ids.length+1,gnnInvoked:false,formalTrainingEligible:false};
}
export function generateClosedReuseCandidates(task,evidence){
    const pool=closedReuseModePool(task,evidence),seeds=SEEDS;
    const candidates=[],diagnostics=[],allIds=new Set();
    for(let seedIndex=0;seedIndex<seeds.length;seedIndex++){
        const [modelName,input,output]=seeds[seedIndex],startMode=pool.find(m=>m.modelName===modelName&&m.mode.entryLane==='top'&&m.mode.inputTravelDir===input&&m.mode.outputDir===output);
        if(!task.inventory[modelName]){diagnostics.push({seedIndex,modelName,expanded:0,found:0,hardRejected:0,budgetReached:false,reason:'start-model-inventory-zero'});continue;}
        if(!startMode)throw Error('missing-start-mode');
        const shared={instanceId:'shared',modelName,col:4,row:4,layer:1,rotation:startMode.rotation};
        const goals=pool.filter(m=>m.modelName===modelName&&m.rotation===shared.rotation&&m.mode.entryLane!=='top').map(m=>placedNode(shared,m.mode));
        let expanded=0,found=0,hardRejected=0;const before=candidates.length;
        const dfs=(entities,walk,used,usage,hasDrop,goalReused)=>{
            if(expanded>=task.geometryBudgetPerSeed||found>=task.candidateLimitPerSeed)return;
            expanded++;const last=walk.at(-1),d=DIRS[last.mode.outputDir];
            if(goalReused){
                const candidate=assemble(task,entities,walk,evidence,seedIndex);
                if(candidate){
                    if(!allIds.has(candidate.candidateId)){allIds.add(candidate.candidateId);found++;candidates.push(candidate);}
                    return;
                }
            }
            if(walk.length>=task.maxVisits)return;
            const position={col:last.placement.col+d.x,row:last.placement.row+d.z,layer:1};
            if(position.col<0||position.row<0||position.col>=task.workspace.cols||position.row>=task.workspace.rows){hardRejected++;return;}
            const existing=entities.find(e=>cell(e)===cell(position));
            const options=[];
            for(const option of pool){
                if(existing&&(existing.modelName!==option.modelName||existing.rotation!==option.rotation))continue;
                if(!existing&&entities.length+1>=task.maxFunctionalEntities)continue;
                if(!existing&&(usage[option.modelName]||0)>=(task.inventory[option.modelName]||0))continue;
                if(!hasDrop&&walk.length>=2&&option.mode.ability!=='drop')continue;
                const entity=existing||{instanceId:`part-${entities.length}`,modelName:option.modelName,...position,rotation:option.rotation};
                const n=placedNode(entity,option.mode);
                if(used.has(n.physicalChannelId))continue;
                if(!measuredPortConnection(last,n).ok){hardRejected++;continue;}
                const distanceToGoal=Math.min(...goals.map(g=>Math.abs(position.col+DIRS[n.mode.outputDir].x-shared.col)
                    +Math.abs(position.row+DIRS[n.mode.outputDir].z-shared.row)+Math.abs(n.output.y-g.input.y)*4));
                // Transparent development prior from P5: favor the direction/model
                // combinations whose paired local probes passed. This is not GNN.
                const order=n.mode.traversal==='descending'?['8.glb','10.glb','7.glb','9.glb']:['7.glb','9.glb','8.glb','10.glb'];
                const physicalPrior=n.mode.traversal?Math.max(0,order.indexOf(n.modelName))*.05:0;
                options.push({entity,n,isNew:!existing,priority:distanceToGoal+physicalPrior+(n.mode.ability==='drop'&&!hasDrop?-5:0)});
            }
            options.sort((a,b)=>a.priority-b.priority||a.n.modeId.localeCompare(b.n.modeId));
            for(const option of options){
                if(expanded>=task.geometryBudgetPerSeed||found>=task.candidateLimitPerSeed)break;
                const {n,entity,isNew}=option,nextEntities=isNew?[...entities,entity]:entities,nextWalk=[...walk,n];
                const nextUsed=new Set(used);nextUsed.add(n.physicalChannelId);
                dfs(nextEntities,nextWalk,nextUsed,isNew?{...usage,[entity.modelName]:(usage[entity.modelName]||0)+1}:usage,hasDrop||n.mode.ability==='drop',
                    goalReused||entity.instanceId==='shared'&&n.mode.entryLane!=='top');
            }
        };
        const first=placedNode(shared,startMode.mode);dfs([shared],[first],new Set([first.physicalChannelId]),{[shared.modelName]:1},false,false);
        diagnostics.push({seedIndex,modelName,expanded,found:candidates.length-before,hardRejected,budgetReached:expanded>=task.geometryBudgetPerSeed,candidateCapReached:found>=task.candidateLimitPerSeed});
    }
    // Interleave seed groups; the physical cap never silently favors only one seed.
    const selected=[];for(let i=0;i<task.candidateLimitPerSeed;i++)for(let seed=0;seed<seeds.length;seed++){
        const c=candidates.filter(c=>c.seedIndex===seed)[i];if(c&&selected.length<task.maxPhysicalCandidates)selected.push(c);
    }
    return{version:CLOSED_REUSE_VERSION,task,diagnostics,candidates:selected,allGeometricCandidateCount:candidates.length,
        heuristic:'geometry-distance-plus-fixed-P5-direction-prior-not-GNN',exhaustive:false,physicalCandidateLimit:task.maxPhysicalCandidates,gnnInvoked:false,formalTrainingEligible:false};
}
export function validateClosedReuseCandidate(candidate,evidence){
    validateClosedReuseTask(candidate.task);
    const functional=candidate.graph.entities.filter(e=>!['1.glb','MK.glb'].includes(e.modelName));
    const graph=buildNonuniformPhysicalGraph({entities:candidate.graph.entities,inventory:candidate.task.inventory,workspace:candidate.task.workspace},evidence);
    const walk=candidate.walk.map(id=>graph.nodes.find(n=>n.channelId===id));
    if(walk.some(n=>!n)||functional.length+1>candidate.task.maxFunctionalEntities)throw Error('invalid-closed-reuse-route');
    const seed=SEEDS[candidate.seedIndex],first=walk[0];
    if(!Number.isInteger(candidate.seedIndex)||!seed||first?.instanceId!=='shared'||first.mode.entryLane!=='top'||first.modelName!==seed[0]
        ||first.mode.inputTravelDir!==seed[1]||first.mode.outputDir!==seed[2]||first.placement.col!==4||first.placement.row!==4||first.placement.layer!==1)throw Error('closed-reuse-seed-mismatch');
    const expected=assemble(candidate.task,functional,walk,evidence,candidate.seedIndex);
    const canonical=x=>stableStringify(JSON.parse(JSON.stringify(x)));
    if(!expected||canonical(expected)!==canonical(candidate))throw Error('closed-reuse-fingerprint-mismatch');return true;
}

export function closedReuseEnvelope(p,n,c){return Math.abs(p.x-n.placement.col-.5)<=.7&&Math.abs(p.z-n.placement.row-.5)<=.7
    &&p.y>=Math.min(n.input.y,n.output?.y??n.input.y)+c.radiusCells-.2&&p.y<=Math.max(n.input.y,n.output?.y??n.input.y)+c.radiusCells+.25;}
export function initialClosedReuseState(candidate){
    const n=candidate.graph.nodes.find(n=>n.channelId===candidate.walk[0]);
    return{phase:'contact',index:0,visits:[{sequenceIndex:0,channelId:n.channelId,instanceId:n.instanceId,entryStep:0,contactStep:null,exitStep:null}],
        completedPhysicalReuse:false,released:false,airborneObserved:false,airborneSamples:0,landed:false,mkContact:false,captured:false};
}
export function closedReuseScope(p,state,candidate,c){
    const node=id=>candidate.graph.nodes.find(n=>n.channelId===id);
    if(state.phase==='contact')return closedReuseEnvelope(p,node(candidate.walk[state.index]),c);
    const end=node(candidate.endChannelId),release=node(candidate.walk.at(-1)).output;
    return p.x>=Math.min(release.x,end.input.x,end.placement.col)-.3&&p.x<=Math.max(release.x,end.input.x,end.placement.col+1)+.3
        &&p.z>=Math.min(release.z,end.input.z,end.placement.row)-.3&&p.z<=Math.max(release.z,end.input.z,end.placement.row+1)+.3
        &&p.y>=end.input.y+c.radiusCells-c.captureHeightTolerance&&p.y<=release.y+c.radiusCells+c.gateHeightTolerance;
}
export function advanceClosedReuseState(state,prior,p,contacts,step,candidate,c){
    const node=id=>candidate.graph.nodes.find(n=>n.channelId===id);
    if(state.phase==='contact'){
        const current=node(candidate.walk[state.index]),visit=state.visits[state.index];
        if(visit.contactStep===null&&contacts.includes(current.instanceId)&&closedReuseEnvelope(p,current,c))visit.contactStep=step;
        if(visit.contactStep!==null&&crossedChannelExit(prior,p,current,c)){
            visit.exitStep=step;
            const completed=state.visits.filter(v=>v.instanceId==='shared'&&v.exitStep!==null&&v.contactStep!==null);
            state.completedPhysicalReuse=completed.length===2&&new Set(completed.map(v=>node(v.channelId).physicalChannelId)).size===2;
            if(state.index<candidate.walk.length-1){
                state.index++;const next=node(candidate.walk[state.index]);state.visits.push({sequenceIndex:state.index,channelId:next.channelId,instanceId:next.instanceId,entryStep:step,
                    contactStep:contacts.includes(next.instanceId)&&closedReuseEnvelope(p,next,c)?step:null,exitStep:null});
            }else{state.phase='flight';state.released=true;}
        }
    }
    const end=node(candidate.endChannelId);
    if(state.phase==='flight'){
        if(!contacts.length){state.airborneObserved=true;state.airborneSamples++;}
        if(state.airborneObserved&&contacts.includes(end.instanceId)&&closedReuseEnvelope(p,end,c)
            &&Math.abs(p.y-end.input.y-c.radiusCells)<=c.captureHeightTolerance){
            state.phase='capture';state.landed=true;state.mkContact=true;
            state.visits.push({sequenceIndex:state.visits.length,channelId:end.channelId,instanceId:end.instanceId,entryStep:step,contactStep:step,exitStep:null});
        }
    }
    if(state.phase==='capture'&&state.completedPhysicalReuse&&contacts.includes(end.instanceId)
        &&Math.hypot(p.x-end.placement.col-.5,p.z-end.placement.row-.5)<=c.captureRadius
        &&Math.abs(p.y-end.input.y-c.radiusCells)<=c.captureHeightTolerance)state.captured=true;
    return state;
}
