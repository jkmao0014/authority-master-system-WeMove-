// Online adapter over the SAME registered channels, visit rules and return-loop
// search used by the training candidate generator. No historical routes/labels read.
import {VERSION as ROW_VERSION,validateDesignInput,sha} from './physical-gnn-design.mjs';
import {existingChannelRegistry,posedNode,absoluteWalkKey} from './diverse-channel-registry.mjs';
import {entitiesOf,appendVisit,searchVisitRoutes,searchReuseUpper,VERSION as SHARED_VERSION} from './coverage-enhanced-generation.mjs';
import {materializeWalk,physicalSignatures,stockAndSupport} from './diverse-static-generation.mjs';
import {stable} from './relative-dataset-lineage.mjs';
export const GENERATOR_VERSION='interactive-shared-coverage-v2';
export const FAMILIES=['auto','direct-drop','reuse-7','reuse-8','reuse-7-MK'];
const need=(v,m)=>{if(!v)throw Error(m);},dirs=[[1,0],[0,1],[-1,0],[0,-1]];
export function validateSynchronizedInput(raw){
    need(raw&&typeof raw==='object'&&!Array.isArray(raw),'请输入库存与搜索参数');
    const {structureMode='auto',allowReuse=true,maxLayers,...base}=raw;
    need(FAMILIES.includes(structureMode)&&typeof allowReuse==='boolean','结构范围或实体复用选项非法');
    const unified=maxLayers!==undefined;
    if(unified){need(Number.isInteger(maxLayers)&&[1,2].includes(maxLayers),'当前最高允许层数只能为1或2');
        need(!Object.hasOwn(base,'twoLayer'),'最高允许层数与旧固定层数不能同时传入');}
    // Retain legacy fixed-layer requests for saved callers; new requests specify
    // a maximum, never a requirement to descend or to fill all permitted layers.
    const p=validateDesignInput(unified?{...base,twoLayer:false}:base);
    const canUseTwo=unified?maxLayers===2:p.twoLayer;
    if(structureMode!=='auto'){
        need(canUseTwo,'指定下降结构需要至少允许两层');
        need(p.inventory['11.glb']>0&&p.inventory['4.glb']>=(p.startModel==='4.glb'?2:1),'指定下降结构缺少11号或4号库存');
    }
    if(structureMode.startsWith('reuse-')){
        need(allowReuse,'所选结构需要允许实体多通道复用');need(p.startModel==='4.glb','当前已登记复用配方从4.glb上通道起步');
        need(p.inventory[structureMode==='reuse-8'?'8.glb':'7.glb']>0,'缺少复用结构所需的7.glb或8.glb');
    }
    if(unified){delete p.twoLayer;return{...p,maxLayers,structureMode,allowReuse};}
    return{...p,structureMode,allowReuse};
}
function makeJobs(p){
    const lengths=p.lengthMode==='exact'?[p.target]:[p.target,6,...Array.from({length:p.target-6},(_,i)=>p.target-1-i)].filter((n,i,a)=>a.indexOf(n)===i);
    const unified=p.maxLayers!==undefined,canUseTwo=unified?p.maxLayers===2:p.twoLayer;
    const families=p.structureMode!=='auto'?[p.structureMode]:[
        ...(unified||!canUseTwo?['contact']:[]),
        ...(canUseTwo?['direct-drop',...(p.allowReuse&&p.startModel==='4.glb'?['reuse-7','reuse-8','reuse-7-MK']:[])]:[])];
    const jobs=[],skipped=[];
    for(const target of lengths)for(const family of families){
        if(family!=='contact'&&(p.inventory['11.glb']<1||p.inventory['4.glb']<(p.startModel==='4.glb'?2:1))){
            skipped.push({family,target,reason:'missing-drop-or-receiver-stock'});continue;}
        if(family.startsWith('reuse-')){
            const sourceModel=family==='reuse-8'?'8.glb':'7.glb';
            if(!p.inventory[sourceModel]){skipped.push({family,target,reason:'missing-source-stock'});continue;}
            const counts=family==='reuse-7-MK'?[target-1]:Array.from({length:8},(_,i)=>8+i*2).filter(n=>n<=target-2&&n<=20);
            const valid=counts.filter(n=>n>=8&&n<=20&&n%2===0);
            if(!valid.length)skipped.push({family,target,reason:'no-upper-length-in-current-registered-return-recipe'});
            for(const upperCount of valid)jobs.push({family,target,upperCount,sourceModel});
        }else jobs.push({family,target});
    }
    // Give every family its first attempt before trying further upper lengths.
    const first=[],rest=[],seen=new Set();for(const job of jobs){const key=job.family;if(seen.has(key))rest.push(job);else{seen.add(key);first.push(job);}}
    return{jobs:[...first,...rest],skipped};
}
function makeTask(p,job,budget){
    const reuse=job.family.startsWith('reuse-'),inventory={...p.inventory,'1.glb':24};
    // The shared training recipe admits one drop; this is a search cap, not a
    // mutation of the user's stock. Materialized graphs retain the real inventory.
    if(job.family!=='contact')inventory['11.glb']=1;
    return{kind:reuse?'registered-reuse':job.family==='contact'?'contact':'registered-drop',target:job.target,
        inventory,workspace:{cols:p.cols,rows:p.rows,layers:2},
        start:reuse?{modelName:'4.glb',col:Math.floor(p.cols/2),row:Math.floor(p.rows/2)-1,layer:1,direction:3,rotation:-Math.PI/2}
            :{modelName:p.startModel,col:1,row:1,layer:job.family==='contact'?0:1,direction:0},
        profile:job.family,sourceModel:job.sourceModel,upperCount:job.upperCount,seed:p.seed,budget,beamWidth:p.beamWidth,
        maximumReturned:12,upperReturned:3,tailReturned:4,allowReuse:p.allowReuse,
        allowedDropIndices:Array.from({length:Math.max(0,job.target-3)},(_,i)=>i+1),
        taskId:'interactive-task-'+sha(stable(p)).slice(0,16)};
}
export function generateSynchronizedCandidates(raw,args,{signal}={}){
    const p=validateSynchronizedInput(raw),registry=existingChannelRegistry(args),plan=makeJobs(p),groups=new Map(),seen=new Set(),searches=[],rejections=[];
    let expanded=0;
    const check=()=>{if(signal?.aborted)throw Error('搜索已取消');};
    const add=(state,task,job,terminalFlight=false)=>{
        check();
        const functional=entitiesOf(state.nodes);
        need(functional.length===job.target&&state.nodes.length<=32,'完整路线的实体数或访问数与目标不符');
        need(stockAndSupport(functional,{...task,inventory:{...p.inventory,'1.glb':24}}),'完整路线违反库存、边界、支撑或重叠约束');
        try{
            const entry=materializeWalk(state.nodes,args,{inventory:{...p.inventory,'1.glb':24},workspace:task.workspace,taskId:task.taskId,
                transferIndex:state.transferIndex,lowerLanding:job.family==='reuse-7'||job.family==='reuse-8',terminalFlight,
                recipe:{kind:GENERATOR_VERSION,sharedGeneratorVersion:SHARED_VERSION,...job,seed:p.seed,budget:p.budget,beamWidth:p.beamWidth,
                    searchStockCaps:task.inventory,operations:state.operations??[],start:task.start}});
            const physicalKey=physicalSignatures(entry).physicalContextSHA256;
            if(seen.has(physicalKey))return;seen.add(physicalKey);
            const id='interactive-'+sha(stable({input:p,walk:absoluteWalkKey(state.nodes),terminalFlight})).slice(0,24);
            Object.assign(entry.candidate,{version:ROW_VERSION,candidateId:id,taskId:task.taskId,taskFamilyId:'interactive-unassigned',routeFamilyId:id,
                routeLineageId:id,structuralRootId:id,poolId:'interactive-not-dataset',ancestry:null});
            for(const k of ['candidateId','taskId','taskFamilyId','routeFamilyId','routeLineageId','structuralRootId','poolId','ancestry'])entry.row[k]=entry.candidate[k];
            entry.row.provenance={...entry.row.provenance,candidateSHA256:sha(stable(entry.candidate)),generatorVersion:GENERATOR_VERSION,sharedGeneratorVersion:SHARED_VERSION};
            entry.generationContext={version:GENERATOR_VERSION,sharedGeneratorVersion:SHARED_VERSION,...job,recipe:entry.candidate.recipe};
            if(!groups.has(job.family))groups.set(job.family,[]);groups.get(job.family).push(entry);
        }catch(error){
            if(!/^(P51-geometry:initial-release-pending|P51-observer:|illegal-port-connection)/.test(error.message))throw error;
            rejections.push({...job,reason:error.message});
        }
    };
    const record=(phase,job,r)=>{expanded+=r.diagnostics.expanded;searches.push({phase,...job,...r.diagnostics});return r;};
    const active=[...new Set(plan.jobs.map(j=>j.family))],weights=Object.fromEntries(active.map(f=>[f,f==='direct-drop'?2:1])),weightSum=Object.values(weights).reduce((a,b)=>a+b,0);
    const attemptedFamilies=new Set();
    for(const job of plan.jobs){
        check();if(expanded>=p.budget)break;
        if([...groups.values()].reduce((n,g)=>n+g.length,0)>=64)break;
        const pending=active.filter(f=>f!==job.family&&!attemptedFamilies.has(f));
        const reservation=f=>{const main=f==='contact'||f==='direct-drop';return Math.max(1,Math.floor(Math.min(main?1800:600,p.budget*(main ? .36 : .12))));};
        // Unified mode reserves a first attempt for each feasible family instead
        // of separately spending a whole budget for every layer count.
        const quota=p.maxLayers!==undefined?Math.max(1,p.budget-expanded-pending.reduce((n,f)=>n+reservation(f),0)):
            Math.max(1,Math.floor(p.budget*(weights[job.family]??1)/weightSum));
        attemptedFamilies.add(job.family);
        const allowance=Math.min(p.budget-expanded,quota),task=makeTask(p,job,allowance),startExpanded=expanded;
        if(!job.family.startsWith('reuse-')){
            const r=record('complete-search',job,searchVisitRoutes(task,registry,{signal}));for(const state of r.states)add(state,task,job);
        }else{
            // The shared upper-only helper's admission reserves receiver+MK. For
            // terminal flight reserve one extra prefix ceiling, then enforce the
            // actual requested entity count in add(); no extra entity is placed.
            const upperTask={...task,target:job.family==='reuse-7-MK'?job.target+1:job.target,
                budget:job.family==='reuse-7-MK'?allowance:Math.max(1,Math.floor(allowance*.7))};
            const upper=record('upper-with-reuse',job,searchReuseUpper(upperTask,registry));
            for(const prefix of upper.states){
                check();const a=prefix.nodes.at(-1),d=a.mode.outputDir,terminal=job.family==='reuse-7-MK';
                const mode=registry.modes.find(m=>m.modelName===(terminal?'MK.glb':'4.glb')&&m.inputTravelDir===d&&(terminal?m.terminal:m.entryLane==='top'&&m.outputDir===d));
                need(mode,'共享注册表缺少已登记接收通道');
                const e={instanceId:'e'+entitiesOf(prefix.nodes).length,modelName:mode.modelName,col:a.entity.col+dirs[d][0],row:a.entity.row+dirs[d][1],layer:0,rotation:mode.rotation};
                if(entitiesOf(prefix.nodes).some(x=>x.col===e.col&&x.row===e.row))continue;
                const node=posedNode(e,mode);
                if(terminal){add({...prefix,nodes:[...prefix.nodes,node]},task,job,true);continue;}
                const receiver=appendVisit(prefix,node,task,{flight:true});if(!receiver.state)continue;
                const remaining=Math.min(p.budget-expanded,allowance-(expanded-startExpanded));if(remaining<=0)break;
                const tail=record('ground-tail',job,searchVisitRoutes({...task,budget:remaining,maximumReturned:task.tailReturned},registry,{initialState:receiver.state,signal}));
                for(const state of tail.states)add(state,task,job);
            }
        }
    }
    // Family round-robin quotas prevent direct-drop completions from hiding every
    // reused-entity candidate. GNN still orders the returned complete routes later.
    const entries=[];for(let i=0;entries.length<64&&[...groups.values()].some(g=>g.length>i);i++)for(const g of groups.values())if(g[i]&&entries.length<64)entries.push(g[i]);
    const familyCounts=Object.fromEntries([...groups].map(([k,g])=>[k,entries.filter(e=>g.includes(e)).length]));
    const layerCounts={};for(const e of entries){const n=new Set(e.row.static.entities.filter(x=>x.modelName!=='1.glb').map(x=>x.layer)).size;layerCounts[n]=(layerCounts[n]??0)+1;}
    return{input:p,entries,diagnostics:{generatorVersion:GENERATOR_VERSION,sharedGeneratorVersion:SHARED_VERSION,registrySHA256:registry.SHA256,
        expanded,budget:p.budget,acceptedCandidates:entries.length,geometricCompletions:entries.length,familyCounts,layerCounts,searches,rejections,
        layerPolicy:p.maxLayers===2?'unified-one-and-two':p.maxLayers===1||p.twoLayer===false?'single-only':'legacy-two-only',
        startingHeightPolicy:p.maxLayers===2?'design-selects-ground-or-upper-release-with-frozen-initial-speed':'fixed-by-layer-recipe',
        skippedFamilies:plan.skipped,unattemptedJobs:Math.max(0,plan.jobs.length-new Set(searches.map(s=>stable([s.family,s.target,s.upperCount??null]))).size),
        budgetExhausted:expanded>=p.budget,maximumReturned:64,returnLimitHit:entries.length>=64,
        proposalPolicy:'shared-training-visit-rules; bounded family-stratified geometric search; not GNN prefix search',
        exhaustive:false,maximumVisits:32,entityVisitsSeparated:true,noRouteIsNotProofOfInfeasibility:true,
        trainingRuns:0,physicalTrials:0,testOpened:false}};
}
