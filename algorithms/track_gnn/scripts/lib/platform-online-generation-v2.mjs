// Bounded online 1..4-layer adapter. Historical generators and training data stay frozen.
import {generateSynchronizedCandidates,validateSynchronizedInput} from './synchronized-web-generation.mjs';
import {existingChannelRegistry,posedNode} from './diverse-channel-registry.mjs';
import {appendReuseVisit,initialReuseState} from './multilevel-channel-reuse.mjs';
import {materializeProgressive,progressiveFeatures} from './platform-progressive-generation.mjs';
import {physicalSignatures} from './diverse-static-generation.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const VERSION='platform-online-four-layer-v2';
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],need=(v,m)=>{if(!v)throw Error(m);};
export function validateOnlineInput(raw){
    need(raw&&typeof raw==='object'&&!Array.isArray(raw),'请输入库存与搜索参数');
    const {minimumLayers=1,maxLayers,...base}=raw;
    if(maxLayers===undefined){need(minimumLayers===1,'最低层数需要同时指定最高层数');return validateSynchronizedInput(base);}
    need(Number.isInteger(maxLayers)&&maxLayers>=1&&maxLayers<=4,'最高层数必须为1～4的整数');
    need(Number.isInteger(minimumLayers)&&minimumLayers>=1&&minimumLayers<=maxLayers,'最低层数必须为1～最高层数的整数');
    const p=validateSynchronizedInput({...base,maxLayers:Math.min(maxLayers,2)});
    if(maxLayers>2){need(p.structureMode==='auto','三四层在线设计使用自动结构模式');need(p.lengthMode==='exact','三四层当前按指定功能块数生成');}
    if(minimumLayers>=3){
        const d=minimumLayers-1;
        need(p.inventory['11.glb']>=d,`${minimumLayers}层至少需要${d}块11.glb下降块`);
        need(p.inventory['4.glb']>=d+(p.startModel==='4.glb'?1:0),`${minimumLayers}层缺少4.glb接收块或起始块`);
        need(p.target>=3*d+2,`${minimumLayers}层至少需要${3*d+2}个功能块（含MK）`);
    }
    return {...p,maxLayers,minimumLayers};
}
function schedules(target,count){
    const out=[];
    function visit(xs,next){if(xs.length===count){out.push(xs);return;}
        const left=count-xs.length-1;
        for(let i=next;i<=target-3-left*3;i++)visit([...xs,i],i+3);}
    visit([],2);return out;
}
function* programs(task){
    const ss=schedules(task.target,task.descents).sort((a,b)=>sha(task.seed+stable(a)).localeCompare(sha(task.seed+stable(b))));
    function* stream(turnCount){for(const drops of ss){
        const allowed=Array.from({length:task.target-3},(_,i)=>i+2).filter(i=>!drops.includes(i)&&!drops.includes(i-1));
        function* turns(){
            if(turnCount===0)yield [];
            if(turnCount===1)for(const index of allowed)for(const delta of [1,3])yield [{index,delta}];
            if(turnCount===2)for(const a of allowed)for(const b of allowed)if(b-a>=3)for(const x of [1,3])for(const y of [1,3])yield [{index:a,delta:x},{index:b,delta:y}];
        }
        for(const ts of turns())for(let variant=0;variant<4;variant++)yield {drops,turns:ts,variant};
    }}
    const streams=[0,1,2].map(n=>stream(n));let active=true;
    while(active){active=false;for(const it of streams){const next=it.next();if(!next.done){active=true;yield next.value;}}}
}
function build(task,registry,program,charge){
    const drops=new Set(program.drops),turns=new Map(program.turns.map(t=>[t.index,t.delta]));
    const nodes=[],counts={};let direction=(task.seed+program.variant)%4;
    for(let i=0;i<task.target;i++){
        if(!charge())return {rejection:'expansion-budget'};
        const previous=nodes.at(-1),receiver=i>0&&drops.has(i-1),terminal=i===task.target-1;
        const output=terminal?null:(direction+(turns.get(i)??0))%4;
        const straight=[['2.glb','3.glb','4.glb'],['3.glb','2.glb','4.glb'],['4.glb','2.glb','3.glb'],['2.glb','4.glb','3.glb']][(program.variant+i)%4];
        const choices=i===0?[task.startModel]:terminal?['MK.glb']:drops.has(i)?['11.glb']:receiver?['4.glb']:
            turns.has(i)?['5.glb','6.glb','7.glb','8.glb'].slice(program.variant).concat(['5.glb','6.glb','7.glb','8.glb'].slice(0,program.variant)):straight;
        const futureReceivers=program.drops.filter(d=>d>=i).length;
        let mode;
        for(const model of choices){
            if((counts[model]??0)>=task.inventory[model])continue;
            if(model==='4.glb'&&i>0&&!receiver&&!terminal&&!drops.has(i)&&!turns.has(i)
                &&task.inventory[model]-(counts[model]??0)<=futureReceivers)continue;
            mode=registry.modes.find(m=>m.modelName===model&&(m.entryLane==='top'||m.terminal)&&m.inputTravelDir===direction
                &&(terminal?m.terminal:m.outputDir===output));if(mode)break;
        }
        if(!mode)return {rejection:'stock-or-registered-mode'};
        let e;
        if(!i)e={instanceId:'e0',modelName:mode.modelName,col:0,row:0,layer:task.descents,rotation:mode.rotation};
        else if(receiver){const [dx,dz]=dirs[direction];e={instanceId:'e'+i,modelName:mode.modelName,col:previous.entity.col+dx,row:previous.entity.row+dz,layer:previous.entity.layer-1,rotation:mode.rotation};
            if(nodes.some(n=>n.entity.col===e.col&&n.entity.row===e.row))return {rejection:'occupied-receiver-column'};
        }else{const q=mode.geometryPorts.input.point,xyz=[previous.output.x-.5-q.x,previous.output.z-.5-q.z,previous.output.y-q.y];
            if(xyz.some(x=>Math.abs(x-Math.round(x))>1e-6))return {rejection:'nonintegral-contact'};
            e={instanceId:'e'+i,modelName:mode.modelName,col:Math.round(xyz[0]),row:Math.round(xyz[1]),layer:Math.round(xyz[2]),rotation:mode.rotation};}
        nodes.push(posedNode(e,mode));counts[mode.modelName]=(counts[mode.modelName]??0)+1;direction=output;
    }
    const minC=Math.min(...nodes.map(n=>n.entity.col)),maxC=Math.max(...nodes.map(n=>n.entity.col));
    const minR=Math.min(...nodes.map(n=>n.entity.row)),maxR=Math.max(...nodes.map(n=>n.entity.row));
    if(maxC-minC>=task.workspace.cols||maxR-minR>=task.workspace.rows)return {rejection:'workspace-span'};
    const offset=parseInt(sha(task.seed+stable(program)).slice(0,8),16);
    const dc=-minC+offset%(task.workspace.cols-(maxC-minC)),dr=-minR+offset%(task.workspace.rows-(maxR-minR));
    let state=initialReuseState();
    for(let i=0;i<nodes.length;i++){
        const n=nodes[i],placed=posedNode({...n.entity,col:n.entity.col+dc,row:n.entity.row+dr},n.mode);
        const next=appendReuseVisit(state,placed,task,{flight:i>0&&drops.has(i-1)});
        if(!next.state)return {rejection:next.rejection};state=next.state;
    }
    return {...state,program,material:'inventory-aware'};
}
export function generateOnlineCandidates(raw,args,{profile,signal}={}){
    const p=validateOnlineInput(raw);
    if(p.maxLayers===undefined||p.maxLayers<=2){
        const {minimumLayers,...old}=p;
        const result=generateSynchronizedCandidates(old,args,{signal});
        if((minimumLayers??1)>1){result.entries=result.entries.filter(e=>new Set(e.row.static.visits.map(v=>v.baseLayer)).size>=minimumLayers);
            result.input={...result.input,minimumLayers};result.diagnostics.acceptedCandidates=result.entries.length;
            result.diagnostics.layerCounts=Object.fromEntries([...new Set(result.entries.map(e=>new Set(e.row.static.visits.map(v=>v.baseLayer)).size))].map(n=>[n,result.entries.filter(e=>new Set(e.row.static.visits.map(v=>v.baseLayer)).size===n).length]));}
        return result;
    }
    need(profile?.gravity_mps2===-9.81&&profile.ball?.initial_speed_mps===.75&&profile.ball.friction===.2&&profile.ball.restitution===.05,'在线多层设计必须使用冻结平台物理配置');
    const registry=existingChannelRegistry(args),groups=[],searches=[],skipped=[],seen=new Set();let expanded=0;
    const check=()=>{if(signal?.aborted)throw Error('搜索已取消');};check();
    const layers=Array.from({length:p.maxLayers-Math.max(p.minimumLayers,3)+1},(_,i)=>Math.max(p.minimumLayers,3)+i);
    if(p.minimumLayers<=2){const {minimumLayers,maxLayers,...base}=p,quota=Math.min(p.budget,Math.max(100,Math.floor(p.budget/(layers.length+1))));
        const old=generateSynchronizedCandidates({...base,maxLayers:2,budget:quota},{...args},{signal});
        expanded+=old.diagnostics.expanded;groups.push(old.entries.filter(e=>new Set(e.row.static.visits.map(v=>v.baseLayer)).size>=p.minimumLayers));
        searches.push({family:'legacy-one-two',expanded:old.diagnostics.expanded,diagnostics:old.diagnostics});}
    for(const [index,layerCount] of layers.entries()){
        check();const descents=layerCount-1,quota=Math.floor((p.budget-expanded)/(layers.length-index));
        if(p.inventory['11.glb']<descents||p.inventory['4.glb']<descents+(p.startModel==='4.glb'?1:0)||p.target<3*descents+2){skipped.push({layers:layerCount,reason:'missing-drop-receiver-stock-or-minimum-length'});continue;}
        const task={target:p.target,descents,inventory:{...p.inventory,'1.glb':100},workspace:{cols:p.cols,rows:p.rows,layers:layerCount},
            startModel:p.startModel,seed:p.seed,taskId:VERSION+'-'+sha(stable({p,layerCount})).slice(0,20),
            maximumVisits:p.target,maximumVisitsPerEntity:1,allowReuse:false};
        const group=[],rejections={};let used=0,attempted=0,exhausted=false;
        const charge=()=>{check();if(used>=quota)return false;used++;return true;};
        for(const program of programs(task)){
            check();if(used>=quota){exhausted=true;break;}attempted++;
            const state=build(task,registry,program,charge);
            if(!state.nodes){rejections[state.rejection]=(rejections[state.rejection]??0)+1;continue;}
            const entry=materializeProgressive(state,task,args,profile,{arm:'online-inventory-v2'}),key=physicalSignatures(entry).physicalContextSHA256;
            if(seen.has(key))continue;seen.add(key);
            const features=progressiveFeatures(entry.row.static);need(features.realLayers.length===layerCount,'实际访问层数不匹配');
            entry.row.version=VERSION;entry.row.mechanism=`${layerCount}-layers-${descents}-registered-descents`;
            entry.row.poolId='interactive-not-dataset';entry.row.reservedRole='interactive-development';
            entry.row.provenance={...entry.row.provenance,generatorVersion:VERSION};
            entry.generationContext={version:VERSION,layers:layerCount,family:'progressive-inventory',program,features};
            group.push(entry);if(group.length>=32)break;
        }
        expanded+=used;groups.push(group);searches.push({family:'progressive-inventory',layers:layerCount,expanded:used,programsAttempted:attempted,quota,rejections,budgetExhausted:exhausted,returnLimitHit:group.length>=32,completed:group.length});
    }
    const entries=[];for(let i=0;entries.length<64&&groups.some(g=>g[i]);i++)for(const g of groups)if(g[i]&&entries.length<64)entries.push(g[i]);
    const layerCounts={};for(const e of entries){const n=new Set(e.row.static.visits.map(v=>v.baseLayer)).size;layerCounts[n]=(layerCounts[n]??0)+1;}
    return {input:p,entries,diagnostics:{generatorVersion:VERSION,expanded,budget:p.budget,searches,layerCounts,skippedFamilies:skipped,
        acceptedCandidates:entries.length,budgetExhausted:expanded>=p.budget,maximumReturned:64,maximumReturnedPerNewLayer:32,returnLimitHit:entries.length>=64||searches.some(s=>s.returnLimitHit),
        exhaustive:false,noRouteIsNotProofOfInfeasibility:true,trainingRuns:0,physicalTrials:0,testOpened:false,
        scope:'registered adjacent 11-to4 descents, inventory-aware top channels, at most two turns; no reuse in new 3/4-layer families; legacy 1/2-layer reuse preserved'}};
}
