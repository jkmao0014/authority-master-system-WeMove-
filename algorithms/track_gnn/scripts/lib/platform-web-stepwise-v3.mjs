// Interactive deployment of the retrained v4 action scorer and v7 search policy.
// No training labels, reference suffixes or historical routes are used by search.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {PROJECT_ROOT as root,sha,stable} from './platform-simulation.mjs';
import {loadDesignGeometry} from './physical-gnn-design.mjs';
import {existingChannelRegistry,posedNode} from './diverse-channel-registry.mjs';
import {initialReuseState,appendReuseVisit} from './multilevel-channel-reuse.mjs';
import {materializeCompletion} from './controlled-prefix-v1.mjs';
import {SPEC,stepSearch,stateInput} from './stepwise-prefix-search-v7.mjs';
import {physicalDatasetKey} from './platform-dataset-labels.mjs';
import {expandReserved} from './layer-gap-prefix-v5.mjs';
import {stepSearch as automaticSearch} from './stepwise-prefix-search-v8.mjs';
import {expandAutomaticCount,lengthDiverseCompletions} from './automatic-functional-count-v1.mjs';
import {materializeAutomaticState} from './automatic-count-materialization-v1.mjs';
import {uniqueEntities} from './multilevel-channel-reuse.mjs';
import {staticTrainingInput} from './platform-dataset-labels.mjs';

export const MODEL_DIRECTORY='ml/experiments/expanded-prefix-ranking/v4/de21fa1cb5846d4b92f40de0e778c2bd5e011267815e4b95c75d648a6c61bf51';
export const ENVIRONMENT='029fbbc367db84f0372fdf96cc81f55923120093947e3adf3e633957f08bf914';
export const ARMS=['stepwise-paired','stepwise-base'];
export const PHYSICAL_BODY_LIMIT=100; // Unchanged platform WTrack.readiness + supportLayout limit; includes supports.
const MODELS=['1.glb',...Array.from({length:10},(_,i)=>(i+2)+'.glb'),'MK.glb'];
const read=f=>JSON.parse(readFileSync(resolve(root,f))),need=(v,m)=>{if(!v)throw Error(m);};
export function stepwiseDeployment(){
    const manifest=read(MODEL_DIRECTORY+'/review-manifest.json');
    need(manifest.passed,'重训模型清单未通过复核');
    const checkpoints=[];
    for(const kind of ['gnn','mlp'])for(const seed of [20261112,20261113,20261114]){
        const name=`${kind}/${seed}/model.pt`,file=MODEL_DIRECTORY+'/'+name;
        need(sha(readFileSync(resolve(root,file)))===manifest.files[name],'逐步搭建模型权重校验失败');
        if(kind==='gnn')checkpoints.push({seed,SHA256:manifest.files[name]});
    }
    need(sha(readFileSync(resolve(root,MODEL_DIRECTORY,'audit.json')))===manifest.files['audit.json']&&read(MODEL_DIRECTORY+'/audit.json').passed,'逐步搭建模型审核未通过');
    return {modelId:'expanded-prefix-gnn-v4',displayName:'逐步搭建 GNN v4（扩充数据重训）',searchVersion:SPEC.version,defaultArm:ARMS[0],arms:ARMS,checkpoints,
        weightsRetrained:true,environmentHash:ENVIRONMENT,scoreMeaning:'relative sibling action score; no whole-route probability or time prediction',
        completionOrder:'automatic: length-diverse seeded retention; exact: seeded hash; no whole-route learned comparison',
        lengthModes:['auto','exact'],defaultLengthMode:'auto',automaticSearchVersion:'stepwise-prefix-search-v8',
        physicalBodyLimit:PHYSICAL_BODY_LIMIT,
        automaticCountCondition:'inventory and workspace capacity used as size condition; v4 weights not retrained for variable termination',developmentOnly:true};
}
export function validateStepwiseInput(raw){
    need(raw&&typeof raw==='object'&&!Array.isArray(raw),'请输入库存与搜索参数');
    const allowed=['inventory','startModel','maxLayers','minimumLayers','target','budget','beamWidth','seed','cols','rows','lengthMode','structureMode','allowReuse','experimentalConsent'];
    need(Object.keys(raw).every(k=>allowed.includes(k)),'存在不支持的参数，物理环境固定');
    const lengthMode=raw.lengthMode??'auto';
    need(['auto','exact'].includes(lengthMode),'块数模式必须为自动或固定');
    if(lengthMode==='exact')need(Number.isInteger(raw.target)&&raw.target>=2,'固定功能块数必须为至少2的整数（含起点与MK）');
    else need(raw.target==null,'自动块数模式无需填写固定功能块数');
    for(const [k,a,b]of [['maxLayers',1,4],['budget',32,2048],['beamWidth',1,8],['seed',0,2147483647],['cols',6,18],['rows',6,18]])
        need(Number.isInteger(raw[k])&&raw[k]>=a&&raw[k]<=b,`${k}必须为${a}～${b}的整数`);
    const minimumLayers=raw.minimumLayers??1;
    need(Number.isInteger(minimumLayers)&&minimumLayers>=1&&minimumLayers<=raw.maxLayers,'最低层数必须为1～最高层数的整数');
    need(raw.experimentalConsent===true&&raw.structureMode==='auto'&&raw.allowReuse===true,'当前逐步搭建使用自动结构和合法通道复用');
    need(['2.glb','4.glb'].includes(raw.startModel),'起点仅支持2.glb或4.glb');
    need(raw.inventory&&typeof raw.inventory==='object'&&!Array.isArray(raw.inventory)&&Object.keys(raw.inventory).every(m=>MODELS.includes(m)),'库存型号无效');
    const inventory=Object.fromEntries(MODELS.map(m=>[m,raw.inventory[m]??0]));
    need(Object.values(inventory).every(n=>Number.isInteger(n)&&n>=0&&n<=100),'每种库存必须为0～100的整数');
    need(inventory['MK.glb']===1&&inventory[raw.startModel]>0,'需要1块MK终点及起点型号库存');
    const functionalInventory=Object.entries(inventory).reduce((n,[m,v])=>n+(m==='1.glb'?0:v),0);
    need(functionalInventory>=(lengthMode==='auto'?2:raw.target),'功能块库存不足；支撑不计入功能块数');
    if(lengthMode==='exact')need(raw.target<=raw.cols*raw.rows*raw.maxLayers,'固定功能块数超过工作区容量');
    if(lengthMode==='exact')need(raw.target<=PHYSICAL_BODY_LIMIT,'平台单次仿真最多100块积木（含支撑），固定功能块数超过引擎范围');
    const target=lengthMode==='exact'?raw.target:Math.min(functionalInventory,raw.cols*raw.rows*raw.maxLayers,PHYSICAL_BODY_LIMIT);
    return {...raw,inventory,minimumLayers,lengthMode,target,functionalInventory};
}
function physicsFor(profile){const b=profile.ball;return {cellSize:48,gravityCells:profile.gravity_mps2/.048,initialSpeedCells:b.initial_speed_mps/.048,
    friction:b.friction,restitution:b.restitution,radiusCells:b.radius_m/.048,mass:7800*4*Math.PI*b.radius_m**3/3,
    linearDamping:.005,angularDamping:.04,timeStep:1/240,maxTime:45,stallWait:.5,speedThreshold:.025,
    gateHorizontalTolerance:.25,gateHeightTolerance:.16,captureRadius:.3,captureHeightTolerance:.16};}
// Select exactly the highest clear input port used by the platform exporter.
function releaseFor(node,rt){
    const {WTrack}=createRequire(import.meta.url)(resolve(rt.bundleRoot,'packages/compiled/core.cjs'));
    const e=node.entity,id='edited/'+e.modelName.slice(0,-4),angle=e.rotation,c=Math.cos(angle),s=Math.sin(angle);
    const direction=[[1,0,0],[0,-1,0],[-1,0,0],[0,1,0]][node.mode.inputTravelDir];
    const ports=WTrack.model(id).ports.filter(p=>{
        const n=[c*p.normal[0]-s*p.normal[1],s*p.normal[0]+c*p.normal[1],p.normal[2]];
        return n.reduce((v,x,i)=>v-x*direction[i],0)>.999&&p.clearance_m>=rt.profile.ball.radius_m+.0005;
    }).sort((a,b)=>b.position_m[2]-a.position_m[2]||a.id.localeCompare(b.id));
    need(ports.length&& (ports.length===1||ports[0].position_m[2]-ports[1].position_m[2]>.001),'起点端口无法唯一映射');
    const minimal={definitions:{start:{kind:'catalog',model_id:id}},instances:[{id:e.instanceId,definition_ref:'start',
        position_m:[(e.col+.5)*.048,-(e.row+.5)*.048,(e.layer+.5)*.048],quaternion_xyzw:[0,0,Math.sin(angle/2),Math.cos(angle/2)]}]};
    const endpoint=WTrack.endpoint(minimal,{instance_id:e.instanceId,port_id:ports[0].id}),r=rt.profile.ball.radius_m;
    const p=endpoint.position_m.map((x,i)=>x+endpoint.normal[i]*(endpoint.normal[2]>.5?r+.001:-r*1.6));
    return {x:p[0]/.048,y:p[2]/.048,z:-p[1]/.048};
}
export function makeStepwiseRoot(p,layers,registry,rt){
    const automatic=p.lengthMode==='auto',target=automatic?Math.min(p.functionalInventory,p.cols*p.rows*layers,PHYSICAL_BODY_LIMIT):p.target;
    const task={taskId:'interactive-stepwise',target,inventory:p.inventory,workspace:{cols:p.cols,rows:p.rows,layers:Math.max(2,layers)},
        maximumVisits:automatic||target<6||target>24?4*(target-1)+1:Math.min(40,target+4),maximumVisitsPerEntity:4,allowReuse:true};
    const mode=registry.modes.find(m=>m.modelName===p.startModel&&m.entryLane==='top'&&m.inputTravelDir===0&&m.outputDir===0);
    need(mode,'缺少登记起点通道');
    const node=posedNode({instanceId:'e0',modelName:p.startModel,col:1,row:Math.floor(p.rows/2),layer:layers-1,rotation:mode.rotation},mode);
    const first=appendReuseVisit(initialReuseState(),node,task);need(first.state,'起点支撑或库存不足');
    const seed={task:{environmentHash:rt.environmentHash,inventory:p.inventory,workspace:task.workspace,targetFunctionalEntities:target,
        ...(automatic?{functionalCountMode:'up-to-inventory'}:{}),
        releasePosition:releaseFor(node,rt),physics:physicsFor(rt.profile)},transitions:[]};
    return {state:first.state,task,input:stateInput(first.state,seed)};
}
function scorerProcess(signal){
    return new Promise((accept,reject)=>{
        const child=spawn(resolve(root,'.venv-p98/Scripts/python.exe'),['-u','-X','utf8','ml/step_search_score_v3.py',resolve(root,MODEL_DIRECTORY)],
            {cwd:root,windowsHide:true,env:{...process.env,PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
        let ready=false,closed=false,errors='',id=0;const pending=new Map();
        const fail=error=>{reject(error);for(const p of pending.values())p.reject(error);pending.clear();child.kill();};
        const abort=()=>fail(Error('逐步搜索已取消'));signal?.addEventListener('abort',abort,{once:true});
        const timer=setTimeout(()=>fail(Error('逐步搜索超时，未生成物理标签')),180000);
        const cleanup=()=>{closed=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);};
        child.on('error',e=>{cleanup();fail(e);});child.stdin.on('error',fail);
        child.stderr.on('data',b=>errors=(errors+b).slice(-4000));
        child.on('close',code=>{cleanup();if(!ready||pending.size)fail(Error(errors||'动作评分进程退出 '+code));});
        createInterface({input:child.stdout}).on('line',line=>{try{
            const value=JSON.parse(line);
            if(value.ready){ready=true;accept({score:request=>new Promise((resolve,reject)=>{
                if(closed||signal?.aborted){reject(Error('评分进程已关闭'));return;}const key=++id;pending.set(key,{resolve,reject});child.stdin.write(JSON.stringify({id:key,method:'gnn',request})+'\n');}),
                close:()=>new Promise(done=>{if(closed){done();return;}child.once('close',done);child.stdin.end();})});return;}
            const p=pending.get(value.id);need(p,'评分响应身份不匹配');pending.delete(value.id);value.error?p.reject(Error(value.error)):p.resolve(value);
        }catch(e){fail(e);}});
        if(signal?.aborted)abort();
    });
}
export async function designStepwise(raw,arm,rt,{signal,scoreFactory=scorerProcess}={}){
    need(ARMS.includes(arm),'逐步搜索选项无效');const p=validateStepwiseInput(raw),model=stepwiseDeployment();
    const automatic=p.lengthMode==='auto',search=automatic?automaticSearch:stepSearch;
    assert.equal(rt.environmentHash,ENVIRONMENT,'逐步模型与引擎环境不一致');
    const args=loadDesignGeometry(root),registry=existingChannelRegistry(args),trials=[],entries=[],seen=new Set(),skipped=[];
    // Fairly partition one total main-expansion allowance among all admitted start layers.
    const jobs=[];for(let layers=p.minimumLayers;layers<=p.maxLayers;layers++){
        try{jobs.push({layers,...makeStepwiseRoot(p,layers,registry,rt)});}catch(e){skipped.push({layers,reason:e.message});}
    }
    need(jobs.length,'所有允许层数的起点均无法满足库存与支撑');
    const scorer=await scoreFactory(signal);
    try{for(const [i,job]of jobs.entries()){
        const maximumPops=Math.floor(p.budget/jobs.length)+(i<p.budget%jobs.length?1:0),spec={...SPEC,seed:p.seed,maximumPops,
            beamWidth:p.beamWidth,maximumAuxiliaryExpansions:maximumPops*2};
        const rejections=[];
        const result=await search(job.state,job.task,registry,job.input,scorer.score,async state=>{
            try{
                let s;
                if(automatic||p.target<6||p.target>24){
                    const count=uniqueEntities(state.nodes).length,task={...job.task,target:count,maximumVisits:4*(count-1)+1};
                    const material=materializeAutomaticState(state,task,args,rt.profile,{motifHash:'interactive-auto'});
                    s=staticTrainingInput(material.row.static,rt,material.candidateId).static;
                }else s=materializeCompletion(state,job.task,job.input,args,rt).static;
                const key=physicalDatasetKey(s);
                if(seen.has(key))return null;
                // The scorer's release and physical features must describe the materialized run.
                const round=x=>Math.round(x*1e8)/1e8;
                for(const k of ['x','y','z'])assert.equal(round(s.initialPosition[k]),job.input.task.releasePosition[k]);
                for(const[k,v]of Object.entries(job.input.task.physics))assert.equal(round(s.physics[k]),v);
                seen.add(key);const candidateId='step-web-'+key.slice(0,24);
                const entry={candidateId,environmentHash:rt.environmentHash,static:s,prediction:{kind:'prefix-search',modelId:model.modelId,
                    policy:arm,completionOrder:automatic?'length-diverse-seeded':'seeded-hash',lengthMode:p.lengthMode,
                    functionalEntities:s.entities.filter(e=>e.modelName!=='1.glb').length,actualLayers:new Set(s.visits.map(v=>v.baseLayer)).size}};
                entries.push(entry);return {candidateId};
            }catch(e){if(e.name==='AssertionError')throw e;rejections.push(e.message);return null;}
        },{spec,signal,policy:arm==='stepwise-paired'?'guard-paired-descent':'base',
            orderCompletions:automatic?lengthDiverseCompletions:null,
            // Legacy materialization has a minimum two-layer workspace contract;
            // nevertheless a one-layer job must never place anything above ground.
            expand:(state,task,channels)=>(automatic?expandAutomaticCount:expandReserved)(state,task,channels).filter(child=>child.nodes.every(n=>n.entity.layer<job.layers))});
        trials.push({layers:job.layers,root:job.input,spec,...result,rejections});
    }}finally{await scorer.close();}
    entries.sort((a,b)=>sha(p.seed+a.candidateId).localeCompare(sha(p.seed+b.candidateId)));
    const layerCounts=Object.fromEntries([1,2,3,4].map(n=>[n,entries.filter(e=>e.prediction.actualLayers===n).length]));
    const functionalCounts=[...new Set(entries.map(e=>e.prediction.functionalEntities))].sort((a,b)=>a-b);
    const diagnostics={version:'interactive-stepwise-v3',lengthMode:p.lengthMode,functionalInventory:p.functionalInventory,
        functionalCountLimit:p.target,physicalBodyLimit:PHYSICAL_BODY_LIMIT,functionalCounts,expanded:trials.reduce((n,t)=>n+t.counts.pops,0),budget:p.budget,layerCounts,
        auxiliaryExpansions:trials.reduce((n,t)=>n+t.counts.auxiliaryExpansions,0),allRoutesEnumerated:false,physicsRuns:0,trainingRuns:0,
        layerTrials:trials.map(t=>({layers:t.layers,budget:t.spec.maximumPops,sizeCondition:t.root.task.targetFunctionalEntities,counts:t.counts,stop:t.stop,completions:t.completions.length,rejections:t.rejections})),skipped,
        decisionPreview:trials.flatMap(t=>t.trace.slice(0,8).flatMap(r=>r.request.parents.map((parent,i)=>{
            const scores=r.reply.scores[i],best=scores.length?scores.indexOf(Math.max(...scores)):-1;
            return {layers:t.layers,round:r.round,visits:parent.state.visits.length,actions:parent.actions.length,
                modelBest:best<0?null:parent.actions[best].action.visit.modelName,score:best<0?null:scores[best],
                retained:parent.actions.filter(a=>r.selected.includes(a.key)).map(a=>a.action.visit.modelName)};
        }))),selection:'GNN ranks sibling actions; complete routes ordered by seeded hash until physically verified'};
    return {entries,diagnostics,trials,modelId:model.modelId,environmentHash:rt.environmentHash};
}
