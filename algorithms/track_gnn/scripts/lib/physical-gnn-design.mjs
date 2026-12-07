// Interactive geometry and inference adapter. Never reads outcome datasets or runs physics.
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {supportedChannelModes} from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import {buildNonuniformPhysicalGraph,NONUNIFORM_ASSET_HASHES,verifyNonuniformEvidence} from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import {measureFourLowerGeometry} from './four-lower-geometry-evidence.mjs';
import {extendedRow} from './extended-scope-geometry.mjs';
import {DIAGNOSTIC_PHYSICS,EXTENDED_SCOPE_VERSION,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';

export const VERSION='interactive-physical-gnn-design-v1';
export const MODELS=['2.glb','3.glb','4.glb','5.glb','6.glb','7.glb','8.glb','9.glb','10.glb','11.glb','MK.glb'];
export const DEFAULT_INPUT={inventory:{'2.glb':4,'3.glb':0,'4.glb':8,'5.glb':3,'6.glb':3,'7.glb':3,'8.glb':2,'9.glb':0,'10.glb':0,'11.glb':1,'MK.glb':1},cols:12,rows:12,target:12,lengthMode:'exact',twoLayer:true,startModel:'4.glb',beamWidth:32,budget:5000,seed:20261025};
export const sha=x=>createHash('sha256').update(x).digest('hex');
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],need=(v,m)=>{if(!v)throw Error(m);};
export function validateDesignInput(raw){
    need(raw&&typeof raw==='object'&&!Array.isArray(raw),'请输入库存与搜索参数');
    const allowed=[...Object.keys(DEFAULT_INPUT),'experimentalConsent'];
    need(Object.keys(raw).every(k=>allowed.includes(k)),'存在不支持的参数；不能更改物理参数或模型');
    need(raw.experimentalConsent===true,'请先确认：这是未通过综合性能验收的实验性GNN');
    const p=structuredClone(raw);
    for(const[k,a,b]of[['cols',6,18],['rows',6,18],['target',6,24],['beamWidth',8,64],['budget',100,20000],['seed',0,2147483647]])
        need(Number.isInteger(p[k])&&p[k]>=a&&p[k]<=b,`${k}必须为${a}～${b}的整数`);
    need(['exact','maximum'].includes(p.lengthMode)&&typeof p.twoLayer==='boolean','长度模式或层数选项非法');
    need(['2.glb','4.glb'].includes(p.startModel),'本入口仅接入2.glb或4.glb已核对的起始界面');
    need(p.inventory&&Object.keys(p.inventory).every(m=>MODELS.includes(m)),'库存包含本入口不支持的型号');
    p.inventory=Object.fromEntries(MODELS.map(m=>[m,p.inventory[m]??0]));
    need(Object.values(p.inventory).every(n=>Number.isInteger(n)&&n>=0&&n<=100),'每种库存必须为0～100的整数');
    need(p.inventory['MK.glb']===1,'请保留恰好1块MK终点');
    need(p.inventory[p.startModel]>0,'起始型号库存为0');
    need(Object.values(p.inventory).reduce((a,b)=>a+b,0)>=(p.lengthMode==='exact'?p.target:6),'库存不足以满足目标块数（含MK）');
    if(p.twoLayer)need(p.inventory['11.glb']>0&&p.inventory['4.glb']>=(p.startModel==='4.glb'?2:1),'两层模式需要11.glb下降块和4.glb下层接收块');
    // Request JSON key ordering must not change otherwise identical candidate identities.
    return {inventory:p.inventory,...Object.fromEntries(Object.keys(DEFAULT_INPUT).filter(k=>k!=='inventory').map(k=>[k,p[k]])),experimentalConsent:true};
}

// Only saved static clearance evidence is read; no trial logs / validation or test labels.
export function loadDesignGeometry(root){
    const base=resolve(root,'output/physical-nonuniform-pilot/v1/7e447119ce0cb01d'),curveEvidence={};
    for(const m of ['7.glb','8.glb','9.glb','10.glb']){
        need(sha(readFileSync(resolve(root,'assets/models/edited',m)))===NONUNIFORM_ASSET_HASHES[m],'GLB证据哈希不匹配:'+m);
        curveEvidence[m]=JSON.parse(readFileSync(resolve(base,`clearance-${m}.json`)));verifyNonuniformEvidence(curveEvidence[m]);
    }
    const fixtureDir=resolve(root,'output/extended-scope-runtime/p51-v1/497cdf91bc5e4f9c');
    const manifest=JSON.parse(readFileSync(resolve(fixtureDir,'output-manifest.json'))),bytes=readFileSync(resolve(fixtureDir,'acceptance-fixtures.json'));
    need(sha(bytes)===manifest.files['acceptance-fixtures.json'],'MK静态验收证据哈希不匹配');
    const basinEvidence=JSON.parse(bytes)[0].row.static.basinEvidence;
    return{root,basinEvidence,evidence:{fourEvidence:measureFourLowerGeometry(resolve(root,'assets/models/edited/4.glb')),curveEvidence}};
}
const rotations=[0,Math.PI/2,Math.PI,-Math.PI/2];
const pool=MODELS.flatMap(modelName=>rotations.flatMap(rotation=>supportedChannelModes({modelName,rotation})))
    .filter(m=>m.terminal||m.entryLane==='top');
function node(e,m){const world=p=>p&&({x:e.col+.5+p.x,y:e.layer+p.y,z:e.row+.5+p.z});
    return{entity:e,mode:m,input:world(m.geometryPorts.input.point),output:world(m.geometryPorts.output?.point)};}
const stateKey=s=>s.nodes.map(n=>[n.entity.modelName,n.entity.col,n.entity.row,n.entity.layer,n.mode.id].join(':')).join('|');
function priority(s,p){return sha(p.seed+'|'+stateKey(s));}

export function generateDesignCandidates(raw,args,{signal}={}){
    const p=validateDesignInput(raw),inventory={...p.inventory,'1.glb':24},workspace={cols:p.cols,rows:p.rows,layers:2};
    const start=pool.find(m=>m.modelName===p.startModel&&m.inputTravelDir===0&&m.outputDir===0);
    let beam=[{nodes:[node({instanceId:'e0',modelName:p.startModel,col:1,row:1,layer:p.twoLayer?1:0,rotation:start.rotation},start)],flightIndex:null}];
    const entries=[],seen=new Set(),rejections={};let expanded=0,geometricCompletions=0;
    const reject=m=>rejections[m]=(rejections[m]??0)+1;
    for(let depth=1;depth<p.target&&beam.length&&expanded<p.budget;depth++){
        const next=[];
        for(const s of beam){
            if(signal?.aborted)throw Error('搜索已取消');
            const last=s.nodes.at(-1),from=last.mode.outputDir,[dx,dz]=dirs[from];
            const falling=last.entity.modelName==='11.glb';
            const options=pool.filter(m=>m.inputTravelDir===from&&
                (falling?m.modelName==='4.glb'&&m.outputDir===from:true)&&
                (m.modelName!=='11.glb'||p.twoLayer&&s.flightIndex===null&&from===0&&last.entity.layer===1&&s.nodes.length>=2)&&
                (m.modelName!=='MK.glb'||(!p.twoLayer||s.flightIndex!==null)&&
                    (p.lengthMode==='exact'?depth+1===p.target:depth+1>=6))&&
                (m.terminal||depth+1<p.target));
            for(const m of options){
                if(expanded>=p.budget)break;expanded++;
                const used=s.nodes.filter(n=>n.entity.modelName===m.modelName).length;
                if(used>=inventory[m.modelName]){reject('inventory');continue;}
                const e={instanceId:'e'+depth,modelName:m.modelName,col:last.entity.col+dx,row:last.entity.row+dz,
                    layer:falling?0:last.entity.layer,rotation:m.rotation};
                if(e.col<0||e.col>=p.cols||e.row<0||e.row>=p.rows||s.nodes.some(n=>n.entity.col===e.col&&n.entity.row===e.row&&n.entity.layer===e.layer)
                    ||falling&&s.nodes.some(n=>n.entity.col===e.col&&n.entity.row===e.row)){reject('boundary-or-overlap');continue;}
                const n=node(e,m),gap=Math.hypot(...['x','y','z'].map(k=>last.output[k]-n.input[k]));
                if(!falling&&gap>1e-6){reject('port-height-or-position');continue;}
                const ns={nodes:[...s.nodes,n],flightIndex:falling?s.nodes.length-1:s.flightIndex};
                if(!m.terminal){next.push(ns);continue;}
                geometricCompletions++;
                const key=stateKey(ns);if(seen.has(key))continue;seen.add(key);
                const functional=ns.nodes.map(n=>n.entity),supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row))
                    .map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0}));
                const graph=JSON.parse(JSON.stringify(buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory,workspace},args.evidence)));
                const nodes=ns.nodes.map(n=>graph.nodes.find(g=>g.instanceId===n.entity.instanceId&&g.modeId===n.mode.id));
                need(nodes.every(Boolean),'程序错误：通道映射缺失');
                const id='interactive-'+sha(JSON.stringify({p,key})).slice(0,24),candidate={version:VERSION,candidateId:id,
                    taskId:'interactive-task-'+sha(JSON.stringify(p)).slice(0,16),taskFamilyId:'interactive-unassigned',routeFamilyId:id,
                    routeLineageId:id,structuralRootId:id,poolId:'interactive-not-dataset',mechanism:ns.flightIndex===null?'contact-only':'registered-drop-to-ground-receiver',
                    ancestry:null,graph,walk:nodes.slice(0,-1).map(n=>n.channelId),endChannelId:nodes.at(-1).channelId,terminalTransfer:{type:'contact'},
                    formalTrainingEligible:false};
                if(ns.flightIndex!==null)candidate.intermediateTransfers=[{from:nodes[ns.flightIndex].channelId,to:nodes[ns.flightIndex+1].channelId,
                    type:'passive-flight-candidate',geometryStatus:'requires-rapier',hardConstraintPassed:null}];
                let entry;
                try{entry=extendedRow(candidate,args);}catch(error){
                    // Only declared static evidence / geometry rejections. Do not hide software faults.
                    if(!/^(P51-geometry:initial-release-pending|P51-observer:|illegal-port-connection)/.test(error.message))throw error;
                    reject(error.message);continue;
                }
                entry.row={...entry.row,version:VERSION,reservedRole:'interactive-development',
                    static:{...entry.row.static,physics:DIAGNOSTIC_PHYSICS},
                    provenance:{...entry.row.provenance,protocolVersion:VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
                        observerVersion:HORIZON_OBSERVER_VERSION,labelSemanticsVersion:HORIZON_LABEL_VERSION}};
                entries.push(entry);
                if(entries.length>=64)break;
            }
            if(entries.length>=64||expanded>=p.budget)break;
        }
        // Geometric proposals, NOT a trained prefix policy. Final routes are genuinely GNN-scored below.
        next.sort((a,b)=>priority(a,p).localeCompare(priority(b,p)));
        // Reserve half the proposal beam for descended routes so upper-only words cannot suppress all transfers.
        const dropped=next.filter(s=>s.flightIndex!==null),upper=next.filter(s=>s.flightIndex===null);
        beam=p.twoLayer?[...dropped.slice(0,p.beamWidth/2),...upper.slice(0,p.beamWidth-dropped.slice(0,p.beamWidth/2).length)]:next.slice(0,p.beamWidth);
        if(entries.length>=64)break;
    }
    return{input:p,entries,diagnostics:{expanded,budget:p.budget,geometricCompletions,acceptedCandidates:entries.length,rejections,
        proposalPolicy:'deterministic-geometric-beam-not-GNN-prefix',maximumReturned:64,exhaustive:false}};
}

export function runDesignInference(rows,{root,python,signal}){
    return new Promise((accept,reject)=>{
        const child=spawn(python,['ml/interactive_physical_gnn.py'],{cwd:root,windowsHide:true,
            env:{...process.env,PYTHONPATH:['C:\\pt312',process.env.PYTHONPATH].filter(Boolean).join(';'),PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'},stdio:['pipe','pipe','pipe']});
        let out='',err='',settled=false;
        const stop=error=>{if(settled)return;settled=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);if(error){child.kill();reject(error);}else{
            try{accept(JSON.parse(out));}catch{reject(Error('GNN返回格式错误：'+err.slice(-400)));}}};
        const abort=()=>stop(Error('搜索已取消'));
        const timer=setTimeout(()=>stop(Error('GNN推理超时，请重试；没有切换旧模型')),60000);
        signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted){abort();return;}
        child.stdout.on('data',b=>{out+=b;if(out.length>4e6)stop(Error('推理输出超限'));});child.stderr.on('data',b=>{err=(err+b).slice(-3000);});
        child.on('error',stop);child.stdin.on('error',stop);child.on('close',code=>code?stop(Error('GNN推理失败：'+err.slice(-700))):stop());
        child.stdin.end(JSON.stringify({version:VERSION,rows}));
    });
}

export async function designPhysicalGnn(raw,{root,python,signal,infer=runDesignInference,onPrepared}={}){
    const started=Date.now(),args=loadDesignGeometry(root),generation=generateDesignCandidates(raw,args,{signal}),searchId=randomUUID();
    const model= generation.entries.length?await infer(generation.entries.map(e=>e.row),{root,python,signal}):null;
    const map=new Map((model?.predictions??[]).map(p=>[p.candidateId,p]));
    need(map.size===generation.entries.length&&(!model||model.predictions.length===map.size),'GNN候选与预测数量不一致');
    const candidates=generation.entries.map(({candidate,row,contractSummary})=>{
        const prediction=map.get(candidate.candidateId);need(prediction,'GNN预测遗漏');
        need([prediction.captureProbability,prediction.successfulEffectiveMotionTime,prediction.selectionValue].every(Number.isFinite)&&prediction.captureProbability>=0&&prediction.captureProbability<=1,'GNN预测数值非法');
        return{candidateId:candidate.candidateId,searchId,entities:row.static.entities,workspace:row.static.workspace,
            visits:row.static.visits,transitions:row.static.transitions,prediction,
            functionalCount:contractSummary.functionalEntities,plannedReusedEntities:contractSummary.plannedReusedEntities,
            geometryStatus:candidate.intermediateTransfers?'contact-verified-transfer-pending':'geometry-verified',
            rapierStatus:'not-run',realityStatus:'not-tested',captured:null,formalTrainingEligible:false};
    }).sort((a,b)=>b.prediction.selectionValue-a.prediction.selectionValue||a.candidateId.localeCompare(b.candidateId));
    const assets=Object.fromEntries([...new Set(candidates.flatMap(c=>c.entities.map(e=>e.modelName)))].map(m=>[m,sha(readFileSync(resolve(root,'assets/models/edited',m)))]));
    const result={version:VERSION,searchId,input:generation.input,candidates,diagnostics:generation.diagnostics,model:model?.model??null,
        physics:DIAGNOSTIC_PHYSICS,assetHashes:assets,elapsedMs:Date.now()-started,
        ranking:'mean of six fixed main-only checkpoint P(capture)*max(predicted successful time,0); candidateId tie',
        noRouteIsNotProofOfInfeasibility:true,trainingRuns:0,physicalTrials:0,testOpened:false,formalTrainingEligible:false};
    if(onPrepared)await onPrepared({result,entries:generation.entries});
    return result;
}
