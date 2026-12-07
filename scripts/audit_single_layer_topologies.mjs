import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,copyFileSync} from 'node:fs';
import {resolve,basename,relative} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
import {createTopologySampler,programForPlan} from './lib/single-layer-topology-sampler.mjs';
import {qualifyClocks} from './lib/single-layer-clock-check.mjs';
import {staticRoute,curriculum} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {worldPort} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {candidateStock} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
const directory=resolve('output/single-layer-long/v3-batch');
const read=file=>JSON.parse(readFileSync(file));
const uncompress=file=>JSON.parse(gunzipSync(readFileSync(file)));
const report=read(resolve(directory,'report.json')),baseline=read('output/gnn-all-actions/v1/report.json');
assert(report.completed && report.rows.every(row=>row.status==='checked'));
assert.equal(sha(stable(report.config)),report.configKey);
for(const [file,hash] of Object.entries(report.config.physicsPins))assert.equal(sha(readFileSync(file)),hash);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),report.config.runtimePin);
const {validatePose3dInput}=await import('../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs');
const inventories=baseline.kits.map(kit=>validatePose3dInput(kit.input).nativeInventory);
installExactQueryCache();
const replaySamplers=baseline.kits.map(kit=>createTopologySampler(kit.input,{samplingWeights:report.config.samplingWeights}));
const prior=read('output/single-layer-long/v2-batch/report.json');
assert.equal(sha(readFileSync('output/single-layer-long/v2-batch/report.json')),report.config.priorReportSHA256);
const priorKeys=new Set(prior.rows.map(row=>row.physicalKey));
const priorFamilies=new Set(prior.rows.filter(row=>row.qualification?.passed).map(row=>row.familyKey));
const manual=read('output/gnn-user-route-audit/v1/declared-plan.json'),forbiddenFamily=pathFamily(manual,inventories[0]);
const physicalKeys=new Set(),families=new Map(),lengths={},bends={},sources={},models={},failures={},byKit={};
const decisionRows=[],prefixGroups=new Map(),qualified=[];let allDecisions=0;
for(const row of report.rows){
    const {plan,scheme}=row.entry.static,inventory=inventories[row.kit-1];
    assert(plan.entities.every(entity=>entity.center_mm[2]===24));
    const area=baseline.kits[row.kit-1].input;
    assert(plan.entities.every(({center_mm:[x,y,z]})=>x>=24&&x<=area.cols*48-24&&y<=-24&&y>=-area.rows*48+24&&z===24));
    assert.equal(new Set(plan.entities.map(entity=>entity.center_mm.join(','))).size,plan.entities.length);
    assert.equal(new Set(plan.entities.map(entity=>entity.id)).size,plan.entities.length);
    assert.equal(new Set(plan.visits.map(visit=>visit.id)).size,plan.entities.length);
    assert.equal(candidateStock({plan,scheme}).functionalEntities,row.counts.functionalEntities);
    assert(plan.entities.length>=12 && plan.entities.length<=16);
    for(const model of [...Array.from({length:12},(_,i)=>String(i+1)),'MK'])assert(plan.entities.filter(entity=>entity.model===model).length<=(inventory[model]??0));
    const route=staticRoute({plan},inventory);route.task.maxLayers=1;
    assert.equal(physicalKey(route),row.physicalKey);assert.equal(pathFamily(plan,inventory),row.familyKey);
    assert(!priorKeys.has(row.physicalKey));assert(!priorFamilies.has(row.familyKey));
    assert.equal(programForPlan(plan),row.program);
    assert.notEqual(row.familyKey,forbiddenFamily);assert(!physicalKeys.has(row.physicalKey));physicalKeys.add(row.physicalKey);
    for(let i=1;i<plan.visits.length;i++){
        const previous=plan.visits[i-1],next=plan.visits[i];
        const a=worldPort(plan.entities.find(entity=>entity.id===previous.id),previous.output),b=worldPort(plan.entities.find(entity=>entity.id===next.id),next.input);
        assert(Math.hypot(...a.position_mm.map((x,j)=>x-b.position_mm[j]))<.00002);
        assert(Math.hypot(...a.normal.map((x,j)=>x+b.normal[j]))<.00002);
    }
    assert.deepEqual(row.compatibleKits,inventories.map((inv,i)=>Object.entries(row.counts.used).every(([m,n])=>n<=inv[m])?i+1:null).filter(Boolean));
    const value=uncompress(row.file);
    assert(value.productionParity.passed && value.productionParity.exactTraceAndSimulation);
    assert.equal(value.productionParity.originalSHA256,report.config.physicsPins['packages/marble-physics/simulate.mjs']);
    assert.equal(stable(value.entry),stable(row.entry));assert.deepEqual(value.label,row.label);
    assert.equal(value.trainingEligible,false);
    if(row.label.status!=='success'){
        const key=row.label.status+':'+row.label.reason;failures[key]=(failures[key]??0)+1;
    } else {
        assert(goodQuality(value.quality));
        assert(value.record.observation.orderedComplete && value.record.observation.captureObserved);
        assert.equal(value.record.observation.visits.length,plan.visits.length-1);
        assert(value.record.observation.visits.every(visit=>visit.passed));
        const probes=[1920,7680].map(hz=>uncompress(row.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
        for(const probe of probes){
            assert(probe.productionParity.passed);assert.equal(probe.productionParity.originalSHA256,value.productionParity.originalSHA256);
            assert.equal(probe.record.parameters.dt,Math.fround(1/probe.frequency));
            assert.equal(probe.passed,probe.record.observation.status==='success'&&goodQuality(probe.quality));
        }
        const qualification=qualifyClocks(value,probes);assert.deepEqual(qualification,row.qualification);
        if(qualification.passed){
            const sampler=replaySamplers[row.kit-1];
            const replay=sampler.fill(row.program,{seed:row.seed,maximumNodes:report.config.maximumAssignmentNodes});
            assert(replay.candidate);assert.equal(replay.physicalKey,row.physicalKey);assert.equal(replay.familyKey,row.familyKey);
            assert(replay.candidate.evidence.clearance.passed);
            qualified.push(row);families.set(row.familyKey,(families.get(row.familyKey)??0)+1);
            lengths[plan.entities.length]=(lengths[plan.entities.length]??0)+1;
            const arcCount=plan.visits.filter(visit=>visit.kind==='quarter-arc').length;
            bends[arcCount]=(bends[arcCount]??0)+1;
            const source=plan.entities.find(entity=>entity.id===plan.visits[0].id).model;
            sources[source]=(sources[source]??0)+1;
            for(const model of new Set(plan.entities.map(entity=>entity.model)))models[model]=(models[model]??0)+1;
            byKit[row.kit]=(byKit[row.kit]??0)+1;
            const lesson=curriculum(route);allDecisions+=lesson.steps.length;
            for(const step of lesson.steps){
                const ids=prefixGroups.get(step.stateKey)??new Set();ids.add(row.physicalKey);prefixGroups.set(step.stateKey,ids);
                decisionRows.push({layoutKey:row.physicalKey,familyKey:row.familyKey,kit:row.kit,
                    observedCompletionLabel:row.label,observedSuccessfulTime_s:row.label.successfulEffectiveMotionTime_s,
                    targetIsOptimalFutureValue:false,...step});
            }
        }else failures['success-at-default-but-clock-unqualified']=(failures['success-at-default-but-clock-unqualified']??0)+1;
    }
}
assert([...families.values()].every(count=>count<=report.config.maximumQualifiedPerFamily));
const dataset=uncompress(resolve(directory,'qualified-dataset.json.gz'));
assert.equal(dataset.samples.length,qualified.length);
assert.deepEqual(dataset.samples.map(row=>row.physicalKey).sort(),qualified.map(row=>row.physicalKey).sort());
assert(dataset.samples.every(row=>row.input.task.maxLayers===1 && row.trainingEligible===false));
const exports=resolve(directory,'可导入平台的单层长轨道');mkdirSync(exports,{recursive:true});
const exportRows=[];
const sorted=qualified.toSorted((a,b)=>b.label.successfulEffectiveMotionTime_s-a.label.successfulEffectiveMotionTime_s || a.physicalKey.localeCompare(b.physicalKey));
for(const [i,row] of sorted.entries()){
    const scheme=structuredClone(row.entry.static.scheme),time=row.label.successfulEffectiveMotionTime_s;
    const file=resolve(exports,String(i+1).padStart(3,'0')+'-'+row.counts.totalEntities+'块-'+time.toFixed(3)+'秒.json');
    scheme.name='单层自动生成 · '+row.counts.totalEntities+'块 · '+time.toFixed(3)+'秒';
    scheme.description+=' 三种步长复核通过；默认步长运动时间'+time.toFixed(6)+'秒；可用套装'+row.compatibleKits.join('、')+'。';
    writeFileSync(file,JSON.stringify(scheme,null,2)+'\n');
    exportRows.push({rank:i+1,physicalKey:row.physicalKey,familyKey:row.familyKey,kit:row.kit,compatibleKits:row.compatibleKits,
        bodies:row.counts.totalEntities,time_s:time,relativeClockSpread:row.qualification.relativeSpread,file});
}
if(exportRows.length)copyFileSync(exportRows[0].file,resolve(directory,'本批时间最长-可导入平台.json'));
const bestPerKit=inventories.map((inventory,i)=>{
    const available=exportRows.filter(row=>row.compatibleKits.includes(i+1));
    return {kit:i+1,uniqueCompatibleTracks:available.length,best:available[0]??null};
});
const manifest={schema_version:'single-layer-long-catalog@1',trainingAdmitted:false,entries:exportRows,bestPerKit};
writeFileSync(resolve(directory,'方案目录.json'),JSON.stringify(manifest,null,2)+'\n');
writeFileSync(resolve(directory,'observed-success-decisions.jsonl.gz'),gzipSync(decisionRows.map(row=>JSON.stringify(row)).join('\n')+'\n'));
const audit={passed:true,checked:report.checked,defaultPassed:report.defaultPassed,threeFrequencyQualified:qualified.length,
    distinctPathFamilies:families.size,maximumQualifiedPerFamily:Math.max(0,...families.values()),lengths,bends,sources,models,
    generatedKitCounts:byKit,bestPerKit,failures,observedSuccessDecisionRows:allDecisions,
    exactStatePrefixesSharedByLayouts:[...prefixGroups.values()].filter(ids=>ids.size>1).length,
    qualification:'1920/3840/7680 Hz: all ordered route gates + native MK + no ground/flight + raw geometry and energy quality pass; (max time-min time)/mean time <=5%.',
    physicsPinsUnchanged:true,runtimeManifestUnchanged:true,manualReferenceExcluded:true,globalPhysicalDeduplication:true,
    everyQualifiedLayoutRegeneratedFromSavedSeed:true,
    novelAgainstPreviousQualifiedPathFamilies:true,
    dataStatus:'Observed completions and failures, not independently held-out model evaluation; prefix/family grouping required before fit/evaluation. No training or deployment performed.',
    sourceHashes:Object.fromEntries(['single-layer-topology-sampler.mjs','single-layer-long-sampler.mjs','single-layer-clock-check.mjs','single-layer-physics-worker.mjs','collect_single_layer_topologies.mjs']
        .map(file=>[file,sha(readFileSync(resolve(directory,'source',file)))])),best:exportRows[0]??null};
writeFileSync(resolve(directory,'audit.json'),JSON.stringify(audit,null,2)+'\n');
const table=Object.entries(lengths).map(([length,count])=>'| '+length+'块 | '+count+' |').join('\n');
const best=exportRows[0];
const markdown=`# 单层有效长轨道采样结果\n\n本次只做单层、无GNN的生成与物理复核，保留现有重力、摩擦、初速度和碰撞设置。\n\n- 新批次物理检查：${report.checked}条。\n- 默认3840Hz完整通过：${report.defaultPassed}条。\n- 三种步长均通过且运动时间相对极差不超过5%：${qualified.length}条。\n- 去掉平移、整条旋转、跨套装重复后仍有${qualified.length}条物理布局；忽略积木型号替换后有${families.size}种路径结构。每种结构最多收3条。\n- 长轨道定义：至少10块不同的实际经过积木，包含MK；均无额外支撑块，全部受16块库存约束。\n- 当前批次运动时间最高：${best?best.time_s.toFixed(6):'无'}秒，${best?.bodies??0}块。它是本批候选中的最高值，不是全局最优。\n\n| 实际经过积木数（含MK） | 三步长合格数量 |\n|---|---:|\n${table}\n\n生成器对原目录上表面通道做有界随机回溯；不按GNN评分截成前4或前12个动作。开始位置和入口世界方向固定以减少重复，起点型号与合法姿态会变化。首批30条试运行的局部通行记录只用于调节采样频率；每个合法动作仍有正采样概率。不是穷举，也还没有覆盖所有可行单层结构。\n\n你的手搭路线和对应路径结构被排除，未用作生成种子。此处数量不含首批试运行中的5条三步长合格路线。失败/未判定记录保存在records中；失败只说明这次完整方案未成功，不代表其中某一步永远不可行。\n\n## 文件与查看\n\n- 本批时间最长-可导入平台.json：在平台“虚拟搭建”点击“导入方案”，选择匹配的套装或自由选材后可重新仿真。\n- 可导入平台的单层长轨道/：全部${qualified.length}条合格方案JSON，按本批实测运动时间排序。\n- 方案目录.json：每条方案的适用套装、块数、默认步长运动时间、稳定性差异。\n- qualified-dataset.json.gz：完整轨道输入、标签、三种步长结果与原始记录位置。\n- observed-success-decisions.jsonl.gz：${allDecisions}条已观察成功补全的逐步决策记录；时间标签是本次已观察完整方案的时间，不是该动作所能达到的最优未来时间。\n- records/：默认步长的成功、失败、未判定记录，以及默认成功方案的其他两种步长原始记录，含真实轨迹。\n- audit.json：去重、库存、接缝、三步长、参数未变化和导出校验。\n\n这批数据尚未自动写入正式训练集，也没有重训或替换网页模型。${allDecisions}条决策记录不是同样数量的独立轨道。不同方案存在共享前缀，后续训练/验证划分必须按共享前缀与结构家族分组；不能把本次样本当成独立测试集。三种步长检查是当前数值稳定性门槛，不能代替实物验证或全部扰动测试。\n\n## 复现\n\n从平台根目录运行node scripts/collect_single_layer_long.mjs，已有记录可续跑，配置不一致会拒绝续跑。完成后运行node scripts/audit_single_layer_long.mjs。生成器与校验器源码已在source目录留存。\n`;
const topologyMarkdown=markdown.replace('至少10块','至少12块')
    .replace(/生成器对原目录[^\n]+/,'新生成器先独立枚举平面直行/左右转的自避路径形状，再根据原始目录通道、实际库存与姿态分配具体积木。每套库存和块数的形状列表按固定互质步长遍历，减少反复抽中同一种形状。完整方案仍须通过原始几何、库存、接缝和重力规则校验。形状空间内的穷举不等于穷举所有型号姿态、复用通道或物理可行路线。')
    .replace('此处数量不含首批试运行中的5条三步长合格路线。','本批排除了上一批所有已合格路径家族，所以新增样本不是此前121条的换型号重复。手搭路线家族只用于独立基准，不进入本批数据。')
    .replaceAll('node scripts/collect_single_layer_long.mjs','node scripts/collect_single_layer_topologies.mjs')
    .replaceAll('node scripts/audit_single_layer_long.mjs','node scripts/audit_single_layer_topologies.mjs');
writeFileSync(resolve(directory,'结果说明.md'),topologyMarkdown);
console.log(JSON.stringify({passed:audit.passed,checked:audit.checked,defaultPassed:audit.defaultPassed,
    qualified:qualified.length,families:families.size,lengths,bends,sources,models,best,
    observedSuccessDecisionRows:allDecisions,sharedPrefixes:audit.exactStatePrefixesSharedByLayouts}));
