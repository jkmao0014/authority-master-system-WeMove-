import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,copyFileSync} from 'node:fs';
import {resolve,basename} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file));
const directory=resolve('output/single-layer-long/combined-v3');mkdirSync(directory,{recursive:true});
const batches=['v2-batch','v3-batch'].map(name=>({name,report:read('output/single-layer-long/'+name+'/report.json'),
    audit:read('output/single-layer-long/'+name+'/audit.json'),
    dataset:JSON.parse(gunzipSync(readFileSync('output/single-layer-long/'+name+'/qualified-dataset.json.gz')))}));
for(const batch of batches){assert(batch.report.completed&&batch.audit.passed);}
const blind=read('output/single-layer-long/v3-coverage/blind-search/report.json');
const blindAudit=read('output/single-layer-long/v3-coverage/blind-search/audit.json');
const reference=read('output/single-layer-long/v3-coverage/reference-physics/report.json');
const coverage=read('output/single-layer-long/v3-coverage/reference-audit.json');
assert(blind.completed&&blindAudit.passed);assert(coverage.referenceShapeInReferenceFreeSpace);
const keys=new Set(),families=new Set(),entries=[],lengths={},newLengths={},datasets=[];
for(const batch of batches)for(const row of batch.report.rows.filter(row=>row.qualification?.passed)){
    assert(!keys.has(row.physicalKey));keys.add(row.physicalKey);families.add(row.familyKey);
    entries.push({...row,batch:batch.name});lengths[row.counts.totalEntities]=(lengths[row.counts.totalEntities]??0)+1;
    if(batch.name==='v3-batch')newLengths[row.counts.totalEntities]=(newLengths[row.counts.totalEntities]??0)+1;
}
const oldFamilies=new Set(batches[0].report.rows.filter(row=>row.qualification?.passed).map(row=>row.familyKey));
assert(batches[1].report.rows.filter(row=>row.qualification?.passed).every(row=>!oldFamilies.has(row.familyKey)));
assert(!entries.some(row=>row.familyKey===coverage.referenceFamily));
for(const batch of batches)for(const sample of batch.dataset.samples)datasets.push({...sample,sourceBatch:batch.name});
assert.equal(datasets.length,entries.length);
writeFileSync(resolve(directory,'合并后的轨道数据.json.gz'),gzipSync(JSON.stringify({schema_version:'single-layer-long-collection@1',
    samples:datasets,trainingEligible:false,independentTest:false,
    splitRequirement:'Group exact shared state prefixes and shape families before any fit/development split; observed full-completion times are not optimal future-action values.'})));
entries.sort((a,b)=>b.label.successfulEffectiveMotionTime_s-a.label.successfulEffectiveMotionTime_s||a.physicalKey.localeCompare(b.physicalKey));
const allDirectory=resolve(directory,'全部有效长轨道'),kitDirectory=resolve(directory,'各套装当前候选最佳');
mkdirSync(allDirectory,{recursive:true});mkdirSync(kitDirectory,{recursive:true});
const catalog=[];
for(const [i,row] of entries.entries()){
    const time=row.label.successfulEffectiveMotionTime_s,scheme=structuredClone(row.entry.static.scheme);
    scheme.name='单层自动生成 · '+row.counts.totalEntities+'块 · '+time.toFixed(3)+'秒';
    scheme.description+=' 默认3840Hz有效运动时间'+time.toFixed(6)+'秒，1920/7680Hz完整通过且相对时间极差不超过5%；适用随机套装'+row.compatibleKits.join('、')+'。';
    const file=resolve(allDirectory,String(i+1).padStart(3,'0')+'-'+row.counts.totalEntities+'块-'+time.toFixed(3)+'秒.json');
    writeFileSync(file,JSON.stringify(scheme,null,2)+'\n');
    catalog.push({rank:i+1,batch:row.batch,physicalKey:row.physicalKey,familyKey:row.familyKey,kit:row.kit,
        compatibleKits:row.compatibleKits,bodies:row.counts.totalEntities,time_s:time,clockCheck:row.qualification,file});
}
const bestPerKit=Array.from({length:12},(_,index)=>{
    const kit=index+1,available=catalog.filter(row=>row.compatibleKits.includes(kit));assert(available.length);
    const best=available[0],file=resolve(kitDirectory,'随机'+String(kit).padStart(2,'0')+'-当前候选最佳-'+best.bodies+'块-'+best.time_s.toFixed(3)+'秒.json');
    copyFileSync(best.file,file);return {kit,compatibleUniqueTracks:available.length,best,file};
});
let benchmarkFile=null;
if(blind.found){
    benchmarkFile=resolve(directory,'手搭路径结构-自主搜索对照-不计入训练数据.json');copyFileSync(blind.found.schemeFile,benchmarkFile);
}
const summary={completed:true,previousQualified:batches[0].audit.threeFrequencyQualified,
    newlyQualified:batches[1].audit.threeFrequencyQualified,totalQualified:catalog.length,distinctPathFamilies:families.size,
    newFamiliesNovelAgainstPrevious:true,lengths,newLengths,best:catalog[0],bestPerKit,
    knownReference:{topologySpace:coverage.programsEnumerated,oldMaximumExactPrefixBodies:coverage.oldBatch.maximumExactPrefixBodies,
        oldMaximumDirectionalPrefixBodies:coverage.oldBatch.maximumDirectionalPrefixBodies,
        autonomousSamePathShape:blind.found?.samePathFamily??false,exactModelsAndPosesMatched:blind.found?.exactPhysicalModelPoseMatch??false,
        shapesExamined:blind.found?.shapesExamined??blind.protocol.maximumShapes,
        physics:blind.found?.physics?.qualification??null,defaultLabel:blind.found?.physics?.label??null,
        originalReferencePhysics:reference.qualification,originalReferenceLabel:reference.label,
        generatedModelSequence:blind.found?.modelSequence??null,originalReferenceModelSequence:blind.found?.referenceModelSequence??null,
        excludedFromDataset:true,independentRegenerationAuditPassed:blindAudit.passed,schemeFile:benchmarkFile},
    physicsPins:batches[1].report.config.physicsPins,runtimePin:batches[1].report.config.runtimePin,
    trainingDataWritten:false,modelRetrained:false};
for(const [file,hash] of Object.entries(summary.physicsPins))assert.equal(sha(readFileSync(file)),hash);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),summary.runtimePin);
writeFileSync(resolve(directory,'方案目录.json'),JSON.stringify({entries:catalog,bestPerKit},null,2)+'\n');
writeFileSync(resolve(directory,'进展汇总.json'),JSON.stringify(summary,null,2)+'\n');
const table=Object.keys(lengths).sort((a,b)=>a-b).map(n=>'| '+n+'块 | '+(batches[0].audit.lengths[n]??0)+' | '+(newLengths[n]??0)+' | '+lengths[n]+' |').join('\n');
const bm=summary.knownReference;
const explanation=`# 单层生成器扩充与手搭基准复核\n\n## 新增数据\n\n上一批${summary.previousQualified}条，本次新增${summary.newlyQualified}条，共${summary.totalQualified}条不同物理布局、${summary.distinctPathFamilies}种路径结构。新批次全部至少12块（含MK），并排除了上一批已合格路径家族，避免只换型号增加计数。全部受16块套装实际库存约束，未补充支撑库存。\n\n| 经过的不同积木数（含MK） | 上批 | 本次新增 | 合计 |\n|---|---:|---:|---:|\n${table}\n\n全部合格样本在1920、3840、7680Hz下完整按顺序通过声明通道并进入原生MK，保留原始碰撞、原生飞行/落地失败标志及接触、能量、穿透质量门槛。有效运动时间相对极差(max-min)/mean不超过5%。默认步长下当前最高${summary.best.time_s.toFixed(6)}秒，${summary.best.bodies}块，适用随机套装${summary.best.compatibleKits.join('、')}。这只是已收集候选中的最高值。\n\n## 手搭基准与遗漏原因\n\n旧批次344条候选与你手搭12块方案的完全一致前缀最长只有${bm.oldMaximumExactPrefixBodies}块；仅按直行/左右转比较最长到${bm.oldMaximumDirectionalPrefixBodies}块。根本限制是有界随机搜索的覆盖：每次同时随机选型号、姿态和形状，得到一条完整候选即返回，少量样本未覆盖那个组合；不是这条路线被规则禁止。\n\n新通道先独立枚举固定起点位置、北向入口、直线起步、平面自避、直行/左右圆弧组成的路径形状，再分配原始库存的型号与姿态。随机01的12块受限形状空间共${bm.topologySpace}种，完整枚举在读取手搭基准前已保存。随后按预先固定的顺序生成完整方案，参考路线只负责在生成后判断是否命中，不提供下一块、排序或补全后缀。\n\n自主搜索是否命中相同路径结构：${bm.autonomousSamePathShape?'是':'否'}；检查了${bm.shapesExamined}种形状。这里的相同结构比较整条路线的积木中心、进出口位置/方向及通道种类，忽略整条旋转、平移和型号替换。每块型号与姿态是否完全一致：${bm.exactModelsAndPosesMatched?'是':'否'}。两种结论分开记录，不能把结构命中说成逐块完全相同。\n\n原手搭模型序列：${bm.originalReferenceModelSequence?.join(' → ')??'未记录'}。\n自主结果模型序列：${bm.generatedModelSequence?.join(' → ')??'未命中'}。\n\n自主结构匹配结果默认步长有效运动时间：${bm.defaultLabel?.successfulEffectiveMotionTime_s??'未通过'}秒；三种步长是否合格：${bm.physics?.passed?'是':'否'}。原手搭参考在本轮统一参数下重新仿真的默认运动时间：${reference.label.successfulEffectiveMotionTime_s??'未通过'}秒，三步长是否合格：${reference.qualification?.passed?'是':'否'}。这不是直接拿旧截图回放总时长作比较。基准与自主结构匹配结果均不计入新增数据或训练。\n\n## 文件和使用\n\n在平台虚拟搭建页面选择对应的随机套装，再导入“各套装当前候选最佳”中的同名JSON，可重新运行原生滚珠仿真。此目录只是完整样本中的快捷副本，不能重复计数。全部合格方案在“全部有效长轨道”，适用库存、块数和时间在“方案目录.json”。手搭路径结构对照文件单独标注为基准，不在正式样本列表里。\n\n“合并后的轨道数据.json.gz”含全部输入、时间标签、三步长资格及原始记录路径。真实轨迹和失败/未判定记录仍保存在两个批次的records目录中。新增批次audit.json检查了库存、接缝、全局去重、原始记录标签、三步长门槛和逐条种子复现。针对性测试通过；没有进行全平台回归或实物验证。\n\n现有重力9.81、初速度0.85、摩擦0.2、恢复系数0.05及生产引擎文件均未改。GNN尚未重训，网页默认模型未替换；本轮改善的是生成器与数据覆盖。新生成通道暂不覆盖通道复用、交叉或其他高度入口，但原采样器仍保留，不能把本受限形状穷举当成所有可能搭法的穷举。\n\n本批不是独立测试集。后续训练前必须按共享前缀、物理布局和路径家族划分，不能将同一轨道的逐步状态或跨套装副本随机分到训练和测试两侧。记录的动作目标是观察到的一次成功补全时间，不是该动作的最优未来价值。\n`;
writeFileSync(resolve(directory,'本次进展.md'),explanation);
console.log(JSON.stringify({previous:summary.previousQualified,added:summary.newlyQualified,total:summary.totalQualified,
    families:summary.distinctPathFamilies,newLengths,best:{bodies:summary.best.bodies,time_s:summary.best.time_s,kits:summary.best.compatibleKits},
    reference:bm}));
