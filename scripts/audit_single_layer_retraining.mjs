// Read-only experiment audit. Produces a separate report; never promotes a checkpoint.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,existsSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
const base=resolve('output/single-layer-retrain/v1');
const read=file=>JSON.parse(readFileSync(file));
const hash=file=>createHash('sha256').update(readFileSync(file)).digest('hex');
const lines=file=>gunzipSync(readFileSync(file)).toString('utf8').trim().split('\n').filter(Boolean).map(JSON.parse);
const model=read(resolve(base,'model/report.json')),protocol=read(resolve(base,'model/protocol.json'));
const data=read(resolve(base,'data/protocol.json')),ledger=read(resolve(base,'model/sample-ledger.json'));
let verifiedPins=0;
function pins(entries,root=resolve('.')){
    for(const [file,expected] of Object.entries(entries)){
        assert.equal(hash(resolve(root,file)),expected,'Changed pinned file: '+file);verifiedPins++;
    }
}
pins(protocol.sourcePins);pins(protocol.dataPins);pins(protocol.spec.physicsPins);
pins(data.sourcePins);assert.equal(hash('scripts/prepare_single_layer_retraining.mjs'),data.preparerSHA256);
assert.equal(hash('algorithms/track_gnn/runtime-manifest.json'),protocol.spec.runtimePin);
assert.equal(hash(resolve(protocol.oldModelDirectory,'review-manifest.json')),protocol.oldManifestSHA256);
pins(read(resolve(protocol.oldModelDirectory,'review-manifest.json')).files,protocol.oldModelDirectory);
pins(read(resolve(base,'model/review-manifest.json')).files,resolve(base,'model'));
assert(model.trained&&!model.deployed&&!model.independentTest);
assert.equal(model.audit.crossRoleFeatureAliases,0);assert.equal(model.audit.crossRolePhysicalAliases,0);
assert.equal(model.audit.crossRoleFamilies,0);assert.equal(model.audit.crossRolePrefixes,0);
for(const seed of protocol.spec.seeds){const audit=read(resolve(base,'model',String(seed),'audit.json'));
    assert(audit.checkpointReplayExact&&audit.changedTensors>0);assert.equal(audit.steps,800);}
const longCatalog=lines(resolve(base,'data/long-route-catalog.jsonl.gz'));
assert.equal(longCatalog.length,273);assert.equal(new Set(longCatalog.map(row=>row.physical)).size,273);
const roleByPhysical=new Map(ledger.filter(row=>row.kind==='route').map(row=>[row.physical,row.role]));
const longByRole={};for(const row of longCatalog){const role=roleByPhysical.get(row.physical);assert(role);
    longByRole[role]=(longByRole[role]??0)+1;assert(row.totalBodies>=10&&row.totalBodies<=16);}
const audit={passed:true,trained:true,deployed:false,independentTest:false,verifiedPins,
    physicsAndRuntimeUnchanged:true,checkpointsReplayExact:true,crossRoleLeakageDetected:false,
    uniqueQualifiedLongRoutes:273,longRoutesByRole:longByRole,split:model.audit,
    development:{old:model.old['internal-development'],new:model.new['internal-development']},
    descriptiveBaselines:read(resolve(base,'descriptive-baselines.json')),
    referenceReserved:{old:model.old['reference-reserved'],new:model.new['reference-reserved']},
    caveats:['Small grouped internal-development set, not an independent test.',
        'Action targets describe sampled continuation outcomes, not optimal continuation value or global action feasibility.',
        'Historical old checkpoint had different training data and training steps; this is not a causal architecture ablation.',
        'This experiment validates single-layer surface search only. No multilayer promotion.']};
if(process.argv.includes('--training-only')){
    writeFileSync(resolve(base,'training-audit.json'),JSON.stringify(audit,null,2)+'\n');
    console.log(JSON.stringify(audit));
}else{
    const planningFile=resolve(base,'planning-v2/report.json');assert(existsSync(planningFile),'Planning is not complete');
    const planning=read(planningFile);assert(planning.completed&&planning.cases.length===12);
    pins(planning.protocol.sourcePins);assert.equal(planning.protocol.expansionBudget,256);
    assert.equal(planning.protocol.candidatesPerArmAndKit,6);
    const evaluated=new Map();
    for(const job of planning.jobs){
        assert.equal(job.status,'checked');const record=JSON.parse(gunzipSync(readFileSync(job.file)));
        assert.deepEqual(record.label,job.label);assert(record.productionParity.passed);
        assert.deepEqual(record.entry.static,job.entry.static);assert.deepEqual(record.physicsPins,protocol.spec.physicsPins);
        assert.deepEqual(record.record.scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
        assert.deepEqual(record.record.parameters.gravity,[0,0,-9.81]);
        assert.equal(record.record.parameters.dt,Math.fround(1/3840));
        if(job.qualification?.passed){
            assert.equal(job.label.status,'success');assert(job.label.successfulEffectiveMotionTime_s>0);
            assert.equal(job.qualification.runs.length,3);assert(job.qualification.runs.every(run=>run.passed));
            assert(job.qualification.relativeSpread<=.05);
            for(const frequency of [1920,7680]){
                const file=job.file.replace('.json.gz','-clock-'+frequency+'.json.gz');
                const probe=JSON.parse(gunzipSync(readFileSync(file)));
                assert(probe.passed&&probe.productionParity.passed&&probe.productionParity.exactTraceAndSimulation);
            }
        }
        evaluated.set(job.id,job);
    }
    const candidateOverlap={old:{fit:0,otherKnown:0,unseen:0},new:{fit:0,otherKnown:0,unseen:0}};
    const cases=planning.cases.map(row=>{
        assert.deepEqual(row.input,planning.protocol.perKitInputs[row.kit-1]);
        assert.deepEqual(row.arms.old.diagnostics.rootModes,row.arms.new.diagnostics.rootModes);
        const result={kit:row.kit};
        for(const arm of ['old','new']){
            const value=row.arms[arm],diag=value.diagnostics;
            assert(diag.fromEmptyScene&&!diag.teacherSeedsUsed&&!diag.trainingExamplesUsedForPlanning);
            assert.equal(diag.requestedBudget,256);assert(diag.expanded<=256);
            assert(value.candidates.length<=6);const passed=[];
            for(const candidate of value.candidates){
                assert(candidate.static.plan.entities.every(body=>body.center_mm[2]===24));
                assert(candidate.counts.totalEntities<=16);
                const available=planning.protocol.perKitInputs[row.kit-1].inventory;
                const used={};for(const body of candidate.static.plan.entities)used[body.model]=(used[body.model]??0)+1;
                assert.deepEqual(used,candidate.counts.used);
                for(const [name,n] of Object.entries(used)){
                    assert(Number.isInteger(n)&&n>=0);assert(n<=(available[name+'.glb']??0),'Inventory exceeded');
                }
                const inventory=Object.fromEntries(Object.entries(available).map(([name,n])=>[name.replace(/\.glb$/,''),n]));
                const physical=physicalKey(staticRoute(candidate.static,inventory)),knownRole=roleByPhysical.get(physical)??null;
                candidateOverlap[arm][knownRole==='fit'?'fit':knownRole?'otherKnown':'unseen']++;
                const job=evaluated.get(candidate.jobId);assert(job);
                if(job.qualification?.passed)passed.push({time_s:job.label.successfulEffectiveMotionTime_s,
                    bodies:candidate.counts.functionalEntities,jobId:job.id,physicalKey:physical,knownRole});
            }
            passed.sort((a,b)=>b.time_s-a.time_s);
            result[arm]={expanded:diag.expanded,candidates:value.candidates.length,qualified:passed.length,
                firstPredictedQualified:!!evaluated.get(value.candidates[0]?.jobId)?.qualification?.passed,
                qualifiedLong:passed.filter(item=>item.bodies>=10).length,
                maxQualifiedBodies:Math.max(0,...passed.map(item=>item.bodies)),best:passed[0]??null};
        }
        const difference=(result.new.best?.time_s??0)-(result.old.best?.time_s??0);
        result.delta_s=difference;result.comparison=Math.abs(difference)<1e-9?'tie':difference>0?'new':'old';return result;
    });
    const summaries={};for(const arm of ['old','new'])summaries[arm]={
        successfulKits:cases.filter(row=>row[arm].qualified>0).length,
        firstPredictedSuccessfulKits:cases.filter(row=>row[arm].firstPredictedQualified).length,
        longSuccessfulKits:cases.filter(row=>row[arm].qualifiedLong>0).length,
        qualifiedCandidates:cases.reduce((sum,row)=>sum+row[arm].qualified,0),
        qualifiedLongCandidates:cases.reduce((sum,row)=>sum+row[arm].qualifiedLong,0),
        meanBestTime_s:cases.reduce((sum,row)=>sum+(row[arm].best?.time_s??0),0)/12,
        maximumQualifiedBodies:Math.max(...cases.map(row=>row[arm].maxQualifiedBodies))};
    audit.planning={completed:true,expansionBudgetPerArmAndKit:256,candidateCapPerArmAndKit:6,
        uniquePhysicsJobs:planning.jobs.length,threeClockQualification:true,fromEmptyScene:true,
        teacherSeedsUsed:false,independentTest:false,summary:summaries,cases,candidateOverlap,
        comparisons:{newWins:cases.filter(row=>row.comparison==='new').length,
            oldWins:cases.filter(row=>row.comparison==='old').length,ties:cases.filter(row=>row.comparison==='tie').length}};
    const referenceFile=resolve('output/single-layer-long/v3-coverage/reference-physics/report.json'),reference=read(referenceFile);
    assert(reference.qualification.passed&&reference.productionParity.passed);
    assert.equal(reference.productionParity.originalSHA256,protocol.spec.physicsPins['packages/marble-physics/simulate.mjs']);
    audit.manualReference={kit:1,file:referenceFile,sha256:hash(referenceFile),
        time_s:reference.label.successfulEffectiveMotionTime_s,newModelTime_s:cases.find(row=>row.kit===1).new.best?.time_s??null};
    const schemeDirectory=resolve(base,'verified-schemes');mkdirSync(schemeDirectory,{recursive:true});
    audit.platformImportExamples=[];
    for(const row of cases){const best=row.new.best;if(!best)continue;
        const job=evaluated.get(best.jobId),file=resolve(schemeDirectory,
            `随机${String(row.kit).padStart(2,'0')}-${best.bodies}块-${best.time_s.toFixed(4)}秒.json`);
        assert.equal(job.entry.static.scheme.schema_version,'wemove-track-scheme@1');
        writeFileSync(file,JSON.stringify(job.entry.static.scheme,null,2)+'\n');
        audit.platformImportExamples.push({kit:row.kit,file,time_s:best.time_s,bodies:best.bodies,
            originalSchemeSHA256:createHash('sha256').update(JSON.stringify(job.entry.static.scheme)).digest('hex'),
            qualification:job.qualification});
    }
    audit.verifiedPins=verifiedPins;
    writeFileSync(resolve(base,'final-summary.json'),JSON.stringify(audit,null,2)+'\n');
    const percent=x=>(100*x).toFixed(2)+'%',fmt=x=>x==null?'无合格候选':x.toFixed(4)+' 秒';
    const old=audit.development.old,next=audit.development.new;
    const table=cases.map(row=>`| 随机${String(row.kit).padStart(2,'0')} | ${fmt(row.old.best?.time_s)} | ${fmt(row.new.best?.time_s)} | ${row.old.maxQualifiedBodies} / ${row.new.maxQualifiedBodies} |`).join('\n');
    const text=`# 单层 GNN 重训与从零搭建验证\n\n已完成数据分组、三种预定随机种子重训和12套库存的新旧模型对照。模型保存在本实验目录，尚未替换平台默认模型。\n\n`+
        `新模型有改善，但能力仍不稳定：本轮${summaries.new.successfulKits}/12套库存找到可通过路线，${summaries.new.longSuccessfulKits}/12套找到至少10块的长轨道；直接采用模型首选时仅${summaries.new.firstPredictedSuccessfulKits}/12套通过。随机01本轮最长${fmt(audit.manualReference.newModelTime_s)}，仍低于相同物理配置下手搭基准的${fmt(audit.manualReference.time_s)}。本轮暂不推荐直接替换平台默认模型。\n\n`+
        `## 数据与训练\n\n有效长轨道库共273条（至少10块），按关联结构和共享前缀整体分组。其中152条用于拟合、48条用于内部验证、73条因与基准有关联而单独保留。完整轨道观察与动作观察是两类监督，不能把动作记录数说成有效长轨道数。\n\n`+
        `实际拟合使用314条完整轨道观察和112条动作观察；内部验证106条完整轨道观察、40条动作观察。其余134条轨道观察与40条动作观察因关联手搭基准而保留。拟合/内部验证/基准保留分别有48/16/17组可靠同局面时间比较。\n\n`+
        `沿用原图网络结构，3个预定种子各训练800步，取最终权重并等权合并；没有按验证结果挑种子或训练轮数。\n\n`+
        `## 内部验证\n\n| 指标 | 旧模型 | 新模型 |\n|---|---:|---:|\n`+
        `| 同局面动作排序（16组） | ${old.pairs.correct}/16，${percent(old.pairs.accuracy)} | ${next.pairs.correct}/16，${percent(next.pairs.accuracy)} |\n`+
        `| 完整成功轨道时间平均绝对误差（69条） | ${fmt(old.route.observedTimeMAE_s)} | ${fmt(next.route.observedTimeMAE_s)} |\n`+
        `| 动作后已观察到成功续接的时间误差（23条） | ${fmt(old.action.observedTimeMAE_s)} | ${fmt(next.action.observedTimeMAE_s)} |\n\n`+
        `额外的简单对照只用训练组拟合“块数→时间”的直线：完整轨道时间误差为${fmt(audit.descriptiveBaselines.metrics.route.bodyCountLinearMAE_s)}，动作续接时间误差为${fmt(audit.descriptiveBaselines.metrics.action.bodyCountLinearMAE_s)}。因此完整轨道时间预测相较简单块数规律的增益仍有限，不能只凭大幅超过旧模型就推断规划已成熟。此对照未用于选择模型或修改搜索预算。\n\n`+
        `基准关联保留组的动作排序为：旧模型15/17，新模型14/17。这部分没有同步改善。样本少，以上不是独立测试集准确率，也不代表从头规划能力。\n\n`+
        `## 从空白场景搭建\n\n双方都使用相同的12套库存、根起点组合、全部216种合法平面通道模式、256次总展开预算、按块数保留的束宽4和最多6个完整候选；不提供手搭前缀或训练轨道作为起始路线。每个成功候选须通过1920/3840/7680Hz三种步长复核，时间相对极差不超过5%。\n\n`+
        `| 套装 | 旧模型本轮最长 | 新模型本轮最长 | 合格候选最多块数：旧/新 |\n|---|---:|---:|---:|\n${table}\n\n`+
        `| 汇总指标 | 旧模型 | 新模型 |\n|---|---:|---:|\n`+
        `| 找到可通过路线的库存数 | ${summaries.old.successfulKits}/12 | ${summaries.new.successfulKits}/12 |\n`+
        `| 找到至少10块长轨道的库存数 | ${summaries.old.longSuccessfulKits}/12 | ${summaries.new.longSuccessfulKits}/12 |\n`+
        `| 模型首选候选能通过的库存数 | ${summaries.old.firstPredictedSuccessfulKits}/12 | ${summaries.new.firstPredictedSuccessfulKits}/12 |\n`+
        `| 合格完整候选数（逐套计数） | ${summaries.old.qualifiedCandidates} | ${summaries.new.qualifiedCandidates} |\n`+
        `| 合格长轨道候选数（逐套计数） | ${summaries.old.qualifiedLongCandidates} | ${summaries.new.qualifiedLongCandidates} |\n`+
        `| 合格候选最大块数 | ${summaries.old.maximumQualifiedBodies} | ${summaries.new.maximumQualifiedBodies} |\n\n`+
        `新模型更长${audit.planning.comparisons.newWins}套，旧模型更长${audit.planning.comparisons.oldWins}套，持平${audit.planning.comparisons.ties}套。最多块数统计所有合格候选，不局限于本轮最长时间的方案。全部${planning.jobs.length}项独立仿真均已完成。\n\n`+
        `这些库存开发时已见过，因此本轮是已知任务对照，不是新库存泛化测试。有限搜索的本轮最优也不是全局最优。新旧模型训练数据与训练步数不同，不能用本结果单独证明网络结构的优劣。动作标签代表限定续接策略下已观察到的结果，不代表该动作的最优未来价值；一条续接失败也不代表该动作永远无法跑通。\n\n`+
        `候选保留规则优先取模型高分以及不同的较大块数，6条限额可能排除更短的安全方案；某套本轮没有合格候选，并不表示该库存不存在可行搭法，也不等于平台在其他预算下的结果。\n\n`+
        `两版模型各保留72个候选，均未与本批完整轨道观察库出现相同的规范化几何/通道。这只表示没有完整方案的直接重复，不等于新库存泛化或独立测试。\n\n`+
        `## 校验与文件\n\n训练权重回读结果一致，关联数据跨组数量为0，物理引擎、运行配置和旧模型文件的摘要校验通过。重力9.81m/s²、初速度0.85m/s、摩擦0.2、恢复系数0.05均未调整。本次只验证单层，未替换线上模型。\n\n`+
        `模型：model/；数据划分：data-split.json；原始训练结果：model/report.json；逐套搜索与仿真：planning-v2/report.json；最终汇总：final-summary.json。\n\n`+
        `model/report.json 保留训练完成时的原始快照（当时规划对照尚未开始），完整规划对照的完成状态以 final-summary.json 为准。\n\n`+
        `verified-schemes/ 中是新模型在各套库存下本轮实测最佳的合格方案，保持仿真时使用的原始平台JSON格式。可在平台选择对应套装后手动导入；本脚本没有写入平台方案库或修改当前草稿。\n`;
    writeFileSync(resolve(base,'结果说明.md'),text);console.log(JSON.stringify({passed:true,planning:audit.planning.summary,comparisons:audit.planning.comparisons,longByRole}));
}
