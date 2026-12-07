import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory = resolve('output/gnn-fair-root-search/v1'), oldDirectory = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file));
const unzip = file => JSON.parse(gunzipSync(readFileSync(file)));
const report = read(resolve(directory, 'report.json')), baseline = read(resolve(oldDirectory, 'report.json'));
assert(report.completed && report.kits.length === 12 && Object.keys(report.cases).length === 14);
const runtimeFile = resolve('algorithms/track_gnn/runtime-manifest.json');
assert.equal(sha(readFileSync(runtimeFile)), report.protocol.runtimeSHA256);
for (const [file, pin] of Object.entries(read(runtimeFile).entries))
    assert.equal(sha(readFileSync(resolve('algorithms/track_gnn', file))), pin.sha256);
for (const [file, hash] of Object.entries(report.protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
for (const [file, hash] of Object.entries(report.protocol.modelPins))
    assert.equal(sha(readFileSync(resolve(baseline.protocol.modelDirectory, file))), hash);
assert.equal(sha(readFileSync(resolve(oldDirectory, 'report.json'))), report.protocol.baselineReportSHA256);
const sourcePins = Object.fromEntries(['scripts/evaluate_gnn_fair_roots.mjs', 'scripts/lib/gnn-fair-root-search.mjs']
    .map(file => [file, sha(readFileSync(file))]));
let checked = 0;
for (const [name, result] of Object.entries(report.cases)) {
    const design = read(resolve(directory, name, 'design.json'));
    assert.deepEqual(design.sourcePins, sourcePins);
    assert.deepEqual(design.input, result.input);
    const old = read(resolve(oldDirectory, 'kit-' + String(result.kit).padStart(2, '0'), 'all/design.json'));
    assert.deepEqual(design.diagnostics.rootTrials, old.diagnostics.rootTrials);
    assert.equal(design.environmentHash, old.environmentHash);
    assert.equal(result.counts.modePruned, 0);
    assert(result.counts.expanded <= result.input.budget);
    assert.equal(result.candidateCount, design.entries.length);
    if (result.arm === 'fair') {
        assert(design.diagnostics.frontierEnabledFromFirstExpansion);
        assert(design.diagnostics.activeRootExpansionSpread <= 1);
        if (result.input.budget >= design.diagnostics.recommendedBudget)
            assert(design.diagnostics.rootAllocation.filter(row => row.hasFrontier).every(row => row.expanded >= 16));
        const evidence = unzip(resolve(directory, name, 'search-evidence.json.gz'));
        assert.equal(evidence.diagnostics.version, 'early-depth-diverse-fair-roots-v1');
        assert(evidence.searches.every(search => search.counts.modePruned === 0
            && Object.values(search.frontier.retainedByCount).every(count => count <= result.input.beamWidth)));
    }
    for (const entry of design.entries) {
        assert(entry.static.plan.entities.length <= 16);
        const actual = {};
        for (const entity of entry.static.plan.entities) actual[entity.model] = (actual[entity.model] ?? 0) + 1;
        assert(Object.entries(actual).every(([model, n]) => n <= result.input.inventory[model + '.glb']));
        const row = result.physical.find(row => row.candidateId === entry.candidateId);
        assert(row);
        const value = unzip(row.evidenceFile);
        assert.equal(stable(value.entry.static), stable(entry.static));
        assert.deepEqual(value.physicsPins, report.protocol.physicsPins);
        assert(value.productionParity.passed);
        assert.deepEqual(value.label, row.label);
        if (row.label.status === 'success') assert.equal(row.label.reason, 'all-declared-input-output-gates-and-native-MK');
        checked++;
    }
    const passed = result.physical.filter(row => row.label.status === 'success');
    assert.equal(result.successCount, passed.length);
    assert.equal(result.bestTime_s, passed.length ? Math.max(...passed.map(row => row.label.successfulEffectiveMotionTime_s)) : null);
    assert.equal(result.maximumSuccessfulFunctional, Math.max(0, ...passed.map(row => row.functional)));
    const best = passed.find(row => row.label.successfulEffectiveMotionTime_s === result.bestTime_s);
    if (best) {
        const entry = design.entries.find(entry => entry.candidateId === best.candidateId);
        writeFileSync(resolve(directory, name, 'best-scheme.json'), JSON.stringify(entry.static.scheme, null, 2) + '\n');
    }
}
const trace = read(resolve(directory, 'manual-branch-trace.json'));
assert.deepEqual(Object.keys(trace.cases).sort(), ['fair-256-01', 'fair-64-01', 'legacy-256-01', 'legacy-64-01'].sort());
for (const value of Object.values(trace.cases)) {
    assert.equal(sha(readFileSync(value.file)), value.sha256);
    assert(value.roots.every(root => root.seedPrefixKeyMatched));
}
assert.equal(trace.cases['legacy-64-01'].roots[0].steps[0].reason, 'beam-pruned-later');
for (const name of ['fair-64-01', 'fair-256-01']) assert.equal(trace.cases[name].roots[0].steps[0].reason, 'expanded');
const ranks = read(resolve(directory, 'conditional-action-ranks.json'));
assert(ranks.suppliedPrefixes && !ranks.autonomousRun && !ranks.trainingDataWritten);
assert.equal(ranks.manualSHA256, trace.manualSHA256);
assert.equal(ranks.steps.length, 10);
assert.equal(ranks.steps[0].targetRank, trace.cases['fair-64-01'].roots[0].steps[0].siblingRank);
assert.equal(ranks.steps[1].targetRank, trace.cases['fair-256-01'].roots[0].firstLoss.siblingRank);
const reference = read(resolve(directory, 'manual-auto-root-reference.json'));
assert(reference.referenceOnly && !reference.generatedAutonomously && !reference.trainingDataWritten);
assert.equal(reference.manualSHA256, trace.manualSHA256);
assert.equal(sha(readFileSync(reference.rawFile)), reference.rawSHA256);
const referenceRaw = unzip(reference.rawFile);
assert.deepEqual(referenceRaw.physicsPins, report.protocol.physicsPins);
assert(referenceRaw.productionParity.passed && reference.generatorClosureAccepted);
assert.deepEqual(referenceRaw.label, reference.label);
assert.equal(reference.label.status, 'success');
const {name: exportedName, description: exportedDescription, ...exportedReference} = read(resolve(directory, 'manual-auto-root-reference-scheme.json'));
const {name: originalName, description: originalDescription, ...originalReference} = referenceRaw.entry.static.scheme;
assert.deepEqual(exportedReference, originalReference);
const targetAudit = read(resolve(directory, 'model-target-audit.json'));
assert.equal(sha(readFileSync(targetAudit.modelProtocol)), targetAudit.protocolSHA256);
assert.equal(sha(readFileSync(targetAudit.inferenceSource)), targetAudit.inferenceSHA256);
const validation = {passed: true, cases: 14, kits: 12, physicalRecordsChecked: checked,
    sourcePins, executionRuntimeSHA256: report.protocol.runtimeSHA256, weightsAndPhysicsUnchanged: true,
    independentRootBudgetsVerified: true, requestedBudgetNeverExceeded: true,
    firstManualBranchNowExpanded: true, inventoryAndSupportChecked: true,
    nativeParityAndOrderedLabelsVerified: true, conditionalRanksVerifiedSeparately: true,
    manualReferencePassedButExcludedFromSearchStatistics: true, threeFrequencyAdmission: false,
    checkedAt: new Date().toISOString()};
writeFileSync(resolve(directory, 'validation.json'), JSON.stringify(validation, null, 2) + '\n');
const f = n => n == null ? '—' : (n + Number.EPSILON).toFixed(3);
const ties = 12 - report.better - report.worse;
const control = [
    {name: '旧调度 / 64', value: baseline.kits[0].all, trace: trace.cases['legacy-64-01'].roots[0]},
    ...['fair-64-01', 'legacy-256-01', 'fair-256-01'].map(name => ({name, value: report.cases[name], trace: trace.cases[name].roots[0]}))
];
const controlTable = control.map(row => `| ${row.name} | ${f(row.value.bestTime_s)} | ${row.value.maximumSuccessfulFunctional} | ${row.trace.expanded} | ${row.trace.steps[0].reason === 'expanded' ? '已展开' : '被淘汰'} |`).join('\n');
const table = report.kits.map(row => `| 随机${String(row.kit).padStart(2, '0')} | ${f(row.old64.bestTime_s)} | ${f(row.fair256.bestTime_s)} | ${row.old64.maximumSuccessfulFunctional} | ${row.fair256.maximumSuccessfulFunctional} | [JSON](<${resolve(directory, 'fair-256-' + String(row.kit).padStart(2, '0'), 'best-scheme.json').replaceAll('\\', '/')}>) |`).join('\n');
const defaultMean = baseline.kits.reduce((sum, row) => sum + (row.old.bestTime_s ?? 0), 0) / 12;
const loss = trace.cases['fair-256-01'].roots[0].firstLoss;
const traceText = loss ? `手工路线仍在${loss.parentVisits}块前缀后的${loss.nextModel}号放法丢失，该放法在${loss.siblingCount}个合法下一步中排第${loss.siblingRank}，原因是${loss.reason}。`
    : '完整非终点前缀已经得到实际搜索记录支持，MK终点仍须按对应候选的物理标签确认。';
const rankText = `另行人工提供10个正确前缀进行评分诊断，目标放法的局部名次依次为${ranks.steps.map(step => step.targetRank).join('、')}。其中${ranks.steps.filter(step => step.targetRank > 4).length}步超出束宽4，${ranks.steps.filter(step => step.targetRank > 8).length}步超出束宽8。` +
    (ranks.beam8InsufficientEvenWithinSiblings ? '因此仅把束宽改成8也不足以确保恢复该路线。' : '是否扩大束宽能恢复该路线仍须自主搜索验证。') +
    '这些是人工前缀下的局部候选评分，不是自动规划记录或独立测试；排在束宽内也不保证能抵挡其他父分支的竞争。';
const text = `# 从第一步保留分支与均衡起点预算\n\n12套库存和随机01同预算对照全部完成。\n\n` +
    `## 改动\n\n从第一次展开就按实际通行实体数分别保留分支，并轮流展开这些组；把机会分给已展开次数最少、仍有分支的起点，避免某个起点持续独占计算。所有合法对齐动作继续交给同一GNN评分。库存、支撑、通道、接缝、净空、终点规则和候选保留槽位保持原规则。\n\n` +
    `本轮12套主测试显式把预算从64提高到256，束宽仍为4。每个活跃起点至少获得16次展开机会，已无可展开分支的起点会释放额度。预算是硬上限，不会由后台悄悄提高。16次是机会分配建议，不保证能走到16块，也不保证找出最长路线。\n\n` +
    `模型权重未重训。重力9.81 m/s²、初速度0.85 m/s、摩擦0.2、恢复系数0.05及原平台引擎保持不变。各起点和各库存的独立生成工作可并行，物理复核串行，未改每条模型请求的内容。\n\n` +
    `## 随机01同预算对照\n\n| 搜索 | 最好成功时间/秒 | 最大成功通行块数 | 手工对应起点展开次数 | 首个正确9号分支 |\n| --- | ---: | ---: | ---: | --- |\n${controlTable}\n\n` +
    `原先首个9号分支排第2，未展开就被其他长度的高分分支挤掉。新版即使总预算只有64次，也让它获得了真实展开。${traceText}手工轨道只在运行结束后用于匹配分支，没有注入搜索。匹配采用自动选中起点的朝向，与原朝向评分不应混用。\n\n${rankText}\n\n` +
    `另做人工参考复核，将手工路线的11块非终点积木整体转到自动起点朝向，再调用原生成器的封口逻辑放置MK。12块方案合法，按同一物理参数完整通过，用时${f(reference.label.successfulEffectiveMotionTime_s)}秒，原生轨迹一致性通过。它明确证明当前规则和物理环境容纳这条长路线。该人工参考没有计入自主生成数量、最佳时间或训练集，JSON见manual-auto-root-reference-scheme.json。\n\n` +
    `## 12套主测试\n\n旧全量动作调度64次预算，每套最好成功时间平均${f(report.aggregate.old64.meanBestTime_s)}秒；新调度256次预算平均${f(report.aggregate.fair256.meanBestTime_s)}秒。提升${report.better}套，下降${report.worse}套，持平${ties}套。两组完整通过的最大通行积木数分别为${report.aggregate.old64.maximumSuccessfulFunctional}和${report.aggregate.fair256.maximumSuccessfulFunctional}块。\n\n` +
    `| 套装 | 旧全量调度64 / 秒 | 新调度256 / 秒 | 旧最大成功通行块数 | 新最大成功通行块数 | 本轮最佳方案 |\n| --- | ---: | ---: | ---: | ---: | --- |\n${table}\n\n` +
    `新调度主测试${report.aggregate.fair256.successCount}/${report.aggregate.fair256.candidateCount}条保留候选完整按序通过。最大块数包含MK，未通行的支撑不计入通行块数，同一实体被复用只计一次。物理用时统计到有效到达，排除终点后的回放。\n\n` +
    `网页原默认筛选版64次预算的历史同批平均为${f(defaultMean)}秒，和上述“旧全量调度”不同。本报告没有把不同版本混称为同一个基线。\n\n` +
    `## 结论边界\n\n主测试同时修改调度与预算，不能把全部变化都归因于调度。同预算的因果对照只覆盖随机01。最终只比较本轮保留候选，不是全局最长，也不是独立泛化准确率。本轮标签通过原生平台轨迹一致性与按序通行检查，未新增三频稳定性训练入库或实物验证。多层自然下落接收仍在后续范围。\n\n` +
    `当前冻结模型的训练协议把动作时长标签定义为“已观察到的一次完整续接用时”，并未提供该动作未来可实现的最优时长；推理仍按成功分数乘以这一预测时长排序。这是启发式价值分数，不是最优后续价值的证明。源码和协议指纹见model-target-audit.json。后续应验证续接价值评估与候选回补机制，不能只靠继续提高展开预算。\n\n` +
    `本轮搜索修正保留为实验入口，网页默认搜索未切换。实际结果、逐候选标签和统计见report.json；手工分支证据见manual-branch-trace.json；指纹、库存、预算、原生轨迹核对见validation.json。每个fair-256-XX目录下的best-scheme.json是该套本轮有效候选中时间最长者，可在平台选择对应套装后导入；方案本身未附带套装绑定数据。\n`;
writeFileSync(resolve(directory, '验收报告.md'), text);
console.log(JSON.stringify({passed: true, physicalRecordsChecked: checked, aggregate: report.aggregate,
    better: report.better, worse: report.worse, ties, manualFirstLoss: loss,
    report: resolve(directory, '验收报告.md')}, null, 2));
