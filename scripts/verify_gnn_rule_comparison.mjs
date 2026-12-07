import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-rule-comparison/v1');
const baselineDirectory = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file));
const unzip = file => JSON.parse(gunzipSync(readFileSync(file)));
const report = read(resolve(directory, 'report.json'));
assert(report.completed && report.kits.length === 12);
assert.deepEqual(report.kits.map(row => row.kitNumber), Array.from({length: 12}, (_, i) => i + 1));
for (const [file, hash] of Object.entries(read(resolve(directory, 'source-pins.json')))) assert.equal(sha(readFileSync(file)), hash);
for (const [file, hash] of Object.entries(report.protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
const runtimeFile = resolve('algorithms/track_gnn/runtime-manifest.json');
assert.equal(sha(readFileSync(runtimeFile)), report.protocol.runtimeSHA256);
const runtime = read(runtimeFile);
for (const [file, pin] of Object.entries(runtime.entries)) assert.equal(sha(readFileSync(resolve('algorithms/track_gnn', file))), pin.sha256);
const prior = read(resolve(baselineDirectory, 'report.json'));
for (const [file, hash] of Object.entries(report.protocol.modelPins)) assert.equal(sha(readFileSync(resolve(prior.protocol.modelDirectory, file))), hash);
assert.equal(sha(readFileSync(resolve(baselineDirectory, 'report.json'))), report.protocol.baselineReportSHA256);

let physicalChecks = 0;
const depths = [];
for (const kit of report.kits) {
    const name = 'kit-' + String(kit.kitNumber).padStart(2, '0');
    const designs = {gnn: read(resolve(baselineDirectory, name, 'all/design.json')),
        rule: read(resolve(directory, name, 'design.json'))};
    assert.deepEqual(designs.gnn.input, designs.rule.input);
    assert.deepEqual(designs.gnn.diagnostics.rootTrials, designs.rule.diagnostics.rootTrials);
    assert.equal(designs.gnn.environmentHash, designs.rule.environmentHash);
    assert.equal(designs.rule.gnnInferenceRequests, 0);
    for (const arm of ['gnn', 'rule']) {
        const design = designs[arm], result = kit[arm];
        assert.equal(result.candidateCount, design.entries.length);
        assert.equal(result.counts.modePruned, 0);
        assert(result.counts.expanded <= kit.input.budget);
        assert.equal(result.physical.length, design.entries.length);
        for (const entry of design.entries) {
            const row = result.physical.find(row => row.candidateId === entry.candidateId);
            assert(row);
            const key = sha(stable(entry.static));
            const file = arm === 'gnn' ? resolve(baselineDirectory, 'records', key + '.json.gz') : row.evidenceFile;
            const record = unzip(file);
            assert.deepEqual(record.physicsPins, report.protocol.physicsPins);
            assert.equal(stable(record.entry.static), stable(entry.static));
            assert(record.productionParity.passed);
            assert.deepEqual(row.label, record.label);
            if (row.label.status === 'success') {
                assert.equal(row.label.reason, 'all-declared-input-output-gates-and-native-MK');
                assert(row.label.successfulEffectiveMotionTime_s > 0);
            }
            physicalChecks++;
        }
        const successful = result.physical.filter(row => row.label.status === 'success');
        assert.equal(result.successCount, successful.length);
        assert.equal(result.bestTime_s, successful.length ? Math.max(...successful.map(row => row.label.successfulEffectiveMotionTime_s)) : null);
        const file = arm === 'gnn' ? resolve(baselineDirectory, name, 'all/search-evidence.json.gz') : resolve(directory, name, 'search-evidence.json.gz');
        const evidence = unzip(file);
        assert(evidence.searches.every(search => search.counts.modePruned === 0));
        depths.push({kit: kit.kitNumber, arm, baselineExpanded: evidence.diagnostics.baselineExpanded,
            continuationExpanded: evidence.diagnostics.continuation.expanded,
            roots: evidence.searches.map(search => ({layers: search.layers, rootIndex: search.rootIndex,
                expanded: search.counts.expanded, maximumExpandedVisits: Math.max(0, ...search.events.map(event => event.visits))}))});
    }
}
const trace = read(resolve(directory, 'manual-branch-trace.json'));
for (const arm of Object.values(trace.arms)) {
    assert.equal(sha(readFileSync(arm.evidenceFile)), arm.sha256);
    assert(arm.roots.every(root => root.seedPrefixKeyMatched));
}
assert.equal(trace.arms.gnn.roots[0].firstLoss.reason, 'beam-pruned-at-later-expansion');
assert.equal(trace.arms.gnn.roots[0].firstLoss.siblingRank, 2);
assert.equal(trace.arms.gnn.roots[0].firstLoss.droppedAt, 4);
assert.equal(trace.arms.rule.roots[0].firstLoss.reason, 'beam-pruned-immediately');
assert.equal(trace.arms.gnn.roots[0].minimumExpansionsForExactManualNonterminalSequence, 10);
assert.equal(trace.arms.gnn.roots[0].actualSearchExpanded, 5);
const validation = {passed: true, kits: 12, arms: 2, physicalChecks, runtimeFiles: Object.keys(runtime.entries).length,
    rootTrialsEqual: true, inputsEqual: true, noPreScoreModeTruncation: true, ruleInferenceRequests: 0,
    nativeProductionParityPassed: true, orderedSuccessLabelsVerified: true,
    weightsAndPhysicsUnchanged: true, runtimeUnchanged: true,
    manualBranchTraceVerified: true, trainingAdmissionClaimed: false, globalOptimalityClaimed: false,
    ruleTerminalDefinition: {sideMK: 'registered terminal witness length', topMK: 'fixed 32 mm terminal scoring term'},
    checkedAt: new Date().toISOString(), depths};
writeFileSync(resolve(directory, 'validation.json'), JSON.stringify(validation, null, 2) + '\n');

const f = n => n == null ? '—' : (n + Number.EPSILON).toFixed(3);
const tied = report.kits.length - report.ruleBetter - report.gnnBetter;
const table = report.kits.map(row => `| 随机${String(row.kitNumber).padStart(2, '0')} | ${f(row.gnn.bestTime_s)} | ${f(row.rule.bestTime_s)} | ${row.gnn.successCount}/${row.gnn.candidateCount} | ${row.rule.successCount}/${row.rule.candidateCount} |`).join('\n');
const text = `# 规则搜索与GNN搜索同条件对照\n\n日期为2026年11月19日。12套库存全部完成，物理标签与原生平台轨迹一致性检查通过。\n\n` +
    `两组均采用取消动作数量截断后的生成器，1～4层、总展开预算64、束宽4、种子20261110，库存含支撑共16块。GNN组复用上一步已保存且已核对源码、模型和物理指纹的全动作验证版结果。它不是网页默认的旧筛选版。规则组只把评分改为已经过通道的几何长度，评分期间不调用GNN推理。\n\n` +
    `规则分数是排序用的几何代理量，不是运动时间。非终点采用注册通道折线长度，MK侧口采用注册终点路径长度，MK顶口使用固定32 mm终点项。支撑不贡献长度，同一实体的不同通道被复用时按实际访问累计。\n\n` +
    `重力9.81 m/s²，初速度0.85 m/s，摩擦0.2，恢复系数0.05。物理成功要求按序通过声明通道并到达原生MK终点。运动时间统计到有效到达，不包含到达后的回放。\n\n` +
    `## 结果\n\nGNN组每套最优成功时间的平均值为${f(report.aggregate.gnn.meanBestTime_s)}秒，规则组为${f(report.aggregate.rule.meanBestTime_s)}秒。GNN胜${report.gnnBetter}套，规则胜${report.ruleBetter}套，持平${tied}套。\n\n` +
    `GNN组${report.aggregate.gnn.passed}/${report.aggregate.gnn.candidates}条保留候选完整通过，规则组${report.aggregate.rule.passed}/${report.aggregate.rule.candidates}条。完整通过的最大实际通行积木数分别为${report.aggregate.gnn.maximumSuccessfulFunctional}块和${report.aggregate.rule.maximumSuccessfulFunctional}块，包含MK，不包含未通行支撑，复用同一实体只计一次。两组均未找回用户的12块手工路线。\n\n` +
    `| 套装 | GNN最好时间/秒 | 规则最好时间/秒 | GNN通过/保留 | 规则通过/保留 |\n| --- | ---: | ---: | ---: | ---: |\n${table}\n\n` +
    `## 手工路线的实际分支去向\n\n把用户单层路线整体绕竖轴旋转到自动搜索选中的10号起点后，首个状态指纹与真实搜索记录完全一致。没有把手工方案注入搜索。\n\n` +
    `GNN在58个合法下一步中，把手工路线的首个9号放法排第2并保留。但搜索先持续扩展分数最高的另一分支，到该起点的第4次展开时，4个更高分的5段前缀占满全局束，9号分支尚未被展开就被删除。这是自动选中起点朝向的实际评分，不能与原朝向的人工逐前缀打分直接混用。\n\n` +
    `规则组有6个下一步的几何长度更高，44个包括目标在内的放法长度同分。按既定状态指纹打破同分后，目标排第48，在第一次展开后被淘汰。单纯按几何长度排序也无法保护该成功分支。\n\n` +
    `另外，该起点两组实际都只展开5次。精确重建手工路线的11块非终点积木需要至少10次连续正确展开，然后接MK。这是在不走错任何一步时的下界。当前分配本身不足。\n\n` +
    `现有搜索先运行最多64次的旧全局束阶段，之后才启用按已通行实体数保留分支的策略。总预算只有64时，新策略只能获得少量剩余额度，已经丢掉的分支无法恢复。\n\n` +
    `## 下一步\n\n先调整搜索调度，从第一步就保留不同搭建深度的分支并轮流展开，让一条高分分支不能在其他分支被尝试前挤掉它们；同时为每个实际起点分配足够的连续搭建深度。继续使用这12套库存、相同物理参数和固定模型做验证，再决定是否需要重训。两层手工方案中的自然下落接收规则仍需另行实现和验证。\n\n` +
    `## 范围\n\n这是单个种子、有限预算下的诊断对照，不能证明全局最长，也不能将结果解释为独立泛化准确率。物理标签来自默认仿真频率，没有新增三频稳定性验收或训练入库。仅对最终保留候选做物理比较，搜索过程的所有完成候选尚未全部仿真。\n\n` +
    `规则组平均搜索时间${f(report.aggregate.rule.meanSearchTime_s)}秒，GNN组为${f(report.aggregate.gnn.meanSearchTime_s)}秒。两组均包含共同的模型进程初始化，GNN时间来自上一步运行，以上耗时仅作记录，不作为严格性能基准。\n\n` +
    `本轮没有重训权重、修改物理参数或替换网页默认模型。原始结果见report.json，分支去向见manual-branch-trace.json，完整检查见validation.json。\n`;
writeFileSync(resolve(directory, '验收报告.md'), text);
console.log(JSON.stringify({passed: true, kits: 12, physicalChecks, aggregate: report.aggregate,
    gnnBetter: report.gnnBetter, ruleBetter: report.ruleBetter, tied,
    report: resolve(directory, '验收报告.md')}, null, 2));
