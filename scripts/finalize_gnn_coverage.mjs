import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, readdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {retainCoverageResult} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v10.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const directory = resolve('output/gnn-coverage-search/v1');
const report = read(resolve(directory, 'report.json')), protocol = read(resolve(directory, 'protocol.json'));
assert(report.completed && report.kits.length === 12);
assert.deepEqual(report.protocol, protocol);
assert.equal(report.allAlignedModesCovered, true);
for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
const moduleRoot = resolve('algorithms/track_gnn'), manifestFile = resolve(moduleRoot, 'runtime-manifest.json');
assert.equal(sha(readFileSync(manifestFile)), protocol.runtimeManifestSHA256);
const manifest = read(manifestFile);
for (const [file, pin] of Object.entries(manifest.entries))
    assert.equal(sha(readFileSync(resolve(moduleRoot, file))), pin.sha256, file);
for (const file of ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'])
    assert.equal(sha(readFileSync(file)), protocol.physicsSHA256);
const testLog = readFileSync(resolve(directory, 'node-tests.log'), 'utf8');
assert(/^# fail 0$/m.test(testLog));
const testsPassed = Number(testLog.match(/^# pass (\d+)$/m)[1]);
const failureReasons = {}, longRows = [], candidateRows = [], recordPins = {};
for (const row of report.kits) {
    const folder = resolve(directory, 'kit-' + String(row.kitNumber).padStart(2, '0'));
    const design = read(resolve(folder, 'design.json'));
    assert.deepEqual(design.input, row.input);
    assert.equal(design.modelManifestSHA256, protocol.modelManifestSHA256);
    const raw = JSON.parse(gunzipSync(readFileSync(resolve(folder, 'search-evidence.json.gz'))));
    assert.equal(raw.diagnostics.expanded, row.expanded);
    assert.equal(raw.searches.reduce((sum, search) => sum + search.counts.expanded, 0), row.expanded);
    assert(row.expanded <= protocol.budget);
    assert.equal(raw.searches.reduce((sum, search) => sum + search.counts.modePruned, 0), 0);
    for (const entry of design.entries) {
        const used = {};
        for (const entity of entry.static.plan.entities) used[entity.model] = (used[entity.model] ?? 0) + 1;
        assert(entry.static.plan.entities.length <= 16);
        for (const [name, count] of Object.entries(used)) assert(count <= row.input.inventory[name + '.glb']);
        assert.equal(entry.prediction.functionalEntities, new Set(entry.static.plan.visits.map(visit => visit.id)).size);
        const key = sha(stable(entry.static));
        const file = [resolve(directory, 'records', key + '.json.gz'),
            resolve('output/gnn-long-training/v1/comparison/records', key + '.json.gz')].find(existsSync);
        assert(file);
        const value = JSON.parse(gunzipSync(readFileSync(file)));
        assert.equal(stable(value.entry.static), stable(entry.static));
        assert.equal(value.physicsSHA256, protocol.physicsSHA256);
        assert.equal(value.productionParity.passed, true);
        const result = row.rows.find(candidate => candidate.candidateId === entry.candidateId);
        assert.deepEqual(value.label, result.label);
        recordPins[file] = sha(readFileSync(file));
    }
    for (const candidate of row.rows) {
        candidateRows.push(candidate);
        if (candidate.functional >= 10) longRows.push(candidate);
        if (candidate.label.status !== 'success') failureReasons[candidate.label.reason]
            = (failureReasons[candidate.label.reason] ?? 0) + 1;
    }
}
const parityFile = resolve(directory, 'entry-parity.json');
assert(existsSync(parityFile), 'Run the platform worker parity probe before finalizing');
const parity = read(parityFile);
assert.equal(parity.passed, true);
const sourceFiles = [...Object.keys(protocol.sourcePins),
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v9.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v9.mjs',
    'algorithms/track_gnn/scripts/run-rendered-pose3d-design-v9.mjs',
    'tests/node/gnn-coverage-search.test.cjs', 'scripts/finalize_gnn_coverage.mjs'];
const receipt = {completed: true, clientDate: protocol.clientDate, verifiedAt: new Date().toISOString(),
    searchVersion: 'all-aligned-modes-pose3d-search-v9', protocolSHA256: sha(readFileSync(resolve(directory, 'protocol.json'))),
    modelManifestSHA256: protocol.modelManifestSHA256, physicsSHA256: protocol.physicsSHA256,
    stable: report.stable, candidateOccurrences: candidateRows.length,
    longCandidateOccurrences: longRows.length,
    longSuccessOccurrences: longRows.filter(row => row.label.status === 'success').length,
    distinctLongCandidateIds: new Set(longRows.map(row => row.candidateId)).size,
    minimumLargestFunctional: Math.min(...report.kits.map(row => row.maximumFunctional)),
    maximumLargestFunctional: Math.max(...report.kits.map(row => row.maximumFunctional)),
    minimumSuccessfulFunctionalMaximum: Math.min(...report.kits.map(row => row.maximumSuccessfulFunctional)),
    maximumSuccessfulFunctionalMaximum: Math.max(...report.kits.map(row => row.maximumSuccessfulFunctional)),
    meanOldMaximumFunctional: report.meanOldMaximumFunctional, meanMaximumFunctional: report.meanMaximumFunctional,
    meanMaximumSuccessfulFunctional: report.meanMaximumSuccessfulFunctional, meanDesignTime_s: report.meanDesignTime_s,
    failureReasons, testsPassed, runtimeFilesVerified: Object.keys(manifest.entries).length,
    platformWorkerParity: parity,
    deployment: {activeModelId: manifest.modelId, evaluatedSearchVersion: 'all-aligned-modes-pose3d-search-v9',
        status: 'evaluated-experimental-entry', reason: 'This step delivers a reproducible search experiment and equal-node comparison.'},
    independentTest: false, physicalProfileChanged: false, weightsRetrained: false,
    sourcePins: Object.fromEntries(sourceFiles.map(file => [file, sha(readFileSync(file))])),
    recordPins,
    resultPins: Object.fromEntries(readdirSync(directory, {withFileTypes: true}).filter(entry => entry.isDirectory() && /^kit-\d\d$/.test(entry.name))
        .map(entry => [entry.name + '/result.json', sha(readFileSync(resolve(directory, entry.name, 'result.json')))]))};
writeFileSync(resolve(directory, 'delivery.json'), JSON.stringify(receipt, null, 2) + '\n');
const fixed = number => number.toFixed(3);
const lines = ['# 生成器朝向覆盖与搜索预算改进', '',
    '本次实现v9实验入口。对齐后的所有目录朝向进入原几何、库存、支撑和接缝检查。每个起点先展开一次，然后按层分配4次连续展开。从第一次展开就按实际通行块数分组保留中间状态，按深度推进并定期按GNN分数跨组探索。', '',
    '16块库存包含真实支撑，同一实体重复通行扣一次。根布局与支撑组合保持有限搜索。完成候选按GNN评分和通行块数保留，每层最多6条。', '',
    '## 同预算实测', '',
    '12套已知库存均从空场景搜索。新旧搜索使用同一组现用GNN权重、1～4层、总展开预算64、每组束宽4和种子20261110。所有保留候选先按3840Hz仿真，再对成功时间最高的至多4条依次检查1920/3840/7680Hz，选取完整通过且时间波动不超过5%的最长方案。', '',
    '相同节点预算下，新版会检查和评分更多朝向，计算量增加。每套搜索耗时单独记录。本轮属于已知库存上的开发对照。', '',
    '| 套装 | 旧候选最大通行块数 | 新候选最大通行块数 | 新候选通过最大通行块数 | 旧稳定时间/秒 | 新稳定时间/秒 | 搜索耗时/秒 |',
    '| --- | --- | --- | --- | --- | --- | --- |'];
for (const row of report.kits) lines.push(`| ${String(row.kitNumber).padStart(2, '0')} | ${row.oldMaximumFunctional} | ${row.maximumFunctional} | ${row.maximumSuccessfulFunctional} | ${fixed(row.oldStable.time_s)} | ${fixed(row.newStable.time_s)} | ${fixed(row.elapsed_s)} |`);
lines.push('', `12套稳定结果平均运动时间由${fixed(report.stable.meanOldTime_s)}秒变为${fixed(report.stable.meanNewTime_s)}秒。提高${report.stable.improved}套，下降${report.stable.regressed}套，持平${report.stable.tied}套。`, '',
    `保留候选的平均最大通行块数由${fixed(report.meanOldMaximumFunctional)}变为${fixed(report.meanMaximumFunctional)}。各套最长候选为${receipt.minimumLargestFunctional}～${receipt.maximumLargestFunctional}块，其中含MK终点，支撑另计。10块及以上候选出现${longRows.length}次，覆盖${receipt.distinctLongCandidateIds}个候选ID，其中默认仿真通过${receipt.longSuccessOccurrences}次。相同轨道可能出现在多套库存中。`, '',
    '## 定位结果与后续工作', '',
    '此前12号朝向被12种预筛选限额漏掉的问题已通过真实目录回归测试。12套实际搜索的modePruned均为0，长候选覆盖增加。稳定运动时间下降，动作排序与最终候选保留仍需改进。当前保留策略偏向较大的通行块数，短中长候选的名额分配需要继续验证。', '',
    `平台默认模型为${manifest.modelId}。本次v9保留为已测实验入口。接下来应使用本轮搜索访问到的前缀，对不同下一步放法获取多次稳定完成见证，训练动作排序，同时复核短中长候选的保留比例。`, '',
    `节点测试通过${testsPassed}项，原运行模块${receipt.runtimeFilesVerified}个文件校验通过。平台设计worker与离线评估的候选ID、静态方案、分数一致性已经核对。`, '',
    '重力9.81m/s²、初速度0.85m/s、摩擦0.2、恢复系数0.05和默认3840Hz。三份物理引擎文件的摘要相同。数值步长检查采用临时内存变体。', '',
    '数据明细见report.json，各套搜索轨迹和物理结果位于kit-01～kit-12及records目录。delivery.json记录源码、结果与模型摘要。');
writeFileSync(resolve(directory, '验收报告.md'), lines.join('\n') + '\n');
console.log(JSON.stringify({phase: 'initial-coverage-complete', stable: receipt.stable, testsPassed}));

const correctedDirectory = resolve('output/gnn-coverage-search/v2');
const corrected = read(resolve(correctedDirectory, 'report.json'));
assert(corrected.completed && corrected.kits.length === 12);
assert.equal(corrected.protocol.baseProtocolSHA256, receipt.protocolSHA256);
assert.equal(corrected.protocol.modelManifestSHA256, receipt.modelManifestSHA256);
for (const [file, pin] of Object.entries(corrected.protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
const correctedParity = read(resolve(correctedDirectory, 'entry-parity.json'));
assert.equal(correctedParity.passed, true);
const correctedRows = [], correctedLongRows = [];
for (const row of corrected.kits) {
    assert.equal(sha(readFileSync(row.sourceEvidenceFile)), row.sourceEvidenceSHA256);
    const raw = JSON.parse(gunzipSync(readFileSync(row.sourceEvidenceFile)));
    const projected = retainCoverageResult(raw, row.input);
    const design = read(resolve(correctedDirectory, 'kit-' + String(row.kitNumber).padStart(2, '0'), 'design.json'));
    assert.deepEqual(projected.entries.map(candidate => 'pose3d-prefix-' + candidate.key.slice(0, 24)),
        design.entries.map(candidate => candidate.candidateId));
    assert.equal(projected.diagnostics.expanded, 64);
    assert.equal(projected.diagnostics.alignedModePruned, 0);
    assert(design.entries.length <= 24);
    for (const entry of design.entries) {
        const key = sha(stable(entry.static));
        const file = [resolve(correctedDirectory, 'records', key + '.json.gz'), resolve(directory, 'records', key + '.json.gz'),
            resolve('output/gnn-long-training/v1/comparison/records', key + '.json.gz')].find(existsSync);
        assert(file);
        const value = JSON.parse(gunzipSync(readFileSync(file)));
        assert.equal(value.physicsSHA256, receipt.physicsSHA256);
        assert.equal(value.productionParity.passed, true);
        assert.equal(stable(value.entry.static), stable(entry.static));
        assert.deepEqual(value.label, row.rows.find(candidate => candidate.candidateId === entry.candidateId).label);
        recordPins[file] = sha(readFileSync(file));
    }
    correctedRows.push(...row.rows);
    correctedLongRows.push(...row.rows.filter(candidate => candidate.functional >= 10));
}
const correctedSources = [...sourceFiles,
    'scripts/evaluate_gnn_coverage_retention.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v10.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v10.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v10.mjs',
    'algorithms/track_gnn/scripts/run-rendered-pose3d-design-v10.mjs'];
const correctedReceipt = {completed: true, verifiedAt: new Date().toISOString(),
    searchVersion: 'all-aligned-modes-score-core-search-v10', testsPassed,
    stable: corrected.stable, initialCoverageReportSHA256: sha(readFileSync(resolve(directory, 'report.json'))),
    protocolSHA256: sha(readFileSync(resolve(correctedDirectory, 'protocol.json'))),
    modelManifestSHA256: receipt.modelManifestSHA256, physicsSHA256: receipt.physicsSHA256,
    candidateOccurrences: correctedRows.length, longCandidateOccurrences: correctedLongRows.length,
    distinctLongCandidateIds: new Set(correctedLongRows.map(row => row.candidateId)).size,
    longSuccessOccurrences: correctedLongRows.filter(row => row.label.status === 'success').length,
    minimumLargestFunctional: Math.min(...corrected.kits.map(row => row.maximumFunctional)),
    maximumLargestFunctional: Math.max(...corrected.kits.map(row => row.maximumFunctional)),
    maximumSuccessfulFunctional: corrected.maximumSuccessfulFunctional,
    additionalSearchExpansions: 0, additionalScoringQueries: 0,
    runtimeFilesVerified: receipt.runtimeFilesVerified, platformWorkerParity: correctedParity,
    deployment: {activeModelId: manifest.modelId, status: 'evaluated-experimental-entry',
        reason: 'The corrected twelve-kit stable-time comparison remains a development experiment.'},
    physicalProfileChanged: false, weightsRetrained: false, independentTest: false,
    sourcePins: Object.fromEntries([...new Set(correctedSources)].map(file => [file, sha(readFileSync(file))])),
    recordPins,
    resultPins: Object.fromEntries(corrected.kits.map(row => {
        const name = 'kit-' + String(row.kitNumber).padStart(2, '0') + '/result.json';
        return [name, sha(readFileSync(resolve(correctedDirectory, name)))];
    }))};
writeFileSync(resolve(correctedDirectory, 'delivery.json'), JSON.stringify(correctedReceipt, null, 2) + '\n');
const correctedLines = ['# 朝向覆盖、预算分配与候选保留验收', '',
    '已实现v10实验入口。所有对齐朝向进入原几何检查，每个起点先展开一次，再按层轮流集中深入4次。从首次展开就按通行块数保留不同长度的中间状态。', '',
    '首轮v9把多数最终名额分给较大的通行块数，挤掉部分评分较高的中等长度候选。v10恢复原有评分与不同块数的4条核心组合，再补充2种较长通行块数。每层上限仍为6条。', '',
    '## 12套库存同预算结果', '',
    '三个版本使用同一组平台现用GNN权重、16块库存、1～4层、总展开预算64、束宽4和种子20261110。v10对首轮完整搜索档案进行确定性候选保留，新增节点展开和模型评分均为0。平台worker独立重跑并逐项核对候选ID、几何和分数。', '',
    '保留候选均完成默认3840Hz仿真。每组按实测成功时间排序，最多4条依次复核1920/3840/7680Hz，取完整通过且时间相对波动不超过5%的最长结果。', '',
    '| 套装 | 原v8稳定时间/秒 | 首轮v9稳定时间/秒 | 修正v10稳定时间/秒 | 最大通行块数 | 默认仿真通过的最大通行块数 |',
    '| --- | --- | --- | --- | --- | --- |'];
for (const row of corrected.kits) correctedLines.push(`| ${String(row.kitNumber).padStart(2, '0')} | ${fixed(row.oldStable.time_s)} | ${fixed(row.initialCoverageStable.time_s)} | ${fixed(row.newStable.time_s)} | ${row.maximumFunctional} | ${row.maximumSuccessfulFunctional} |`);
correctedLines.push('', `稳定时间平均值依次为${fixed(corrected.stable.meanOldTime_s)}、${fixed(corrected.stable.meanInitialCoverageTime_s)}、${fixed(corrected.stable.meanNewTime_s)}秒。v10相对原v8提高${corrected.stable.improved}套、下降${corrected.stable.regressed}套、持平${corrected.stable.tied}套。`, '',
    `各套最大候选为${correctedReceipt.minimumLargestFunctional}～${correctedReceipt.maximumLargestFunctional}块通行实体，包含MK终点，支撑另计。10块以上候选出现${correctedLongRows.length}次，共${correctedReceipt.distinctLongCandidateIds}个候选ID，默认仿真通过${correctedReceipt.longSuccessOccurrences}次。`, '',
    '## 交付范围与后续问题', '',
    '此前12号积木所需朝向被预筛选排除的问题已有回归测试。12套实际轨迹的modePruned均为0，根布局和支撑组合仍受有限搜索约束。节点预算相同，新增朝向检查和评分增加了计算量。', '',
    `平台默认模型为${manifest.modelId}。v10作为可复现的实验入口保留。本轮仍存在动作排序和搜索路径分配问题，生成更长候选的能力已得到验证，稳定运动时间的改进尚需后续实验。`, '',
    '后续应对本轮实际访问到的前缀采集不同下一步动作的多次稳定完成见证，训练动作排序，并在同预算条件下复测。一次有限补全失败的非终点动作保留为未知。', '',
    `节点测试通过${testsPassed}项，原运行模块${receipt.runtimeFilesVerified}个文件摘要核对通过。现用GNN权重及三份物理引擎摘要均已检查。重力9.81m/s²、初速度0.85m/s、摩擦0.2、恢复系数0.05。`, '',
    '结果属于12套已知库存、单个种子上的开发验证。详细证据位于report.json、delivery.json和各kit目录。');
writeFileSync(resolve(correctedDirectory, '验收报告.md'), correctedLines.join('\n') + '\n');
console.log(JSON.stringify({phase: 'corrected-coverage-complete', stable: corrected.stable,
    longCandidates: correctedLongRows.length, longSuccesses: correctedReceipt.longSuccessOccurrences, testsPassed}));
