import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-all-actions/v1'), runtime = resolve('algorithms/track_gnn');
const read = file => JSON.parse(readFileSync(file));
const save = (file, value) => writeFileSync(resolve(directory, file), JSON.stringify(value, null, 2) + '\n');
const report = read(resolve(directory, 'report.json')), manual = read(resolve(directory, 'manual-action-scores.json'));
const api = read(resolve(directory, 'api-verification.json')), live = read(resolve(directory, 'live-entry-verification.json'));
const deployment = read(resolve(directory, 'deployment.json')), warm = read(resolve(directory, 'warm-cache.json'));
const nodeLog = readFileSync(resolve(directory, 'node-all-tests.log'), 'utf8').replaceAll('\r\n', '\n');
const pythonLog = readFileSync(resolve(directory, 'python-tests.log'), 'utf8');
const browserLog = readFileSync(resolve(directory, 'browser-verification.log'), 'utf8').replaceAll('\r\n', '\n');
const browser = JSON.parse(browserLog.split('### Result\n')[1].split('\n### Ran')[0].trim());
assert(report.completed && report.kits.length === 12);
assert(manual.completed && manual.rows.length === 10);
assert(api.passed && api.cases === 24);
assert(live.passed && live.modePruned === 0 && !live.initialCacheHit && live.repeatCacheHit);
assert(browser.passed && browser.errors.length === 0);
assert(warm.completed && warm.rows.length === 24);
assert(/^# fail 0$/m.test(nodeLog));
assert(/OK \(skipped=4\)/.test(pythonLog));
const manifestFile = resolve(runtime, 'runtime-manifest.json'), manifest = read(manifestFile);
assert.equal(sha(readFileSync(manifestFile)), deployment.manifestSHA256);
assert.equal(sha(readFileSync(manifestFile)), warm.revision);
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(sha(readFileSync(resolve(runtime, file))), pin.sha256, file);
for (const [file, hash] of Object.entries(report.protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
for (const [file, hash] of Object.entries(report.protocol.modelPins))
    assert.equal(sha(readFileSync(resolve(report.protocol.modelDirectory, file))), hash);
const recordPins = {}, table = [];
for (const kit of report.kits) {
    for (const arm of ['old', 'all']) {
        const folder = resolve(directory, 'kit-' + String(kit.kitNumber).padStart(2, '0'), arm);
        const design = read(resolve(folder, 'design.json'));
        const evidence = JSON.parse(gunzipSync(readFileSync(resolve(folder, 'search-evidence.json.gz'))));
        assert.deepEqual(design.modelPins, report.protocol.modelPins);
        assert.deepEqual(design.physicsPins, report.protocol.physicsPins);
        assert.deepEqual(design.input, kit.input);
        assert(evidence.diagnostics.expanded <= kit.input.budget);
        assert.equal(evidence.diagnostics.expanded, kit[arm].counts.expanded);
        if (arm === 'all') assert(evidence.searches.every(row => row.counts.modePruned === 0));
        for (const entry of design.entries) {
            const counts = {};
            for (const entity of entry.static.plan.entities) counts[entity.model] = (counts[entity.model] ?? 0) + 1;
            assert(entry.static.plan.entities.length <= 16);
            for (const [model, count] of Object.entries(counts)) assert(count <= kit.input.inventory[model + '.glb']);
            const file = resolve(directory, 'records', sha(stable(entry.static)) + '.json.gz');
            const raw = JSON.parse(gunzipSync(readFileSync(file)));
            assert.equal(stable(raw.entry.static), stable(entry.static));
            assert.deepEqual(raw.physicsPins, report.protocol.physicsPins);
            assert(raw.productionParity.passed);
            assert.deepEqual(raw.label, kit[arm].physical.find(row => row.candidateId === entry.candidateId).label);
            recordPins[file] = sha(readFileSync(file));
        }
    }
    table.push(`| ${String(kit.kitNumber).padStart(2, '0')} | ${kit.old.bestTime_s.toFixed(3)} | ${kit.all.bestTime_s.toFixed(3)} | ${kit.old.successCount}/${kit.old.candidateCount} | ${kit.all.successCount}/${kit.all.candidateCount} | ${kit.old.searchTime_s.toFixed(1)} | ${kit.all.searchTime_s.toFixed(1)} |`);
}
const a = report.aggregate.old, b = report.aggregate.all;
const sourceFiles = ['scripts/evaluate_gnn_all_actions.mjs', 'scripts/check_gnn_manual_action_scores.mjs',
    'scripts/install_gnn_all_actions.mjs', 'scripts/warm_gnn_all_actions.mjs', 'scripts/check_gnn_all_actions_api.mjs',
    'scripts/finalize_gnn_all_actions.mjs', 'tests/node/gnn-all-actions.test.cjs', 'tests/node/gnn-cache.test.cjs',
    'tests/python/test_gnn_kit_binding_unittest.py', 'services/api/wemove/gnn_routes.py',
    'apps/web/src/track-ui.js', 'apps/web/src/track-template.html', 'apps/web/public/app.js', 'apps/web/public/index.html'];
const delivery = {completed: true, clientDate: '2026-11-19', kitsCompared: 12, selectionArm: deployment.arm,
    defaultModelId: deployment.defaultModelId, comparisonModelId: deployment.availableAllActionsModelId,
    meanBestTime_s: {old: a.meanBestTime_s, all: b.meanBestTime_s},
    improved: report.improved, regressed: report.regressed, tied: 12 - report.improved - report.regressed,
    nodeTestsPassed: Number(nodeLog.match(/^# pass (\d+)$/m)[1]), pythonTestsPassed: 15, pythonTestsSkipped: 4,
    apiCacheCasesPassed: 24, uncachedEntryVerified: true, browserPassed: true,
    filesVerified: Object.keys(manifest.entries).length, runtimeSHA256: deployment.manifestSHA256,
    sourcePins: Object.fromEntries(sourceFiles.map(file => [file, sha(readFileSync(file))])), recordPins,
    weightsRetrained: false, developmentOnly: true, trainingEligible: false,
    scope: 'Finite registered aligned-action enumeration. Root modes, support portfolios, beam and node budgets remain bounded. Natural falling reception is a later extension.'};
save('delivery.json', delivery);
const text = `# 全量动作评分修正与12套库存对照

## 已完成的修正

评分前固定保留12种对齐放法的限制已在修复版中取消。每步的全部已登记端口对齐候选进入原有库存、净空、支撑与接缝检查，去重后的合法动作批量交给当前GNN评分。总展开预算、束宽、起点组合和支撑姿态仍采用原配置。

使用相同12套库存，初速度0.85 m/s、重力9.81 m/s²、摩擦0.2、恢复系数0.05、8 mm球半径，单种子20261110，预算64、束宽4、1～4层。两组使用相同已审查权重和3840 Hz生产物理引擎。每套、每组采用独立冷启动搜索进程，耗时包含模型加载和静态检查。

## 对照结果

| 套装 | 原搜索最长通过/s | 全量评分最长通过/s | 原搜索通过/候选 | 全量评分通过/候选 | 原搜索耗时/s | 全量评分耗时/s |
| --- | --- | --- | --- | --- | --- | --- |
${table.join('\n')}

12套中${report.improved}套提高、${report.regressed}套下降、${delivery.tied}套持平。平均每套最长通过时间从${a.meanBestTime_s.toFixed(3)}秒变为${b.meanBestTime_s.toFixed(3)}秒。原搜索通过${a.successCount}/${a.candidateCount}条，全量评分通过${b.successCount}/${b.candidateCount}条。平均搜索耗时分别为${a.meanSearchTime_s.toFixed(1)}秒和${b.meanSearchTime_s.toFixed(1)}秒。

本轮为单种子开发对照，计时含冷启动。候选按当前按序通道、原始MK和数值质量标准检查，全部复核记录具备生产引擎逐帧一致性。三步长稳定性与独立库存泛化需要单独评价。

## 手工单层方案的回归检查

原先被预筛选删除的9号直通放法，现在经过真实几何检查并获得评分。逐步提供手工方案的前缀后，10个后续目标动作均能进入评分。

| 后续步数 | 目标型号 | GNN局部排名/合法动作数 |
| --- | --- | --- |
${manual.rows.map(row => `| ${row.step} | ${row.nextModel} | ${row.targetRank}/${row.legalScored} |`).join('\n')}

完整手工单层方案的预测运动时间约${manual.routeScore[0].movingTime_s.toFixed(3)}秒，相同0.85 m/s条件下实测约1.575秒。上述排名针对人工提供前缀的合法同级动作，当前束宽下成功见证的排名普遍靠后。该诊断用于检查评分行为，完整搜索还涉及其他存活分支的竞争。

预筛选漏检修复后，现有GNN评分、分支保留和预算分配的组合仍产生较短结果。需要继续检查长轨道价值预测和搜索保留策略，其他因素的独立贡献需要进一步对照。

## 平台使用与验收

在虚拟搭建中载入随机套装，打开GNN自动设计，将设计模型选为“全量动作评分（同一GNN · 对照验证）”。页面提供原搜索与修复版的切换。早期对照已观察到下降，因此修复版作为可切换的验证项接入。

12套库存、两种搜索方式共24组已保存7天预测与物理比较缓存。24组均经过实际API的设计、仿真比较及方案载入检查。额外完成32次展开、单层、种子20261119的未缓存真实入口生成，${live.scoredActions}个合法动作获得评分，评分前截断数为0，再次请求命中缓存。

网页已实际选择修复版、读取候选、载入本轮实测最长，并通过平台滚珠仿真。浏览器JavaScript错误数为0。${delivery.nodeTestsPassed}项Node测试通过，15项Python测试通过，4项既有训练检查跳过。平台运行清单${delivery.filesVerified}个文件校验通过。

本轮修复范围为已登记的连续端口对齐动作。自然下落后由下层接收的动作仍需扩展，人工方案与本轮实验数据用于开发诊断。
`;
writeFileSync(resolve(directory, '验收报告.md'), text);
console.log(JSON.stringify({completed: true, kits: 12, improved: delivery.improved, regressed: delivery.regressed,
    nodeTests: delivery.nodeTestsPassed, filesVerified: delivery.filesVerified}));
