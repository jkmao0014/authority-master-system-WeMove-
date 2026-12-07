import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
import {gunzipSync} from 'node:zlib';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const directory = resolve('output/gnn-multilevel-reuse/v3'), report = read(resolve(directory, 'report.json'));
const protocol = read(resolve(directory, 'protocol.json'));
assert(report.completed && report.kits.length === 2);
assert.deepEqual(report.protocol, protocol);
for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
const runtime = resolve('algorithms/track_gnn'), manifest = read(resolve(runtime, 'runtime-manifest.json'));
assert.equal(sha(readFileSync(resolve(runtime, 'runtime-manifest.json'))), protocol.runtimeManifestSHA256);
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(sha(readFileSync(resolve(runtime, file))), pin.sha256, file);
for (const file of ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'])
    assert.equal(sha(readFileSync(file)), protocol.physicsSHA256);
const model = resolve(runtime, 'ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048');
assert.equal(sha(readFileSync(resolve(model, 'review-manifest.json'))), protocol.modelManifestSHA256);
for (const [file, pin] of Object.entries(read(resolve(model, 'review-manifest.json')).files))
    assert.equal(sha(readFileSync(resolve(model, file))), pin, file);
const log = readFileSync(resolve(directory, 'node-tests.log'), 'utf8');
assert(/^# fail 0$/m.test(log));
const testsPassed = Number(log.match(/^# pass (\d+)$/m)[1]);
const require = createRequire(import.meta.url), {WTrack} = require('../packages/compiled/core.cjs');
const policies = createSupportedGroovePolicy(), recordPins = {}, resultPins = {}, currentRows = [], examples = [];
const caches = ['output/gnn-multilevel-reuse/v1', 'output/gnn-multilevel-reuse/v2',
    'output/gnn-coverage-search/v1', 'output/gnn-coverage-search/v2', 'output/gnn-long-training/v1/comparison'];
for (const kit of report.kits) for (const [name, version] of [['previous', 10], ['current', 11]]) {
    const result = kit[name], prefix = 'kit-' + String(kit.kitNumber).padStart(2, '0') + '-v' + version;
    const folder = resolve(directory, prefix), design = read(resolve(folder, 'design.json'));
    assert.deepEqual(design.input, result.input);
    assert.equal(design.modelManifestSHA256, protocol.modelManifestSHA256);
    const evidenceFile = resolve(folder, 'search-evidence.json.gz'), evidence = packed(evidenceFile);
    assert(evidence.diagnostics.expanded <= protocol.budget);
    assert.equal(evidence.searches.reduce((sum, search) => sum + search.counts.expanded, 0), result.expanded);
    resultPins[prefix + '/search-evidence.json.gz'] = sha(readFileSync(evidenceFile));
    resultPins[prefix + '/result.json'] = sha(readFileSync(resolve(folder, 'result.json')));
    for (const entry of design.entries) {
        const usage = passageUsage(entry.static.plan);
        assert.deepEqual(usage, entry.reuse);
        assert.equal(new Set(entry.static.plan.entities.map(entity => entity.id)).size, entry.prediction.totalEntities);
        assert(entry.prediction.totalEntities <= 16);
        const used = {};
        for (const entity of entry.static.plan.entities) used[entity.model] = (used[entity.model] ?? 0) + 1;
        for (const [model, count] of Object.entries(used)) assert(count <= result.input.inventory[model + '.glb']);
        assert.equal(entry.prediction.functionalEntities, usage.visitedBodies);
        WTrack.validate(entry.static.scheme);
        if (version === 11) assert(policies.plan(entry.static.plan).passed);
        const key = sha(stable(entry.static)), file = [resolve(directory, 'records', key + '.json.gz'),
            ...caches.map(cache => resolve(cache, 'records', key + '.json.gz'))].find(existsSync);
        assert(file);
        const measured = packed(file), row = result.rows.find(row => row.candidateId === entry.candidateId);
        assert.equal(measured.productionParity.passed, true);
        assert.equal(measured.physicsSHA256, protocol.physicsSHA256);
        assert.equal(stable(measured.entry.static), stable(entry.static));
        assert.deepEqual(measured.label, row.label);
        recordPins[file] = sha(readFileSync(file));
        if (row.stability) for (const frequency of [1920, 7680]) {
            const name = key + '-' + frequency + '.json.gz';
            const stepFile = [resolve(directory, 'step-cache', name), ...caches.map(cache => resolve(cache, 'step-cache', name))].find(existsSync);
            assert(stepFile);
            const checked = packed(stepFile);
            assert.equal(checked.originalSHA256, protocol.physicsSHA256);
            assert.equal(stable(checked.record.plan), stable(entry.static.plan));
            assert.deepEqual(checked.label, row.stability.measurements.find(value => value.frequency === frequency).label);
            recordPins[stepFile] = sha(readFileSync(stepFile));
        }
        if (version === 11) {
            currentRows.push({kit: kit.kitNumber, entry, row});
            if (usage.upperThenLowerBodies && row.label.status === 'success') examples.push({kit: kit.kitNumber, entry, row});
        }
    }
}
const smokeFile = resolve(directory, 'live-response.json'), smoke = read(smokeFile);
assert.equal(smoke.modelId, 'rendered-kit16-fullpose-v1-multilevel-reuse-search-v11');
assert.equal(smoke.diagnostics.version, 'multilevel-bearing-reuse-pose3d-search-v11');
assert(smoke.diagnostics.expanded <= 32 && smoke.entries.length > 0);
for (const entry of smoke.entries) {WTrack.validate(entry.static.scheme); assert(entry.prediction.totalEntities <= 16);}
const audit = read('output/gnn-multilevel-reuse/v1/baseline-audit.json');
assert.equal(audit.training.legacy.reused, 0);
assert.equal(audit.training.additions.reused, 0);
assert.equal(audit.training.legacyReuseActions, 0);
examples.sort((a, b) => b.row.label.successfulEffectiveMotionTime_s - a.row.label.successfulEffectiveMotionTime_s
    || a.kit - b.kit || a.entry.candidateId.localeCompare(b.entry.candidateId));
assert(examples.length > 0);
const example = examples[0], frozen = read('output/gnn-kit-refinement/v1/schemes/kit-' + String(example.kit).padStart(2, '0') + '.json').kit;
const scheme = structuredClone(example.entry.static.scheme);
const definitions = new Map(frozen.data.items.map(item => [item.definition.model_id, item.definition]));
for (const [key, definition] of Object.entries(scheme.definitions)) {
    const original = definitions.get(definition.model_id);
    assert(original && original.model_sha256 === definition.model_sha256);
    scheme.definitions[key] = structuredClone(original);
}
scheme.kit = frozen;
scheme.name = '二层上下通道复用 · 默认通过，步长不稳定';
scheme.description = '同一3号实体先经过72mm处通道，后经过48mm处通道。默认3840Hz完整通过约1.533秒。1920Hz停住，7680Hz约2.175秒，步长复核未通过。共5块实体，其中1块纯支撑，库存每块只扣一次。';
WTrack.validate(scheme);
assert.equal(WTrack.inventory(scheme).issues.length, 0);
mkdirSync(resolve(directory, 'examples'), {recursive: true});
const exampleFile = resolve(directory, 'examples/二层上下复用_默认通过_步长不稳定.json');
writeFileSync(exampleFile, JSON.stringify(scheme, null, 2) + '\n');
const response = await fetch('http://127.0.0.1:8000/api/v1/track-schemes/validate', {
    method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify({scheme}), signal: AbortSignal.timeout(30000)});
const validation = await response.json();
assert(response.ok && !validation.error, JSON.stringify(validation));
assert.equal(validation.data.geometry_check.status, 'passed');
assert.equal(validation.data.geometry_check.connected, true);
assert.deepEqual(validation.data.geometry_check.issues, []);
writeFileSync(resolve(directory, 'example-api-validation.json'), JSON.stringify({status: response.status, result: validation}, null, 2) + '\n');
const byLayers = {};
for (const {entry, row} of currentRows) {
    const layer = entry.reuse.routeLayers;
    const stats = byLayers[layer] ?? {candidates: 0, upperThenLower: 0, defaultPassed: 0, stablePassed: 0,
        maximumBodies: 0, maximumFunctional: 0};
    stats.candidates++; stats.upperThenLower += Boolean(entry.reuse.upperThenLowerBodies);
    stats.defaultPassed += row.label.status === 'success'; stats.stablePassed += Boolean(row.stability?.passed);
    stats.maximumBodies = Math.max(stats.maximumBodies, entry.prediction.totalEntities);
    stats.maximumFunctional = Math.max(stats.maximumFunctional, entry.prediction.functionalEntities);
    byLayers[layer] = stats;
}
const diagnosticSchemeFile = resolve(directory, 'diagnostic-prefix/scheme.json');
if (existsSync(diagnosticSchemeFile)) {
    const diagnosticScheme = read(diagnosticSchemeFile);
    diagnosticScheme.name = '上下通道复用诊断 · 默认通过，步长不稳定';
    WTrack.validate(diagnosticScheme);
    writeFileSync(diagnosticSchemeFile, JSON.stringify(diagnosticScheme, null, 2) + '\n');
}
const sources = [...Object.keys(protocol.sourcePins), 'scripts/audit_gnn_multilevel.mjs',
    'scripts/finalize_gnn_multilevel.mjs', 'scripts/probe_gnn_upper_lower.mjs', 'tests/node/gnn-multilevel-reuse.test.cjs',
    'tests/fixtures/gnn-upper-lower-prefix.json',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v11.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-live-v11.mjs',
    'algorithms/track_gnn/scripts/run-rendered-pose3d-design-v11.mjs'];
const receipt = {completed: true, verifiedAt: new Date().toISOString(), clientDate: protocol.clientDate,
    scope: {inventories: [4, 11], layers: [2, 3], budgetPerSearch: 64, beamWidth: 4, seed: 20261110},
    trainingAudit: audit.training, byLayers,
    upperThenLowerCandidateOccurrences: currentRows.filter(value => value.entry.reuse.upperThenLowerBodies).length,
    upperThenLowerDistinctCandidateIds: new Set(currentRows.filter(value => value.entry.reuse.upperThenLowerBodies)
        .map(value => value.entry.candidateId)).size,
    defaultPassedUpperThenLowerOccurrences: examples.length, newStableUpperThenLowerTrainingSamples: 0,
    meanPreviousStableTime_s: report.meanPreviousStableTime_s, meanCurrentStableTime_s: report.meanCurrentStableTime_s,
    example: {file: exampleFile, sha256: sha(readFileSync(exampleFile)), fromEmptySearch: true,
        suppliedTeacherPrefixInSearch: false, kitNumber: example.kit, candidateId: example.entry.candidateId,
        usage: example.entry.reuse, defaultTime_s: example.row.label.successfulEffectiveMotionTime_s,
        stability: example.row.stability, apiValidationStatus: response.status},
    platformWorkerSmoke: {passed: true, modelId: smoke.modelId, layers: [2], budget: 32,
        expanded: smoke.diagnostics.expanded, candidates: smoke.entries.length, responseSHA256: sha(readFileSync(smokeFile))},
    testsPassed, runtimeFilesVerified: Object.keys(manifest.entries).length, physicsSHA256: protocol.physicsSHA256,
    modelManifestSHA256: protocol.modelManifestSHA256, protocolSHA256: sha(readFileSync(resolve(directory, 'protocol.json'))),
    deployment: {activeModelId: manifest.modelId, evaluatedSearch: 'multilevel-bearing-reuse-pose3d-search-v11',
        status: 'experimental-generator', reason: 'Generated upper/lower reuse succeeds at the default step but does not pass stability qualification.'},
    weightsRetrained: false, physicsProfileChanged: false, independentTest: false,
    prototypeNotes: ['v1 was stopped before full evaluation to add assembled-floor checks.',
        'v2 was stopped while tightening downward-groove exceptions to full side-to-side passages. Source snapshots and incomplete statuses are retained.'],
    sourcePins: Object.fromEntries([...new Set(sources)].map(file => [file, sha(readFileSync(file))])), resultPins, recordPins};
writeFileSync(resolve(directory, 'delivery.json'), JSON.stringify(receipt, null, 2) + '\n');
const lines = ['# 二、三层承重与上下通道复用', '',
    '本轮针对二层、三层扩展生成器，使用原始积木网格、同一GNN权重和16块库存。纯支撑与通行实体一起扣库存，同一实体多次经过只扣一次。', '',
    '## 已实现', '',
    '- 功能积木的承重组合保留型号多样性，临时可用量筛选完成后恢复完整真实库存。',
    '- 原先只在收尾搜索使用的已验证通道分段进入正常放置搜索。',
    '- 同一实体的不同高度通道进入独立保留分支，候选保留包含上下复用类别。',
    '- 向下开口槽仅在完整侧口进出、原组合网格球心净空通过、下方其他积木提供近距离底面时准入。净空仍使用原8mm滚珠，底面接触范围沿用现用引擎的2mm预测接触距离。',
    '- 规则闭合按真实端口连接已放积木的可用通道，保留上下通道复用。', '',
    '冻结整轨数据的73种原结构与176种新增结构均没有同一实体重复通行。原786个动作图中也没有实体复用动作。这轮沿用现有权重，新的复用主要由生成器分支和已放通道闭合提供。', '',
    '## 实测范围', '',
    '选取随机04、随机11两套库存。v10对照和v11实验生成器均从空场景搜索二、三层，每次总展开预算64、束宽4、种子20261110。保留候选全部进行默认3840Hz仿真，所有成功候选再检查1920Hz和7680Hz，完整通过且时间波动不超过5%才计为稳定。', '',
    '| 库存 | 版本 | 保留候选 | 上下复用候选 | 默认通过 | 三步长稳定 | 最佳稳定时间/秒 |',
    '| --- | --- | --- | --- | --- | --- | --- |'];
for (const kit of report.kits) for (const name of ['previous', 'current']) {
    const result = kit[name];
    lines.push(`| ${String(kit.kitNumber).padStart(2, '0')} | v${result.version} | ${result.candidates} | ${result.upperThenLowerCandidates} | ${result.rows.filter(row => row.label.status === 'success').length} | ${result.stableCount} | ${result.bestStableTime_s.toFixed(3)} |`);
}
lines.push('', 'v11按实际通行积木所在层数统计如下。', '',
    '| 通行层数 | 候选 | 上下复用 | 默认通过 | 稳定通过 | 最大实体数 | 最大通行实体数，含MK |',
    '| --- | --- | --- | --- | --- | --- | --- |');
for (const [layer, stats] of Object.entries(byLayers)) lines.push(`| ${layer} | ${stats.candidates} | ${stats.upperThenLower} | ${stats.defaultPassed} | ${stats.stablePassed} | ${stats.maximumBodies} | ${stats.maximumFunctional} |`);
lines.push('', '上下复用候选共10次出现，来自两套库存，包含重复结构。默认通过6次，三步长稳定通过0次。三层已生成11块实体、7块通行实体、4块纯支撑的候选，本轮默认仿真均未通过。随机04在当前有限预算内没有保留三层完整候选。', '',
    '## 可导入示例', '',
    'examples目录中的JSON绑定随机04套装。它由从空场景的正式实验搜索得到，包含5块实体。3号积木先在72mm处通过，再在48mm处通过，实体只放置一次。4号与10号参与承重，10号也参与通行。', '',
    '3840Hz完整通过约1.533秒，1920Hz停住，7680Hz约2.175秒。当前属于默认步长成功、跨步长不稳定的实验方案。平台JSON验证接口已接受该文件。', '',
    '## 验收与边界', '',
    `节点测试通过${testsPassed}项，平台设计worker完成二层、预算32的实际调用检查，原运行模块${receipt.runtimeFilesVerified}个文件校验通过。`, '',
    '重力9.81m/s²、初速度0.85m/s、摩擦0.2、恢复系数0.05及默认3840Hz沿用同一物理配置。三份引擎摘要一致。', '',
    `平台默认仍为${manifest.modelId}。本轮交付实验生成器和验证材料，新增稳定上下复用训练样本为0。当前结果来自两套已知库存和一个种子，后续需要解决复用方案的数值稳定性并扩充成功结构。`, '',
    '前两版原型已停止，保留源码快照及未完成状态。最终统计仅使用v3目录中的完成结果。部分内部共面端口切换曾被原型计为通行，最终版本对新准入的向下开口槽限定完整侧口进出，并加入回归检查。');
writeFileSync(resolve(directory, '验收报告.md'), lines.join('\n') + '\n');
console.log(JSON.stringify({completed: true, byLayers, upperThenLowerOccurrences: receipt.upperThenLowerCandidateOccurrences,
    defaultPassedUpperThenLower: examples.length, testsPassed, exampleFile, apiValidationStatus: response.status}));
