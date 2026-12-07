import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {createRequire} from 'node:module';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const require = createRequire(import.meta.url);
const {WTrack} = require('../packages/compiled/core.cjs');
const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const rows = file => readFileSync(file, 'utf8').trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const root = resolve('output/gnn-long-training/v1'), model = resolve(root, 'model');
const modelReport = read(resolve(model, 'report.json'));
const modelProtocol = read(resolve(model, 'protocol.json'));
const comparison = read(resolve(root, 'comparison/report.json'));
const qualification = read(resolve(root, 'data/qualification.json'));
const contexts = rows(resolve(root, 'data/qualified-contexts.jsonl'));
const sampleLedger = rows(resolve(model, 'sample-ledger.jsonl'));
const physicalLabels = new Map(sampleLedger.filter(row => row.kind === 'routes' && row.classificationMask).map(row => [row.physical, row.y]));
const physicalOutcomes = {success: [...physicalLabels.values()].filter(value => value === 1).length,
    failure: [...physicalLabels.values()].filter(value => value === 0).length};
assert.equal(modelReport.trained, true);
assert.equal(modelReport.planningEvaluationPending, false);
assert.equal(comparison.kits.length, 12);
assert.equal(comparison.oldReplayCandidateIdsExact, true);
assert.equal(physicalLabels.size, modelReport.audit.physicalStructures);
for (const correction of comparison.protocol.corrections ?? []) {
    assert.equal(correction.previousProtocolSHA256, sha(readFileSync(resolve(root, 'comparison/protocol-before-stability-fix.json'))));
    assert.equal(correction.currentSHA256, comparison.protocol.sourcePins[correction.file]);
}
assert.equal(modelReport.audit.crossRolePhysicalAliases, 0);
assert.equal(modelReport.audit.crossRoleFeatureAliases, 0);
assert.equal(modelReport.audit.crossRolePartialStates, 0);
for (const [file, expected] of Object.entries({...modelProtocol.sourcePins, ...modelProtocol.dataPins})) assert.equal(sha(readFileSync(resolve(file))), expected, file);
for (const [file, expected] of Object.entries(read(resolve(model, 'review-manifest.json')).files)) assert.equal(sha(readFileSync(resolve(model, file))), expected, file);
const moduleRoot = resolve('algorithms/track_gnn');
assert.equal(sha(readFileSync(resolve(moduleRoot, 'runtime-manifest.json'))), modelProtocol.runtimeSHA256);
const manifest = read(resolve(moduleRoot, 'runtime-manifest.json'));
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(sha(readFileSync(resolve(moduleRoot, file))), pin.sha256, file);
for (const file of ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs'])
    assert.equal(sha(readFileSync(file)), modelProtocol.physicsSHA256);
const admitted = qualification.rows.filter(row => row.accepted);
const physical = new Set(contexts.map(row => row.physical));
const evidencePins = {};
for (const row of admitted) {
    assert.equal(row.checks.length, 3);
    assert.deepEqual([...row.checks.map(check => check.frequency)].sort((a, b) => a - b), [1920, 3840, 7680]);
    assert(row.target === 0 || row.target === 1);
    if (row.target === 1) assert(row.spread <= .05 && row.checks.every(check => check.label.status === 'success'));
    else assert(row.checks.every(check => check.label.status === 'failure'));
    for (const check of row.checks) {
        const file = check.recordFile ?? (check.frequency === 3840 ? row.file : resolve(root, 'qualification', row.physical + '-' + check.frequency + '.json.gz'));
        assert(existsSync(file));
        const hash = sha(readFileSync(file));
        if (check.recordSHA256) assert.equal(hash, check.recordSHA256);
        evidencePins[file] = hash;
    }
}
for (const context of contexts) assert(admitted.some(row => row.structureKey === context.physical));
writeFileSync(resolve(root, 'raw-evidence-pins.json'), JSON.stringify({physicsSHA256: modelProtocol.physicsSHA256, files: evidencePins}, null, 2) + '\n');
const counts = {};
for (const row of admitted) {
    const key = row.layers + '层/' + (row.target === 1 ? '通过' : '失败');
    counts[key] = (counts[key] ?? 0) + 1;
}
const nodeLog = readFileSync(resolve(root, 'node-tests.log'), 'utf8');
const apiLog = readFileSync(resolve(root, 'api-tests.log'), 'utf8');
const trainingLog = readFileSync(resolve(root, 'training-tests.log'), 'utf8');
assert(/^# fail 0$/m.test(nodeLog));
assert(/\bOK\b/.test(apiLog) && /\bOK\b/.test(trainingLog));
const tests = {nodePassed: Number(nodeLog.match(/^# pass (\d+)$/m)[1]),
    apiExecuted: Number(apiLog.match(/Ran (\d+) tests/)[1]) - Number(apiLog.match(/skipped=(\d+)/)?.[1] ?? 0),
    trainingChecksPassed: Number(trainingLog.match(/Ran (\d+) tests/)[1])};
const good = admitted.filter(row => row.target === 1);
const time = row => row.checks.find(check => check.frequency === 3840).label.successfulEffectiveMotionTime_s;
const examples = [good.filter(row => row.total >= 12).sort((a, b) => time(b) - time(a))[0],
    good.filter(row => row.layers >= 2 && row.total >= 12).sort((a, b) => b.total - a.total || time(b) - time(a))[0]].filter(Boolean);
mkdirSync(resolve(root, 'samples'), {recursive: true});
const exampleSchemes = [];
for (const row of examples) {
    const record = packed(resolve(row.file)), entry = record.entry;
    const kitNumber = row.compatibleKits[0];
    const kit = read(resolve('output/gnn-kit-refinement/v1/schemes', 'kit-' + String(kitNumber).padStart(2, '0') + '.json')).kit;
    const scheme = structuredClone(entry.static.scheme);
    const definitions = new Map(kit.data.items.map(item => [item.definition.model_id, item.definition]));
    for (const [ref, definition] of Object.entries(scheme.definitions)) {
        const original = definitions.get(definition.model_id);
        assert(original && original.model_sha256 === definition.model_sha256);
        scheme.definitions[ref] = structuredClone(original);
    }
    scheme.kit = kit;
    scheme.scheme_id = 'training-' + row.candidateId;
    scheme.name = '重训样本 · 随机' + String(kitNumber).padStart(2, '0') + ' · ' + row.layers + '层 · 通行' + entry.prediction.functionalEntities + '块 · 支撑' + entry.prediction.supportEntities + '块';
    scheme.description = '三个仿真步长完整按序通过。3840Hz运动时间 ' + time(row) + '秒，时间波动 ' + row.spread + '。';
    WTrack.validate(scheme); WTrack.inventory(scheme);
    const file = resolve(root, 'samples', row.candidateId + '.json');
    writeFileSync(file, JSON.stringify(scheme, null, 2) + '\n');
    exampleSchemes.push({file, kitNumber, total: row.total, functional: entry.prediction.functionalEntities,
        supports: entry.prediction.supportEntities, layers: row.layers, time_s: time(row), relativeSpread: row.spread});
}
const sourceFiles = ['scripts/lib/gnn-local-extension.mjs', 'scripts/lib/gnn-training-structure.mjs',
    'scripts/grow_gnn_training_data.mjs', 'scripts/run_gnn_long_growth.mjs', 'scripts/prepare_gnn_long_training.mjs',
    'scripts/train_gnn_long_routes.py', 'scripts/lib/gnn-offline-scorer.mjs', 'scripts/design_gnn_model_comparison.mjs',
    'scripts/compare_gnn_long_models.mjs', 'scripts/run_gnn_long_training_step.mjs', 'scripts/finalize_gnn_long_training.mjs',
    'tests/node/gnn-training-growth.test.cjs', 'tests/node/gnn-model-stability.test.cjs', 'tests/python/test_gnn_long_training_unittest.py'];
const delivery = {completed: true, clientDate: '2026-11-18', verifiedAt: new Date().toISOString(),
    data: {rawRecordedInputs: qualification.rawRecordedInputs, uniqueCandidateStructures: qualification.uniqueStructures,
        qualificationAttempted: qualification.rows.length, newlyAdmittedStructures: physical.size,
        newlyAdmittedByLayerAndOutcome: counts, inventoryContexts: contexts.length, physicalOutcomes, audit: modelReport.audit},
    training: {seeds: modelProtocol.spec.seeds, stepsPerSeed: modelProtocol.spec.steps,
        optimizerSteps: modelProtocol.spec.seeds.length * modelProtocol.spec.steps,
        checkpointManifestSHA256: sha(readFileSync(resolve(model, 'review-manifest.json'))),
        initializedFrom: 'fresh', architecture: 'existing full-pose typed-edge GNN, hidden32, two rounds'},
    planning: comparison, tests, examples: exampleSchemes,
    physicsSHA256: modelProtocol.physicsSHA256, runtimeManifestSHA256: modelProtocol.runtimeSHA256,
    runtimeFilesVerified: Object.keys(manifest.entries).length,
    benchmarkProtocolSHA256: sha(readFileSync(resolve(root, 'comparison/protocol.json'))),
    activeDeployment: 'Existing platform GNN and stage-three cache; this step produces a separately evaluated model',
    independentTest: false, qualification: 'Development structure holdout and twelve known inventories; native mesh order, three solver frequencies',
    sourcePins: Object.fromEntries(sourceFiles.map(file => [file, sha(readFileSync(file))]))};
writeFileSync(resolve(root, 'delivery.json'), JSON.stringify(delivery, null, 2) + '\n');
const format = value => Number.isFinite(value) ? value.toFixed(3) : '样本不足';
const percent = value => Number.isFinite(value) ? (value * 100).toFixed(1) + '%' : '样本不足';
const heldoutOld = modelReport.old['held-out-structures'].metrics;
const heldoutNew = modelReport.new['held-out-structures'].metrics;
const heldoutRanking = modelReport.new['held-out-structures'].ranking;
const lines = ['# 第四步 · 长轨道数据扩充与GNN重训', '',
    `重点扩展随机01～04，复用12套库存既有仿真记录。${qualification.rows.length}种候选完成三步长复核，新增准入${physical.size}种去重结构。`,
    `合并原冻结数据后，共${modelReport.audit.physicalStructures}种结构，其中${physicalOutcomes.success}种成功、${physicalOutcomes.failure}种失败，共${modelReport.audit.graphs}个去重图输入。拟合${modelReport.audit.physicalByRole.fit}种结构，留出${modelReport.audit.physicalByRole['held-out-structures']}种结构。库存变化与路线前缀形成多个图输入，同一结构按组划分。`, '',
    `三个固定种子各训练${modelProtocol.spec.steps}步，使用现有32维、两轮消息传递网络。完整路线学习通过与运动时间，中间动作学习已观测成功完成的见证。新增失败动作监督限于终点动作。`, '',
    '| 留出结构指标 | 旧模型 | 新模型 |', '| --- | --- | --- |',
    `| 完整路线通过分类的平衡准确率 | ${percent(heldoutOld.routes.balancedAccuracy)} | ${percent(heldoutNew.routes.balancedAccuracy)} |`,
    `| 完整路线运动时间MAE/秒 | ${format(heldoutOld.routes.movingTimeMAE_s)} | ${format(heldoutNew.routes.movingTimeMAE_s)} |`,
    `| 动作成功见证分类的平衡准确率 | ${percent(heldoutOld.decisions.balancedAccuracy)} | ${percent(heldoutNew.decisions.balancedAccuracy)} |`, '',
    `留出动作排序仅${heldoutRanking?.pairs ?? 0}对。留出成功样本的运动时间范围为${format(heldoutNew.routes.targetRange_s?.[0])}～${format(heldoutNew.routes.targetRange_s?.[1])}秒，长时间路线的泛化证据仍有限。`, '',
    '逐步搭建对照使用相同12套库存、预算64、每组束宽4、种子20261110以及1～4层。每个模型保留的候选均进行默认物理仿真，再按默认时间降序最多复核4个候选，选取三步长稳定方案。旧模型第01套的候选列表已重新生成并逐项一致。', '',
    '| 套装 | 旧模型默认时间/秒 | 新模型默认时间/秒 | 旧模型稳定时间/秒 | 新模型稳定时间/秒 | 稳定结果 |', '| --- | --- | --- | --- | --- | --- |'];
const outcome = {improved: '提高', regressed: '下降', tie: '持平'};
for (const row of comparison.kits) lines.push(`| ${String(row.kitNumber).padStart(2, '0')} | ${format(row.oldTime_s)} | ${format(row.newTime_s)} | ${format(row.oldStable.time_s)} | ${format(row.newStable.time_s)} | ${outcome[row.stableOutcome]} |`);
lines.push('', `默认3840Hz下，各套最长通过时间的平均值从${format(comparison.meanOldTime_s)}秒变为${format(comparison.meanNewTime_s)}秒。`, '',
    `稳定方案平均时间从${format(comparison.stable.meanOldTime_s)}秒变为${format(comparison.stable.meanNewTime_s)}秒，${comparison.stable.improved}套提高、${comparison.stable.regressed}套下降、${comparison.stable.tied}套持平。0秒表示在本轮复核预算内没有稳定通过方案。`, '',
    '新权重保存于本目录model。平台当前使用原线上模型与第三步缓存。本轮结果用于开发验证，候选生成范围与结构覆盖受有限预算约束。', '',
    '轨道结构按平移、整体水平旋转、积木身份和通行次序去重，训练与留出分组同时隔离同源扩展、模型输入及部分搭建状态。新增数据采用三个步长、原始网格顺序的开发标注。', '',
    `${tests.nodePassed}项Node测试、${tests.apiExecuted}项接口测试、${tests.trainingChecksPassed}项训练隔离检查通过。代表性方案JSON保存在samples目录，可导入平台仿真。`, '');
writeFileSync(resolve(root, '验收.md'), lines.join('\n'));
console.log(JSON.stringify({completed: true, structures: modelReport.audit.physicalStructures, graphs: modelReport.audit.graphs,
    heldOut: modelReport.audit.physicalByRole['held-out-structures'], planning: comparison.stable, tests, examples: exampleSchemes}));
