import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {setTimeout as delay} from 'node:timers/promises';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-reuse-growth/v1');
const read = file => JSON.parse(readFileSync(file));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const save = (file, value) => writeFileSync(resolve(directory, file), JSON.stringify(value, null, 2) + '\n');
const report = read(resolve(directory, 'report.json'));
assert(report.completed);
const {protocol} = report;
for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
for (const [file, pin] of Object.entries(protocol.protectedHashes)) assert.equal(sha(readFileSync(file)), pin, file);
const {WTrack} = renderedCatalog(), policy = createSupportedGroovePolicy();
const recordPins = {}, allEntries = new Map();
for (const row of report.rows) {
    const entry = read(row.result.entryFile), usage = passageUsage(entry.static.plan);
    assert.deepEqual(usage, row.usage);
    assert.deepEqual(entry.static.scheme.ball, protocol.ball);
    assert.equal(sha(stable(entry.static)), row.result.staticSHA256);
    assert.equal(row.result.physicsSHA256, protocol.protectedHashes['packages/marble-physics/simulate.mjs']);
    assert(policy.plan(entry.static.plan).passed);
    WTrack.validate(entry.static.scheme);
    if (row.phase !== 'parameter-applicability') {
        const used = {};
        for (const entity of entry.static.plan.entities) used[entity.model] = (used[entity.model] ?? 0) + 1;
        for (const [model, count] of Object.entries(used)) assert(count <= protocol.input.inventory[model + '.glb']);
        assert(usage.physicalBodies <= 16);
    }
    for (const measurement of row.result.measurements) {
        assert.equal(sha(readFileSync(measurement.file)), measurement.sha256);
        const value = packed(measurement.file);
        assert.deepEqual(value.label, measurement.label);
        assert.deepEqual(value.quality, measurement.quality);
        assert.equal(sha(stable({geometryFamily: entry.static.geometryFamily, plan: value.record.plan,
            scheme: value.record.scheme})), row.result.staticSHA256);
        assert.deepEqual(value.record.parameters.gravity, [0, 0, -9.81]);
        assert.equal(value.record.parameters.dt, Math.fround(1 / measurement.frequency));
        assert.equal(value.record.parameters.iterations, 8);
        if (measurement.frequency === 3840) assert(value.productionParity?.passed);
        if (row.result.stable) {
            assert.equal(value.label.status, 'success');
            assert(value.record.observation.orderedComplete);
            assert(goodQuality(value.quality));
        }
        recordPins[measurement.file] = measurement.sha256;
    }
    if (row.result.stable) {
        assert.equal(row.result.measurements.length, 3);
        const times = row.result.measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = (Math.max(...times) - Math.min(...times)) / (times.reduce((sum, value) => sum + value, 0) / times.length);
        assert.equal(row.result.spread, spread);
        assert(spread <= .05);
    }
    allEntries.set(row.candidateId, entry);
}

const successful = report.rows.filter(row => row.result.stable && row.phase !== 'parameter-applicability');
const twoLayer = successful.filter(row => row.phase === 'growth');
const threeLayer = successful.filter(row => row.phase === 'third-layer-attempt');
assert(twoLayer.length > 0);
for (const row of twoLayer) assert(row.usage.routeLayers === 2 && row.usage.upperThenLowerBodies >= 1);
const frozenKit = read('output/gnn-kit-refinement/v1/schemes/kit-04.json').kit;
const definitions = new Map(frozenKit.data.items.map(item => [item.definition.model_id, item.definition]));
const examples = [], qualified = [];
for (const row of successful) {
    const entry = allEntries.get(row.candidateId), scheme = structuredClone(entry.static.scheme);
    scheme.kit = frozenKit;
    for (const [name, definition] of Object.entries(scheme.definitions)) {
        const frozen = definitions.get(definition.model_id);
        assert.equal(frozen.model_sha256, definition.model_sha256);
        scheme.definitions[name] = structuredClone(frozen);
    }
    const defaultTime = row.result.label.successfulEffectiveMotionTime_s;
    scheme.name = `${row.usage.routeLayers}层稳定样本 · ${row.usage.physicalBodies}块 · ${defaultTime.toFixed(3)}秒`;
    scheme.description = `随机04原始16块库存。${row.usage.visitedBodies}块通行实体，${row.usage.physicalBodies - row.usage.visitedBodies}块纯支撑，${row.usage.passageVisits}次通道通行。重力9.81、初速度0.85、摩擦1.0、恢复系数0.05。三步长完整通过，时间相对极差${(row.result.spread * 100).toFixed(2)}%。局部构造与物理复核样本。`;
    WTrack.validate(scheme); assert.equal(WTrack.inventory(scheme).issues.length, 0);
    const file = `examples/${row.usage.routeLayers}层_${row.usage.physicalBodies}块_${row.candidateId.slice(-12)}.json`;
    save(file, scheme);
    examples.push({candidateId: row.candidateId, file, sha256: sha(readFileSync(resolve(directory, file))),
        layers: row.usage.routeLayers, bodies: row.usage.physicalBodies, visited: row.usage.visitedBodies,
        supports: row.usage.physicalBodies - row.usage.visitedBodies, time_s: defaultTime,
        spread: row.result.spread, kind: row.localExtension.kind});
    qualified.push({schema_version: 'gnn-qualified-physics-reference@1', candidateId: row.candidateId,
        familyId: entry.ancestry?.familyId ?? 'third-layer-original-column-control',
        parentCandidateId: row.localExtension.parentCandidateId, origin: 'local-development',
        inventory: protocol.input.inventory, static: entry.static, usage: row.usage,
        physics: {gravity_mps2: [0, 0, -9.81], ...protocol.ball, solver_frequency_hz: 3840,
            solver_iterations: 8, prediction_distance_m: .002},
        label: {capture: 1, successfulEffectiveMotionTime_s: defaultTime},
        measurements: row.result.measurements, relativeTimeSpread: row.result.spread,
        threeFrequencyQualified: true, sixSettingQualified: false, independentTest: false,
        realWorldValidated: false, trainingAdmission: false});
}
writeFileSync(resolve(directory, 'qualified-samples.jsonl'), qualified.map(value => JSON.stringify(value)).join('\n') + '\n');
save('examples/index.json', examples);
const bestTwo = [...examples].filter(row => row.layers === 2).sort((a, b) => b.time_s - a.time_s || b.bodies - a.bodies)[0];
const largestTwo = [...examples].filter(row => row.layers === 2).sort((a, b) => b.bodies - a.bodies || b.time_s - a.time_s)[0];
const selected = [bestTwo];
const bestThree = [...examples].filter(row => row.layers === 3).sort((a, b) => b.time_s - a.time_s)[0];
if (bestThree) selected.push(bestThree);

async function api(path, body) {
    const response = await fetch('http://127.0.0.1:8000/api/v1/' + path, {method: body ? 'POST' : 'GET',
        headers: {'content-type': 'application/json'}, body: body ? JSON.stringify(body) : undefined,
        signal: AbortSignal.timeout(30000)});
    const result = await response.json();
    assert(response.ok && !result.error, JSON.stringify({path, status: response.status, error: result.error}));
    return result.data;
}
const project = read('output/gnn-cache/v1/api-cases.json').find(row => row.number === 4).projectId;
const liveModel = await api('gnn/model');
assert.equal(liveModel.runtime.owner, 'platform');
save('active-model.json', liveModel);
const platform = [];
for (const chosen of selected) {
    const scheme = read(resolve(directory, chosen.file));
    const validation = await api('track-schemes/validate', {scheme});
    assert.equal(validation.geometry_check.status, 'passed');
    assert.deepEqual(validation.geometry_check.issues, []);
    const jobFile = resolve(directory, chosen.candidateId + '-platform-job.json');
    let job;
    if (existsSync(jobFile)) {
        const saved = read(jobFile); assert.equal(saved.schemeSHA256, sha(stable(scheme))); job = saved.job;
    } else {
        job = await api('marble-simulation-jobs', {project_id: project, scheme});
        save(chosen.candidateId + '-platform-job.json', {schemeSHA256: sha(stable(scheme)), job});
    }
    let completed;
    for (let attempt = 0; attempt < 120; attempt++) {
        completed = await api('jobs/' + job.id);
        if (['succeeded', 'failed', 'cancelled'].includes(completed.status)) break;
        await delay(1000);
    }
    assert.equal(completed.status, 'succeeded', JSON.stringify(completed.error));
    const row = report.rows.find(row => row.candidateId === chosen.candidateId);
    const expected = packed(row.result.measurements.find(value => value.frequency === 3840).file).record.simulation;
    const actual = completed.result.outputs.simulation;
    const fields = ['elapsed_s', 'goal_event', 'termination', 'ball', 'time_step_s', 'gravity_mps2',
        'stop_policy', 'trajectory', 'reached', 'physics_profile_id'];
    for (const field of fields) assert.deepEqual(actual[field], expected[field], field);
    save(chosen.candidateId + '-platform-completed.json', completed);
    platform.push({candidateId: chosen.candidateId, layers: chosen.layers, jobId: job.id,
        passed: true, actualGoalTime_s: actual.goal_event.t, exactPlatformTraceMatched: true});
    console.log(JSON.stringify({phase: 'platform-verified', ...platform.at(-1)}));
}

const runtime = resolve('algorithms/track_gnn'), manifest = read(resolve(runtime, 'runtime-manifest.json'));
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(sha(readFileSync(resolve(runtime, file))), pin.sha256, file);
const testLog = readFileSync(resolve(directory, 'related-tests.log'), 'utf8');
assert(/^# fail 0$/m.test(testLog));
const testsPassed = Number(testLog.match(/^# pass (\d+)$/m)[1]);
const histogram = {};
for (const row of twoLayer) histogram[row.usage.physicalBodies] = (histogram[row.usage.physicalBodies] ?? 0) + 1;
const baseline = read('output/gnn-two-layer-reference/delivery.json').platform.goalTime_s;
const receipt = {completed: true, newStableTwoLayer: twoLayer.length, stableThreeLayer: threeLayer.length,
    stableTwoLayerByBodies: histogram, bestTwo, largestTwo, bestThree: bestThree ?? null,
    baselineTime_s: baseline, bestTwoTimeGain_s: bestTwo.time_s - baseline,
    examples, platform, protocolSHA256: sha(readFileSync(resolve(directory, 'protocol.json'))),
    reportSHA256: sha(readFileSync(resolve(directory, 'report.json'))), recordPins,
    qualifiedSamplesSHA256: sha(readFileSync(resolve(directory, 'qualified-samples.jsonl'))),
    testsPassed, runtimeFilesVerified: Object.keys(manifest.entries).length,
    activeModelId: liveModel.rendered.modelId, activeAutomaticDesignFriction: liveModel.renderedProfile.ball.friction,
    experimentFriction: 1, weightsRetrained: false, independentTest: false, realWorldValidated: false};
save('delivery.json', receipt);
const applicability = report.rows.filter(row => row.phase === 'parameter-applicability');
const lines = ['# 逐段延长与三层接法验证', '',
    '本轮使用重力9.81 m/s²、初速度0.85 m/s、摩擦1.0、恢复系数0.05、8 mm球半径，开展局部方案扩展。支撑计入随机04的16块库存，同一实体多次通行按一块计数。', '',
    '## 结果', '',
    `新增稳定二层样本${twoLayer.length}条，稳定三层样本${threeLayer.length}条。二层样本均保留同一实体上下通道复用。`, '',
    '| 二层实体总数 | 稳定样本数 |', '| --- | --- |',
    ...Object.entries(histogram).map(([count, number]) => `| ${count} | ${number} |`), '',
    `本批二层最长有效运动时间为${bestTwo.time_s.toFixed(6)} s，基准为${baseline.toFixed(6)} s，增加${(bestTwo.time_s - baseline).toFixed(6)} s。该方案共${bestTwo.bodies}块实体，其中${bestTwo.visited}块参与通行、${bestTwo.supports}块纯支撑。`, '',
    `最大稳定二层布局共${largestTwo.bodies}块实体，其中${largestTwo.visited}块通行、${largestTwo.supports}块纯支撑。`, '',
    '三步长复核使用1920、3840和7680 Hz。全部完整按序通过原始通道与MK，且有效运动时间相对极差不超过5%，才纳入稳定样本。每次成功均通过逐求解子步原始网格穿入与能量质量检查。', '',
    '## 参数适用性检查', '',
    '| 参考方案 | 实体数 | 默认状态 | 三步长稳定 | 默认有效时间/s |', '| --- | --- | --- | --- | --- |',
    ...applicability.map(row => `| ${row.candidateId} | ${row.usage.physicalBodies} | ${row.result.label.status} | ${row.result.stable ? '是' : '否'} | ${row.result.label.successfulEffectiveMotionTime_s ?? '—'} |`), '',
    '不同结构对摩擦1.0的响应存在差异。本批样本携带各自的完整物理参数和复核证据。', '',
    '## 构造范围', '',
    '二层扩展在原复用结构的前端增加通道和真实承托，或在复用后的下层末段增加通道，随后逐段复核。当前样本共享一个核心复用结构，差异包括长度、积木型号、朝向及实际承托组合。后续训练划分可使用记录中的familyId跟踪共同来源。', '',
    '三层检查包含原始通孔竖直串联，以及原始11号下降通道接竖直通孔的短列式方案。该部分用于检查三层连续通道的物理可行性，样本中记录了实际通行块数。', '',
    '## 查看与复现', '',
    `二层最长方案为 [导入JSON](<${resolve(directory, bestTwo.file).replaceAll('\\', '/')}>)。在平台虚拟搭建页面点击“导入方案”，再运行滚珠仿真。`, '',
    ...(bestThree ? [`三层参考方案为 [导入JSON](<${resolve(directory, bestThree.file).replaceAll('\\', '/')}>)。`, ''] : []),
    `examples/index.json记录所有导出方案，qualified-samples.jsonl保存已通过复核的原始图结构、参数、标签和证据路径。平台正常入口已复核${platform.length}条代表方案，轨迹与离线结果完全匹配。`, '',
    `扩展专项测试${testsPassed}项通过，平台运行模块${receipt.runtimeFilesVerified}个文件校验通过。`, '',
    '这些结果来自有限预算的局部扩展和原始通道构造，属于开发样本。平台GNN自动设计当前采用摩擦0.2，本批JSON采用摩擦1.0。实物表现及更多核心结构仍需验证。', ''];
writeFileSync(resolve(directory, '验收报告.md'), lines.join('\n'));
console.log(JSON.stringify({completed: true, newStableTwoLayer: twoLayer.length,
    stableThreeLayer: threeLayer.length, bestTwo, largestTwo, testsPassed, platform}));
