import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-two-layer-reference');
const read = file => JSON.parse(readFileSync(file));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const names = ['v1', 'v2', 'curved', 'placement', 'contact', 'material'];
const reports = Object.fromEntries(names.map(name => [name, read(resolve(directory, name, 'report.json'))]));
const scriptFor = {v1: 'build_gnn_two_layer_reference.mjs', v2: 'build_gnn_sloping_reference.mjs',
    curved: 'build_gnn_curved_reference.mjs', placement: 'check_gnn_reference_placement.mjs',
    contact: 'check_gnn_reference_contact.mjs', material: 'check_gnn_reference_material.mjs'};
const sourcePins = {}, resultPins = {}, recordPins = {};
for (const name of names) {
    const report = reports[name];
    assert(report.completed, name);
    const file = 'scripts/' + scriptFor[name];
    const pin = sha(readFileSync(file));
    assert.equal(report.protocol.scriptSHA256, pin, file);
    sourcePins[file] = pin;
    resultPins[name + '/report.json'] = sha(readFileSync(resolve(directory, name, 'report.json')));
}
const {WTrack} = renderedCatalog(), policy = createSupportedGroovePolicy();
const inventory = reports.v1.protocol.input.inventory;
for (const name of ['v1', 'v2', 'curved', 'placement']) {
    const report = reports[name];
    for (const row of report.rows) {
        const file = row.recordFile, value = packed(file), entry = value.entry;
        assert(value.productionParity.passed && value.productionParity.exactTraceAndSimulation);
        assert.equal(value.label.status, row.label.status);
        assert.equal(value.stability.passed, row.stability.passed);
        assert(policy.plan(entry.static.plan).passed);
        WTrack.validate(entry.static.scheme);
        const used = {};
        for (const body of entry.static.plan.entities) used[body.model] = (used[body.model] ?? 0) + 1;
        for (const [model, count] of Object.entries(used)) assert(count <= inventory[model + '.glb']);
        assert(entry.static.plan.entities.length <= 16);
        recordPins[file] = sha(readFileSync(file));
    }
}

const selected = reports.material.rows.find(row => row.profile.id === 'grip-100');
assert(selected?.passed);
assert.equal(selected.profile.speed, .85);
assert.equal(selected.profile.friction, 1);
assert.equal(selected.profile.restitution, .05);
const measurements = [];
let reference;
for (const frequency of [1920, 3840, 7680]) {
    const file = resolve(directory, 'material/records/grip-100-' + frequency + '.json.gz');
    const value = packed(file), record = value.record;
    assert.equal(value.label.status, 'success');
    assert(record.observation.orderedComplete && record.observation.captureObserved);
    assert(goodQuality(value.quality));
    assert.deepEqual(record.scheme.ball, {radius_m: .008, initial_speed_mps: .85, friction: 1, restitution: .05});
    assert.deepEqual(record.parameters.gravity, [0, 0, -9.81]);
    assert.equal(record.parameters.iterations, 8);
    assert.equal(record.parameters.dt, Math.fround(1 / frequency));
    assert.equal(record.parameters.predictionDistance, Math.fround(.002));
    recordPins[file] = sha(readFileSync(file));
    measurements.push({frequency, dt_s: 1 / frequency, label: value.label, quality: value.quality});
    if (frequency === 3840) {
        reference = record;
        assert(value.productionParity?.passed);
    }
}
const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
const spread = (Math.max(...times) - Math.min(...times)) / (times.reduce((sum, value) => sum + value, 0) / times.length);
assert.equal(spread, selected.spread);
assert(spread <= .05);
const usage = passageUsage(reference.plan);
assert.equal(usage.physicalBodies, 5);
assert.equal(usage.upperThenLowerBodies, 1);
assert.equal(usage.reused[0].model, '3');

const example = 'examples/二层上下复用_三步长稳定_摩擦1.0.json';
const scheme = read(resolve(directory, example));
WTrack.validate(scheme);
assert.equal(WTrack.inventory(scheme).issues.length, 0);
assert.deepEqual(scheme.ball, reference.scheme.ball);
assert.deepEqual(scheme.instances, reference.scheme.instances);
const platform = read(resolve(directory, 'platform-result.json'));
assert(platform.passed && platform.actualPlatformTraceMatched);
assert.equal(platform.goalTime_s, reference.simulation.goal_event.t);
assert.deepEqual(platform.ball, scheme.ball);
const platformValidation = read(resolve(directory, 'platform-validation.json'));
assert.equal(platformValidation.status, 200);
assert.equal(platformValidation.result.data.geometry_check.status, 'passed');
assert.deepEqual(platformValidation.result.data.geometry_check.issues, []);

const physicsPaths = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'];
for (const file of physicsPaths) assert.equal(sha(readFileSync(file)), reports.v1.protocol.protectedHashes[file]);
const runtime = resolve('algorithms/track_gnn'), manifest = read(resolve(runtime, 'runtime-manifest.json'));
assert.equal(sha(readFileSync(resolve(runtime, 'runtime-manifest.json'))),
    reports.v1.protocol.protectedHashes['algorithms/track_gnn/runtime-manifest.json']);
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(sha(readFileSync(resolve(runtime, file))), pin.sha256, file);
const testLog = readFileSync(resolve(directory, 'node-tests.log'), 'utf8');
assert(/^# fail 0$/m.test(testLog));
const testsPassed = Number(testLog.match(/^# pass (\d+)$/m)[1]);
const layoutSummary = ['v1', 'v2', 'curved', 'placement'].map(name => ({name,
    tested: reports[name].rows.length, defaultPassed: reports[name].rows.filter(row => row.label.status === 'success').length,
    stablePassed: reports[name].rows.filter(row => row.stability.passed).length}));
const receipt = {completed: true, objective: 'single-two-layer-stable-simulation-reference',
    stableReferenceCount: 1, kit: 4, usage, ball: scheme.ball, gravity_mps2: [0, 0, -9.81],
    measurements, spread, platform, example, exampleSHA256: sha(readFileSync(resolve(directory, example))),
    sourcePins, resultPins, recordPins, layouts: layoutSummary,
    numericalControls: reports.contact.rows.length, ballParameterControls: reports.material.rows.length,
    runtimeFilesVerified: Object.keys(manifest.entries).length, activeModelId: manifest.modelId,
    activeAutomaticDesignBall: {radius_m: .008, initial_speed_mps: .85, friction: .2, restitution: .05},
    testsPassed, fromEmptyGNN: false, realWorldValidated: false, trainingAdmission: false,
    nextScope: 'Extend this stable local reference and test the selected material setting on additional structures and inventories.'};
writeFileSync(resolve(directory, 'delivery.json'), JSON.stringify(receipt, null, 2) + '\n');

const lines = ['# 二层稳定仿真基准', '',
    '本轮获得1条二层稳定基准，采用随机04原始16块库存，共放置5块实体。同一3号实体先经过72 mm处通道，后经过48 mm处通道，库存按实体扣除一次。4号与10号承担承托，10号也参与通行。', '',
    '稳定结果沿用原5块布局，将该方案的摩擦系数由0.2调为1.0。重力9.81 m/s²，初速度0.85 m/s，恢复系数0.05，球半径8 mm。求解迭代8次、预测接触距离2 mm及原始碰撞网格用于该基准。', '',
    '## 三种步长复核', '',
    '| 求解频率/Hz | 步长/ms | 结果 | 有效运动时间/s |',
    '| --- | --- | --- | --- |',
    ...measurements.map(row => `| ${row.frequency} | ${(1000 / row.frequency).toFixed(6)} | 完整按序通过并进入MK | ${row.label.successfulEffectiveMotionTime_s.toFixed(6)} |`), '',
    `时间相对极差按(最大值−最小值)/均值计算，为${(spread * 100).toFixed(2)}%，通过预设5%标准。三次均通过原始网格净空/能量质量检查，最大采样穿入约${Math.max(...measurements.map(row => row.quality.maxSampledPenetration_mm)).toFixed(4)} mm。`, '',
    '## 平台复核与使用', '',
    `平台方案验证接口接受导出JSON，库存与几何检查通过。服务器正常滚珠仿真任务${platform.jobId}成功，终点时刻${platform.goalTime_s.toFixed(4)} s。平台轨迹、终点事件、终止状态等字段与离线默认步长结果完全匹配。`, '',
    `导出文件为 [二层上下复用_三步长稳定_摩擦1.0.json](<${resolve(directory, example).replaceAll('\\', '/')}>)。在平台的虚拟搭建页面点击“导入方案”，选择该文件，再运行滚珠仿真。JSON携带随机04套装和摩擦1.0。`, '',
    '平台GNN自动设计当前使用摩擦0.2。本次单方案基准使用摩擦1.0，适用其他结构和库存的范围仍需追加验证。', '',
    '## 本轮搜索范围', '',
    '| 对照类别 | 已验证布局数 | 默认通过 | 三步长稳定 |',
    '| --- | --- | --- | --- |',
    ...layoutSummary.map(row => `| ${row.name} | ${row.tested} | ${row.defaultPassed} | ${row.stablePassed} |`), '',
    'v1调整相同端口位置下的型号与姿态，v2采用11号侧口下降和下层返回接法，curved验证原始12号与曲线接收族，placement检验整轨平移。布局对照均采用摩擦0.2。默认成功方案按1920/7680 Hz继续复核，出现失败时提前结束该方案的稳定性检查。', '',
    `另完成${receipt.numericalControls}组离线接触求解设置对照和${receipt.ballParameterControls}组球体参数对照。最终选定的单方案基准采用摩擦1.0及原数值求解设置。`, '',
    '## 验收范围', '',
    `现有复用专项测试${testsPassed}项通过。平台运行模块${receipt.runtimeFilesVerified}个文件校验通过，三份共享物理引擎摘要一致。`, '',
    '该结果来自局部方案验证，包含2层、5块实体。当前证据覆盖这一条轨道的三步长稳定性和平台复现。实物标定、其他库存的适用性以及更长轨道仍在后续验证范围。', '',
    '下一步以此为基准逐段延长，在新参数下复核更多结构，并为成功与失败样本记录完整物理参数。', ''];
writeFileSync(resolve(directory, '验收报告.md'), lines.join('\n'));
console.log(JSON.stringify({completed: true, stableReferenceCount: 1, spread,
    platformGoalTime_s: platform.goalTime_s, layouts: layoutSummary,
    runtimeFilesVerified: receipt.runtimeFilesVerified, testsPassed, example: resolve(directory, example)}));
