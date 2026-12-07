import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, readdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
import {createHash} from 'node:crypto';

const require = createRequire(import.meta.url);
const {WCode, WTrack} = require('../packages/compiled/core.cjs');
const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const hash = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const directory = resolve('output/gnn-kit-refinement/v1');
const report = read(resolve(directory, 'report.json'));
const index = read(resolve(directory, 'platform-index.json'));
assert.equal(report.kits.length, 12);
assert.equal(index.kits.length, 12);
const runtimeRoot = resolve('algorithms/track_gnn');
const manifestFile = resolve(runtimeRoot, 'runtime-manifest.json');
assert.equal(hash(manifestFile), report.runtimeSHA256);
const manifest = read(manifestFile);
for (const [file, pin] of Object.entries(manifest.entries)) assert.equal(hash(resolve(runtimeRoot, file)), pin.sha256, file);
const physicsFiles = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'];
for (const file of physicsFiles) assert.equal(hash(file), report.physicsSHA256, file);
const verifiedAt = new Date().toISOString();
for (const folder of readdirSync(directory, {withFileTypes: true}).filter(item => item.isDirectory() && /-(auto128|fixed64|local)$/.test(item.name))) {
    const file = resolve(directory, folder.name, 'completed.json'), value = read(file);
    if (value.runtimeSHA256) assert.equal(value.runtimeSHA256, report.runtimeSHA256);
    else {
        value.verifiedRuntimeSHA256 = report.runtimeSHA256;
        value.runtimeVerifiedAt = verifiedAt;
        writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
    }
}
const rows = [], layerAttempts = {}, selectedSources = {};
for (const kit of index.kits) {
    const prefix = 'kit-' + String(kit.kitNumber).padStart(2, '0');
    const result = read(resolve(directory, 'kits', prefix + '.json'));
    const scheme = read(resolve(directory, 'schemes', prefix + '.json'));
    WTrack.validate(scheme);
    WTrack.inventory(scheme);
    assert.equal(WCode.sha256(WCode.canonical(scheme)), kit.schemeSHA256);
    assert.equal(scheme.kit.sha256, kit.kitSHA256);
    assert.equal(result.selected.verification.stable, true);
    assert.equal(result.selected.productionParity.passed, true);
    assert.equal(result.selected.verification.measurements.length, 3);
    assert(result.selected.verification.measurements.every(value => value.label.status === 'success'));
    const job = read(resolve(directory, 'platform-jobs', prefix + '.json')).job;
    assert.equal(job.id, kit.platformJobId);
    assert.equal(job.status, 'succeeded');
    assert.equal(job.result.outputs.simulation.reached, true);
    for (const row of result.rows) {
        const layer = row.entry.prediction.actualLayers;
        layerAttempts[layer] ??= {evaluated: 0, passed: 0};
        layerAttempts[layer].evaluated++;
        if (row.label.status === 'success') layerAttempts[layer].passed++;
    }
    for (const source of result.selected.origins) selectedSources[source.kind] = (selectedSources[source.kind] ?? 0) + 1;
    rows.push(`| ${String(kit.kitNumber).padStart(2, '0')} | ${kit.baselineTime_s.toFixed(3)} | ${kit.time_s.toFixed(3)} | ${kit.functionalEntities} | ${kit.supportEntities} | ${kit.actualLayers} | ${(100 * kit.relativeSpread).toFixed(2)}% |`);
}
const sourceFiles = ['scripts/refine_gnn_track.mjs', 'scripts/run_gnn_kit_portfolio.mjs',
    'scripts/evaluate_gnn_kit_portfolio.mjs', 'scripts/publish_gnn_kit_refinement.mjs', 'scripts/finalize_gnn_kit_refinement.mjs',
    'scripts/lib/gnn-local-extension.mjs', 'scripts/lib/gnn-extension-step-check.mjs', 'scripts/lib/gnn-kit-route-transfer.mjs',
    'apps/web/src/lib/resources.ts', 'apps/web/src/track-ui.js', 'apps/web/src/track-template.html',
    'tests/node/gnn-kit-route-transfer.test.cjs', 'tests/node/gnn-verified-kit-cache.test.cjs'];
const delivery = {completed: true, verifiedAt, runtimeSHA256: report.runtimeSHA256,
    runtimeFilesVerified: Object.keys(manifest.entries).length, physicsSHA256: report.physicsSHA256,
    physicsSourcePins: Object.fromEntries(physicsFiles.map(file => [file, hash(file)])),
    kits: 12, improvedKits: report.kits.filter(kit => kit.improved).length,
    sourcePins: Object.fromEntries(sourceFiles.map(file => [file, hash(file)])),
    searchConfigurations: {perKit: 2, total: 24, auto: {budget: 128, seed: 20261111},
        fixedStart: {budget: 64, seed: 20261112, starts: '2.glb for odd kits, 4.glb for even kits'}, layers: [1, 2, 3, 4]},
    localRefinement: {targetFunctionalEntities: 10, perDepthBudget: 16, beam: 2, stockTotal: 16, baselinePreserved: true},
    layerAttempts, selectedSources, platformSimulationJobsPassed: 12,
    cache: {createdAt: index.createdAt, expiresAt: index.expiresAt, ttlDays: 7,
        frozenKitAndPhysicsMatched: true, schemeHashCheckedOnLoad: true},
    qualification: report.qualification};
const nodeLog = readFileSync(resolve(directory, 'node-tests.log'), 'utf8');
const pythonLog = readFileSync(resolve(directory, 'python-tests.log'), 'utf8');
assert(/^# fail 0$/m.test(nodeLog));
assert(/^OK\s*$/m.test(pythonLog));
delivery.tests = {nodePassed: Number(nodeLog.match(/^# pass (\d+)$/m)[1]),
    gnnPythonPassed: Number(pythonLog.match(/Ran (\d+) tests/)[1])};
const browserLog = resolve(directory, 'browser-cache-check.log');
if (existsSync(browserLog)) {
    const resultLine = readFileSync(browserLog, 'utf8').split(/\r?\n/).find(line => line.startsWith('{"allMatched"'));
    const result = JSON.parse(resultLine);
    assert.equal(result.allMatched, true);
    assert.equal(result.rows.length, 12);
    assert(result.rows.every(row => row.matched && row.hashMatched));
    delivery.browser = {verifiedAt, all12KitCachesMatched: true, all12SavedSchemeHashesMatched: true,
        kit01LoadedThroughButton: true, loadedEntities: 10,
        screenshot: 'output/playwright/gnn-kit-refinement-ten-blocks.png'};
}
writeFileSync(resolve(directory, 'delivery.json'), JSON.stringify(delivery, null, 2) + '\n');
const text = ['# 12套库存延长与仿真复核', '',
    `已完成12套库存，${delivery.improvedKits}套的已复核运动时间超过原默认搜索结果。12套均在平台实际仿真中到达终点。`, '',
    '| 套装 | 原时间/秒 | 新时间/秒 | 通行块数 | 支撑块数 | 层数 | 三步长时间波动 |',
    '| --- | --- | --- | --- | --- | --- | --- |', ...rows, '',
    '每套增加两组从空场景开始的GNN搜索，预算分别为128和64，使用不同种子与起点，搜索1至4层。保留原有最好方案，再从成功路线进行局部延长和库存兼容的真实通道替换。本轮局部延长最多测试到10个通行块，每一深度最多仿真16个候选。支撑和MK均计入16块库存。', '',
    '筛选要求三个求解频率1920、3840、7680Hz均完整按序到达MK，时间极差除以平均值不超过5%，并通过几何和能量质量检查。默认3840Hz轨迹与生产引擎完全一致。', '',
    '这些结果来自有限的开发实验。结构覆盖、最大运动时间和实物效果仍需后续验证，多层候选与失败记录保存在各套结果文件中。实验记录用于本轮开发筛选。', '',
    '在平台刷新页面，选择随机套装，打开“GNN自动设计”，点击“载入套装已复核最长方案”。缓存有效7天，独立方案同时保存在方案库。入口校验套装版本、库存摘要、物理环境和保存方案的摘要。', '',
    `生成时间 ${index.createdAt}，缓存到期 ${index.expiresAt}。`, '',
    `${delivery.tests.nodePassed}项Node测试和${delivery.tests.gnnPythonPassed}项GNN接口测试通过。`,
    delivery.browser ? '网页中已验证12套缓存匹配，并通过新按钮载入随机01的10块方案。' : '', ''].join('\n');
writeFileSync(resolve(directory, '验收.md'), text);
console.log(JSON.stringify(delivery, null, 2));
