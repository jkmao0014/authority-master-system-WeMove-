import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, renameSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
const {WCode} = require('../packages/compiled/core.cjs');
const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const directory = resolve('output/gnn-kit-refinement/v1');
const report = read(resolve(directory, 'report.json'));
assert.equal(report.kits.length, 12);
const cases = read('output/gnn-cache/v1/api-cases.json');
const origin = process.env.WEMOVE_LOCAL_URL ?? 'http://127.0.0.1:5173';
async function api(path, method = 'GET', body) {
    const response = await fetch(origin + '/api/v1/' + path, {method,
        headers: {'Content-Type': 'application/json'}, body: body === undefined ? undefined : JSON.stringify(body)});
    const value = await response.json();
    assert(response.ok && !value.error, JSON.stringify(value));
    return value.data;
}
const model = await api('gnn/model');
assert.equal(model.rendered.nativeEngineSHA256, report.physicsSHA256);
const createdAt = new Date().toISOString(), expiresAt = new Date(Date.now() + 7 * 86400000).toISOString();
const index = {version: report.version, createdAt, expiresAt,
    physicsSignature: WCode.sha256(WCode.canonical({engine: model.rendered.nativeEngineSHA256,
        catalog: model.catalogModelHashes, ball: model.rendered.profile.ball,
        numerics: model.rendered.numericalSettings, gravity_mps2: 9.81})),
    runtimeSHA256: report.runtimeSHA256, physicsSHA256: report.physicsSHA256,
    source: 'Finite GNN searches plus physically screened local extension and stock-compatible real-channel replacement. Development selection.',
    frequencies: report.frequencies, relativeSpreadLimit: report.relativeSpreadLimit, kits: []};
const schemesDirectory = resolve(directory, 'schemes');
mkdirSync(schemesDirectory, {recursive: true});
mkdirSync(resolve(directory, 'platform-jobs'), {recursive: true});
const existing = [];
for (let page = 1; ; page++) {
    const batch = await api('track-schemes?project_id=' + cases[0].projectId + '&page_size=100&page=' + page);
    existing.push(...batch);
    if (batch.length < 100) break;
}
for (const test of cases) {
    const prefix = 'kit-' + String(test.number).padStart(2, '0');
    const result = read(resolve(directory, 'kits', prefix + '.json'));
    const baseline = read(resolve('output/gnn-length-search/v1', prefix + '-platform-design.json'));
    const context = await api('gnn/scheme', 'POST', {searchId: baseline.searchId, candidateId: result.baseline.candidateId});
    assert.equal(context.kit.id, test.kitId);
    assert.equal(context.kit.version, test.kitVersion);
    const selected = result.selected, scheme = structuredClone(selected.entry.static.scheme);
    assert.equal(selected.productionParity.passed, true);
    assert.equal(selected.verification.stable, true);
    assert(selected.entry.prediction.totalEntities <= 16);
    const kit = context.kit;
    const definitions = new Map(kit.data.items.map(item => [item.definition.model_id, item.definition]));
    for (const [ref, definition] of Object.entries(scheme.definitions)) {
        const original = definitions.get(definition.model_id);
        assert(original && original.model_sha256 === definition.model_sha256);
        scheme.definitions[ref] = structuredClone(original);
    }
    scheme.kit = kit;
    scheme.scheme_id = 'kit-refined-' + test.kitId + '-' + selected.entry.candidateId;
    scheme.name = '库存优化 · 随机' + String(test.number).padStart(2, '0') + ' · ' + selected.entry.prediction.functionalEntities + '通行块 · 三步长复核';
    scheme.description = '阶段三有限候选中的实测最长稳定方案。多组GNN搜索与局部延长筛选，原始库存总数16，允许剩余。三个步长均完整按序到达MK，时间波动不超过5%。候选 ' + selected.entry.candidateId;
    const checked = await api('track-schemes/validate', 'POST', {scheme});
    assert(checked.scheme, 'Missing validated scheme');
    const valid = checked.scheme;
    const schemeSHA256 = WCode.sha256(WCode.canonical(valid));
    let resource = existing.find(row => row.data?.scheme_id === valid.scheme_id
        && WCode.sha256(WCode.canonical(row.data)) === schemeSHA256);
    if (!resource) resource = await api('track-schemes', 'POST', {name: valid.name, project_id: test.projectId, data: valid});
    assert.equal(WCode.sha256(WCode.canonical(resource.data)), schemeSHA256);
    writeFileSync(resolve(schemesDirectory, prefix + '.json'), JSON.stringify(resource.data, null, 2) + '\n');
    const jobFile = resolve(directory, 'platform-jobs', prefix + '.json');
    let saved = existsSync(jobFile) ? read(jobFile) : null;
    if (!saved || saved.schemeSHA256 !== schemeSHA256) {
        saved = {schemeSHA256, job: await api('marble-simulation-jobs', 'POST', {project_id: test.projectId, scheme: resource.data})};
        writeFileSync(jobFile, JSON.stringify(saved) + '\n');
    }
    let job = saved.job;
    for (let attempt = 0; ['queued', 'running'].includes(job.status) && attempt < 300; attempt++) {
        await new Promise(done => setTimeout(done, 1000));
        job = await api('jobs/' + job.id);
    }
    writeFileSync(jobFile, JSON.stringify({schemeSHA256, job}) + '\n');
    assert.equal(job.status, 'succeeded', JSON.stringify(job.error));
    const simulation = job.result.outputs.simulation;
    assert.equal(simulation.reached, true);
    assert.deepEqual(simulation.gravity_mps2, [0, 0, -9.81]);
    assert.deepEqual(simulation.ball, valid.ball);
    assert.equal(simulation.time_step_s, 1 / 3840);
    assert.equal(simulation.observation_time_step_s, 1 / 240);
    assert.equal(simulation.solver_substeps, 16);
    assert(Math.abs(simulation.goal_reached_at_s - selected.label.successfulEffectiveMotionTime_s) <= 1 / 240 + 1e-9,
        'Platform goal time differs from the verified candidate');
    index.kits.push({kitNumber: test.number, kitId: kit.id, kitVersion: kit.version, kitSHA256: kit.sha256,
        projectId: test.projectId, resourceId: resource.id, schemeSHA256, candidateId: selected.entry.candidateId,
        functionalEntities: selected.entry.prediction.functionalEntities, supportEntities: selected.entry.prediction.supportEntities,
        actualLayers: selected.entry.prediction.actualLayers, time_s: selected.label.successfulEffectiveMotionTime_s,
        stepStable: true, relativeSpread: selected.verification.relativeSpread,
        baselineTime_s: result.baseline.time_s, origins: selected.origins,
        platformJobId: job.id, platformGoalTime_s: simulation.goal_reached_at_s});
    console.log(JSON.stringify(index.kits.at(-1)));
}
writeFileSync(resolve(directory, 'platform-index.json'), JSON.stringify(index, null, 2) + '\n');
const destination = resolve('apps/web/public/gnn_inventory_refinement_v1.json');
writeFileSync(destination + '.tmp', JSON.stringify(index, null, 2) + '\n');
renameSync(destination + '.tmp', destination);
console.log(JSON.stringify({published: index.kits.length, expiresAt}));
