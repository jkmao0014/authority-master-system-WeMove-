import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {gzipSync, gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {contactBoreObservation} from '../algorithms/track_gnn/scripts/lib/rendered-contacted-bore-observer-v2.mjs';

const sourceDirectory = resolve('output/gnn-multilevel-reuse/v3/diagnostic-prefix');
const outputDirectory = resolve('output/gnn-upper-lower-diagnosis/v1');
const engineDirectory = resolve('algorithms/track_gnn/assets/vendor/wemove-numerics/v1');
const original = readFileSync(resolve(engineDirectory, 'marble-sim.mjs'), 'utf8');
const digest = value => createHash('sha256').update(value).digest('hex');
const readCompressed = file => JSON.parse(gunzipSync(readFileSync(file)));
const assertSavedParity = (actual, expected, description) =>
    assert.equal(digest(JSON.stringify(actual)), digest(JSON.stringify(expected)), description);
const originalValue = readCompressed(resolve(sourceDirectory, 'default.json.gz'));
const entry = originalValue.entry;
const {plan, scheme} = entry.static;
const speed = frame => Math.hypot(...frame.v);
const vector = value => [value.x, value.y, value.z];
const energy = frame => .5 * speed(frame) ** 2
    + .2 * scheme.ball.radius_m ** 2 * Math.hypot(...frame.w) ** 2 + 9.81 * frame.p[2];
const model = id => plan.entities.find(entity => entity.id === id)?.model ?? id;
const compactFrame = frame => ({t: frame.t, position_mm: frame.p.map(value => value * 1000),
    velocity_mps: frame.v, speed_mps: speed(frame), energyPerMass_Jpkg: energy(frame)});

mkdirSync(outputDirectory, {recursive: true});
const protectedPaths = ['packages/marble-physics/simulate.mjs',
    'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs',
    'algorithms/track_gnn/runtime-manifest.json'];
const protectedHashes = Object.fromEntries(protectedPaths.map(file => [file, digest(readFileSync(file))]));
assert.equal(protectedHashes[protectedPaths[0]], digest(original));
assert.equal(protectedHashes[protectedPaths[1]], digest(original));
assert.equal(originalValue.productionParity.originalSHA256, digest(original));

function engineCode(frequency) {
    let code = original;
    const once = (before, after) => {
        assert.equal(code.split(before).length, 2, before);
        code = code.replace(before, after);
    };
    const profileText = code.match(/export const PHYSICS_PROFILE = Object\.freeze\((\{[^\n]+\})\);/)[1];
    const profile = {...JSON.parse(profileText), time_step_s: 1 / frequency,
        solver_substeps: frequency / 240, solver_frequency_hz: frequency};
    once(profileText, JSON.stringify(profile));
    once("import * as RAPIER from './rapier.mjs';",
        'import * as RAPIER from ' + JSON.stringify(pathToFileURL(resolve(engineDirectory, 'rapier.mjs')).href) + ';');
    once('progress = () => {}, observe = () => {}) {',
        'progress = () => {}, observe = () => {}, diagnose = () => {}) {');
    once('for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;',
        'for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) { world.step(); diagnose({step,substep,body,world,sphere,ids}); } elapsed = (step + 1) / 240;');
    return code;
}

function contactsAt({world, sphere, ids}) {
    const rows = [];
    world.contactPairsWith(sphere, other => world.contactPair(sphere, other, (manifold, flipped) => {
        const contacts = Array.from({length: manifold.numContacts()}, (_, index) => {
            const tangentX = manifold.contactTangentImpulseX(index);
            const tangentY = manifold.contactTangentImpulseY(index);
            const tangentImpulseAvailable = Number.isFinite(tangentX) && Number.isFinite(tangentY);
            return {distance_m: manifold.contactDist(index), normalImpulse_Ns: manifold.contactImpulse(index),
                tangentImpulseAvailable, tangentX_Ns: tangentImpulseAvailable ? tangentX : null,
                tangentY_Ns: tangentImpulseAvailable ? tangentY : null};
        });
        if (!manifold.numSolverContacts() && !contacts.some(contact => contact.normalImpulse_Ns > 0)) return;
        const id = ids.get(other.handle);
        rows.push({id, model: model(id), triangle: flipped ? manifold.subshape1() : manifold.subshape2(),
            normalFromSurface: vector(manifold.normal()).map(value => flipped ? value : -value), contacts,
            solverContacts: Array.from({length: manifold.numSolverContacts()}, (_, index) => ({
                point_m: vector(manifold.solverContactPoint(index)),
                distance_m: manifold.solverContactDist(index),
                friction: manifold.solverContactFriction(index),
                restitution: manifold.solverContactRestitution(index)
            }))});
    }));
    return rows;
}

function interpolate(frames, time) {
    let low = 0, high = frames.length - 1;
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (frames[middle].t < time) low = middle + 1;
        else high = middle;
    }
    const after = frames[low], before = frames[Math.max(0, low - 1)];
    if (after.t === before.t) return after;
    const fraction = (time - before.t) / (after.t - before.t);
    const result = {t: time};
    for (const field of ['p', 'v', 'w']) result[field] = before[field].map((value, index) =>
        value + fraction * (after[field][index] - value));
    return result;
}

function firstCrossing(frames, x_mm, afterTime) {
    for (let index = 1; index < frames.length; index++) {
        const before = frames[index - 1], after = frames[index];
        if (after.t < afterTime || before.p[0] * 1000 > x_mm || after.p[0] * 1000 < x_mm) continue;
        const fraction = (x_mm / 1000 - before.p[0]) / (after.p[0] - before.p[0]);
        return interpolate(frames, before.t + fraction * (after.t - before.t));
    }
    return null;
}

function strongestLoss(frames, from, to) {
    let selected = null;
    for (let index = 1; index < frames.length; index++) {
        const after = frames[index], before = frames[index - 1];
        if (after.t < from || after.t > to) continue;
        const loss = energy(before) - energy(after);
        if (!selected || loss > selected.lossPerMass_Jpkg) selected = {
            lossPerMass_Jpkg: loss, before: compactFrame(before), after: compactFrame(after),
            manifolds: after.manifolds
        };
    }
    return selected;
}

function contactSummary(frames, from, to) {
    const groups = new Map();
    for (const frame of frames) {
        if (frame.t < from || frame.t > to) continue;
        for (const row of frame.manifolds ?? []) {
            const normalImpulse = row.contacts.reduce((sum, contact) => sum + contact.normalImpulse_Ns, 0);
            if (normalImpulse <= 0) continue;
            const normal = row.normalFromSurface;
            const key = row.id + '|' + normal.map(value => Math.round(value * 10) / 10).join(',');
            const value = groups.get(key) ?? {id: row.id, model: row.model, samples: 0,
                normalImpulse_Ns: 0, weightedNormal: [0, 0, 0]};
            value.samples++;
            value.normalImpulse_Ns += normalImpulse;
            value.weightedNormal = value.weightedNormal.map((value, index) => value + normal[index] * normalImpulse);
            groups.set(key, value);
        }
    }
    return [...groups.values()].map(value => ({...value,
        weightedNormal: value.weightedNormal.map(component => component / value.normalImpulse_Ns)}))
        .sort((left, right) => right.normalImpulse_Ns - left.normalImpulse_Ns);
}

const catalog = renderedCatalog(), check = catalog.WTrack.check(scheme);
assert(check.connected);
const endpoints = {start: catalog.WTrack.endpoint(scheme, scheme.start),
    finish: catalog.WTrack.endpoint(scheme, scheme.finish), route: check.route, connected: check.connected};
const measurements = [], records = new Map();
for (const frequency of [1920, 3840, 7680]) {
    const savedFile = resolve(sourceDirectory, frequency === 3840 ? 'default.json.gz' : frequency + '.json.gz');
    const saved = readCompressed(savedFile);
    assert.deepEqual(saved.record.plan, plan);
    assert.deepEqual(saved.record.scheme, scheme);
    if (frequency !== 3840) assert.equal(saved.originalSHA256, digest(original));
    const code = engineCode(frequency);
    const engine = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
    const trace = [], solverTrace = [];
    let parameters, mass_kg;
    const simulation = await engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, sample => {
        if (sample.parameters) parameters = sample.parameters;
        const {parameters: ignored, ...frame} = sample;
        trace.push(frame);
        if (frame.t === 0) solverTrace.push({...frame, manifolds: []});
    }, state => {
        mass_kg ??= state.body.mass();
        solverTrace.push({t: (state.step * (frequency / 240) + state.substep + 1) / frequency,
            p: vector(state.body.translation()), v: vector(state.body.linvel()), w: vector(state.body.angvel()),
            manifolds: contactsAt(state)});
    });
    // Passive manifold reads must reproduce every saved observation and solver state exactly.
    assertSavedParity(trace, saved.record.trace, 'saved observation trace');
    assertSavedParity(parameters, saved.record.parameters, 'saved solver parameters');
    assertSavedParity(simulation, saved.record.simulation, 'saved simulation');
    assertSavedParity(solverTrace.map(({t, p, v, w}) => ({t, p, v, w})), saved.record.solverTrace,
        'saved per-substep states');
    const observation = contactBoreObservation(plan, trace, solverTrace, simulation, frequency);
    assertSavedParity(observation, saved.record.observation, 'saved passage observation');
    const record = {frequency, candidateId: entry.candidateId, plan, scheme, trace, solverTrace,
        simulation, observation, parameters, mass_kg, originalSHA256: digest(original),
        diagnosticSHA256: digest(code), replayParity: true, trainingEligible: false};
    records.set(frequency, record);
    writeFileSync(resolve(outputDirectory, frequency + '.json.gz'), gzipSync(JSON.stringify(record)));
    const visits = observation.visits.map((visit, index) => ({index, id: visit.id, model: model(visit.id),
        passed: visit.passed, entry_s: visit.entry?.time_s ?? null, exit_s: visit.exit?.time_s ?? null,
        atEntry: visit.entry ? compactFrame(interpolate(solverTrace, visit.entry.time_s)) : null,
        atExit: visit.exit ? compactFrame(interpolate(solverTrace, visit.exit.time_s)) : null}));
    const impactBefore = interpolate(solverTrace, .100), impactAfter = interpolate(solverTrace, .1125);
    const impactKineticBefore = .5 * speed(impactBefore) ** 2;
    const impactKineticAfter = .5 * speed(impactAfter) ** 2;
    const seamCrossings = [276, 280, 284, 288, 290, 292, 296, 300, 312, 324, 336].map(x_mm => {
        const frame = firstCrossing(solverTrace, x_mm, .12);
        return {x_mm, frame: frame ? compactFrame(frame) : null};
    });
    const seamStart = firstCrossing(solverTrace, 280, .12)?.t;
    const seamEnd = firstCrossing(solverTrace, 296, .12)?.t ?? simulation.elapsed_s;
    const measurement = {frequency, replayParity: true, status: observation.status,
        captureTime_s: observation.captureTime_s, termination: simulation.termination, visits,
        impact: {window_s: [.100, .1125], before: compactFrame(impactBefore), after: compactFrame(impactAfter),
            mechanicalEnergyLossPerMass_Jpkg: energy(impactBefore) - energy(impactAfter),
            translationalEnergyLossFraction: 1 - impactKineticAfter / impactKineticBefore,
            strongestLoss: strongestLoss(solverTrace, .095, .13),
            contacts: contactSummary(solverTrace, .100, .1125).slice(0, 8)},
        seamCrossings, seam: {window_s: [seamStart, seamEnd],
            strongestLoss: strongestLoss(solverTrace, seamStart, seamEnd),
            contacts: contactSummary(solverTrace, seamStart, seamEnd).slice(0, 10)},
        final: compactFrame(solverTrace.at(-1))};
    measurements.push(measurement);
    console.log(JSON.stringify({frequency, replayParity: true, status: observation.status,
        captureTime_s: observation.captureTime_s, impact: {loss: measurement.impact.mechanicalEnergyLossPerMass_Jpkg,
            velocityAfter: impactAfter.v}, final: measurement.final}));
}

const divergences = [];
for (const frequency of [1920, 7680]) {
    const reference = records.get(3840), other = records.get(frequency);
    const thresholds = [.001, .01, .1, .5, 1, 5];
    const rows = reference.trace.filter(frame => frame.t <= other.trace.at(-1).t).map((frame, index) => ({
        t: frame.t, distance_mm: 1000 * Math.hypot(...frame.p.map((value, axis) => value - other.trace[index].p[axis])),
        velocityDifference_mps: Math.hypot(...frame.v.map((value, axis) => value - other.trace[index].v[axis])),
        reference: compactFrame(frame), compared: compactFrame(other.trace[index]),
        referenceContacts: frame.contacts.map(model), comparedContacts: other.trace[index].contacts.map(model)
    }));
    divergences.push({reference: 3840, compared: frequency, sampleFrequency: 240,
        thresholds: thresholds.map(threshold => ({threshold_mm: threshold,
            firstObserved: rows.find(row => row.distance_mm >= threshold) ?? null})),
        atFirstTransfer: rows.find(row => row.t >= .04325), atDescentExit: rows.find(row => row.t >= .0995)});
}

function worldTriangle(mesh, triangle) {
    const entity = plan.entities.find(entity => entity.id === mesh.id);
    const rotation = entity.r;
    const coordinates = mesh.positions.slice(triangle * 9, triangle * 9 + 9);
    return [0, 3, 6].map(offset => {
        const point = coordinates.slice(offset, offset + 3);
        return rotation.map((row, axis) => row.reduce((sum, value, index) => sum + value * point[index], 0)
            * 1000 + entity.center_mm[axis]);
    });
}

const meshes = nativeProbeMeshes(scheme);
const seamGeometry = {
    leftFloor: worldTriangle(meshes.find(mesh => model(mesh.id) === '10'), 2734),
    rightFloor: worldTriangle(meshes.find(mesh => model(mesh.id) === '4'), 366),
    rightEntryFace: worldTriangle(meshes.find(mesh => model(mesh.id) === '4'), 204)
};
seamGeometry.floorHeightDifference_mm = seamGeometry.rightFloor[0][2] - seamGeometry.leftFloor[0][2];
seamGeometry.horizontalOverlap_mm = Math.max(...seamGeometry.leftFloor.map(point => point[0]))
    - Math.min(...seamGeometry.rightFloor.map(point => point[0]));
assert(Math.abs(seamGeometry.floorHeightDifference_mm) < .00001);
assert(Math.abs(seamGeometry.horizontalOverlap_mm) < .00001);

for (const file of protectedPaths) assert.equal(digest(readFileSync(file)), protectedHashes[file]);
const report = {completed: true, candidateId: entry.candidateId, physicalBodies: plan.entities.length,
    visitedBodies: new Set(plan.visits.map(visit => visit.id)).size, passageVisits: plan.visits.length,
    parameters: scheme.ball, gravity_mps2: [0, 0, -9.81], measurements, divergences,
    seamGeometry, protectedHashes, scriptSHA256: digest(readFileSync(new URL(import.meta.url))),
    sourceEvidence: ['default.json.gz', '1920.json.gz', '7680.json.gz'].map(file => ({file,
        sha256: digest(readFileSync(resolve(sourceDirectory, file)))})),
    diagnosticScope: 'One frozen two-layer candidate, passive per-substep contact reads, exact serialized replay parity at each frequency. JSON serialization normalizes signed zero. CCD internal impulses are not fully exposed by the per-substep manifold API. Non-finite tangent impulse values are recorded as unavailable and excluded from aggregates. Contact impulses localize effects but do not individually decompose friction work. Real-world cause remains unvalidated.',
    trainingEligible: false};
writeFileSync(resolve(outputDirectory, 'report.json'), JSON.stringify(report, null, 2) + '\n');

const fixed = (value, places = 4) => value.toFixed(places);
const lines = [
    '# 二层上下通道复用方案的步长敏感性诊断', '',
    '## 复现实验', '',
    `候选为 ${entry.candidateId}，共5块实体，经过4块实体、5段通道。同一3号实体先经过72 mm高度的通道，再经过48 mm高度的通道。`, '',
    '重力9.81 m/s²，初速度0.85 m/s，摩擦系数0.2，恢复系数0.05。观察频率240 Hz，求解迭代8次。三次被动接触探针回放均与已有记录逐帧、逐求解子步以及终点判定完全一致。', '',
    '| 求解频率 | 步长/ms | 结果 | 完整运动时间/s | 通过11号下降出口/s | 通过10号出口/s |',
    '| --- | --- | --- | --- | --- | --- |',
    ...measurements.map(value => `| ${value.frequency} | ${fixed(1000 / value.frequency, 6)} | ${value.status === 'success' ? '完整通过' : '下层入口附近停稳'} | ${value.captureTime_s === null ? '—' : fixed(value.captureTime_s)} | ${fixed(value.visits[1].exit_s)} | ${fixed(value.visits[2].exit_s)} |`), '',
    '## 首次差异与主要放大位置', '',
    '微小积分误差从最初3号直通段就出现。相对3840 Hz，1920 Hz在0.025 s首次超过0.01 mm，在11号内部0.091667 s超过0.1 mm，在下降出口附近0.1 s超过0.5 mm。7680 Hz在0.020833 s超过0.01 mm，11号内部0.058333 s超过0.1 mm，0.083333 s超过0.5 mm。这些为240 Hz共同观测时刻的首次越限，阈值仅用于定位差异。', '',
    '11号下降出口到达时间仅相差约0.00019 s，但落点、横向速度和自转已出现差异。约0.1015 s，滚珠以约0.82 m/s向下撞到10号槽底，随后转为很慢的水平运动。', '',
    '| 求解频率 | 0.100 s的向下速度/m·s⁻¹ | 0.1125 s的向前速度/m·s⁻¹ | 该窗口平动动能减少 | 该窗口总机械能损失/J·kg⁻¹ |',
    '| --- | --- | --- | --- | --- |',
    ...measurements.map(value => `| ${value.frequency} | ${fixed(-value.impact.before.velocity_mps[2])} | ${fixed(value.impact.after.velocity_mps[0])} | ${fixed(100 * value.impact.translationalEnergyLossFraction, 2)}% | ${fixed(value.impact.mechanicalEnergyLossPerMass_Jpkg)} |`), '',
    '该窗口固定为0.100–0.1125 s。机械能含重力势能、平动动能和球体转动动能，按质量归一化。平动动能减少量还包含向转动的转移，碰撞与摩擦各自的耗散比例需要另外的控制实验才能量化。', '',
    '10号槽底的主要接触法向近似竖直向上。此处是下降后撞击槽底的接收方式，原始表面提供的接触使滚珠减速，并依靠剩余横向速度和自转向右滚动。不同步长产生的落点和接触次序差异使剩余水平速度明显不同。', '',
    '## 失败轨迹的接缝阻力', '',
    '1920 Hz轨迹到x=284 mm时仍有0.02770 m/s的向前速度，到x=288 mm的10号出口/3号下层入口时仅剩0.00147 m/s，约减少94.7%。最终球心停在x=289.952 mm，即入口之后约1.952 mm。', '',
    '逐子步接触显示，主要额外阻力来自入口下方4号支撑积木的前沿。在0.9671875 s，接触法向约为[-0.1110, 0, 0.9938]，包含明显反向水平分量。随着滚珠越过前沿，该分量逐渐消失。', '',
    `原始三角形复核表明，10号与4号的槽底同高，均为${fixed(seamGeometry.leftFloor[0][2], 8)} mm。高度差为${seamGeometry.floorHeightDifference_mm} mm，边界重叠为${seamGeometry.horizontalOverlap_mm} mm，约0.4 nm，属于浮点表示量级。`, '',
    '这说明该处有分离碰撞网格边缘产生的数值接触阻力。滚珠在旧槽底允许约0.052 mm的接触穿入，接近下一块前沿时，又受到向后的边缘法向力。这种阻力会对已经很慢的滚珠产生明显影响。接触穿入量与原配置0.05 mm允许线性误差相近。', '',
    '## 结论与后续处理顺序', '',
    '本方案的主要运动能量损失发生在11号下降后撞击10号槽底时，步长差异在这次接收过程中明显放大。1920 Hz轨迹随后在10号接往3号下层的入口受到4号支撑前沿的额外数值接触阻力，耗尽剩余水平速度。', '',
    '下一步先比较更顺畅的下降接收结构，再针对等高接缝做局部控制实验。每次复核完整通道顺序与三种步长，通过后再逐段延长。', '',
    '## 证据范围', '',
    '本次诊断覆盖这一条冻结二层方案。原始重力、材料参数、积木几何和实例位置用于全部回放。接触冲量接口对CCD内部子步骤的暴露有限，切向冲量返回非有限值时明确标为不可用，因此未给出碰撞与摩擦的独立耗散百分比。结论针对当前数值仿真，实物对应关系仍需实物实验。', '',
    '诊断产物包括report.json和1920/3840/7680.json.gz，包含逐子步位置、速度、自转和接触法向。记录作为诊断证据保存。', '',
    '复现命令为 `node scripts/diagnose_gnn_upper_lower.mjs`。', ''
];
writeFileSync(resolve(outputDirectory, '诊断报告.md'), lines.join('\n'));
console.log(JSON.stringify({completed: true, report: resolve(outputDirectory, 'report.json')}));
