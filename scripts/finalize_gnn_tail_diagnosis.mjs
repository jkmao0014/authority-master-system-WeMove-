import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from '../algorithms/track_gnn/scripts/lib/rendered-receiver-probe-v1.mjs';
import {applyR} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-tail-diagnosis/v1');
const read = file => JSON.parse(readFileSync(file));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const report = read(resolve(directory, 'report.json'));
assert(report.completed && report.cases.length === 24 && report.baselineReplaysExact);
for (const [file, pin] of Object.entries(report.protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
for (const [file, pin] of Object.entries(report.protocol.protectedHashes)) assert.equal(sha(readFileSync(file)), pin, file);
assert.equal(sha(readFileSync(report.protocol.sourceReport)), report.protocol.sourceReportSHA256);
for (const [file, pin] of Object.entries(report.recordPins)) assert.equal(sha(readFileSync(file)), pin, file);
const replay = name => {
    const row = report.replays.find(row => row.name === name); assert(row);
    assert.equal(sha(readFileSync(row.file)), row.sha256);
    const value = packed(row.file);
    assert.equal(sha(readFileSync(value.sourceFile)), value.sourceSHA256);
    assert.equal(value.originalSHA256, report.protocol.protectedHashes['packages/marble-physics/simulate.mjs']);
    assert(value.diagnosticOnly && value.trainingEligible === false);
    return {row, value};
};
for (const row of report.replays) {
    const {value} = replay(row.name);
    if (!row.control) assert(value.parity.passed && value.parity.exactObservationAndSolverTrace);
    else assert(value.parity.prefixMatchedThrough_s >= value.requestedControl.time_s);
}

const straight = replay('straight-2'), straightOpen = replay('straight-2-late-MK-disabled');
assert(!straight.row.summary.passedTail && straightOpen.row.summary.passedTail);
assert(straight.row.strongestOpposingMK.opposingFraction > .1);
const curved = replay('curve-8'), curvedOpen = replay('curve-8-late-MK-disabled');
assert(!curved.row.summary.passedTail && !curvedOpen.row.summary.passedTail);
const curveChecks = ['curve-5', 'curve-6', 'curve-7', 'curve-8'].map(name => {
    const baseline = replay(name), disabled = replay(name + '-late-MK-disabled');
    const statesIdentical = sha(JSON.stringify(baseline.value.record.solverTrace))
        === sha(JSON.stringify(disabled.value.record.solverTrace));
    if (name === 'curve-6') assert(disabled.row.summary.passedTail && baseline.row.strongestOpposingMK);
    else assert(statesIdentical && !baseline.row.strongestOpposingMK && !disabled.row.summary.passedTail);
    return {name, frequency: baseline.row.frequency, opposingMKImpulseObserved: Boolean(baseline.row.strongestOpposingMK),
        passedAfterMKDisabled: disabled.row.summary.passedTail, solverStatesIdenticalWithMKDisabled: statesIdentical,
        stoppedBeforeExit_mm: -baseline.row.summary.finalAxialToExit_mm};
});
const zero = replay('curve-8-zero-tail-friction');
const tailId = zero.value.record.plan.visits.at(-2).id;
const afterFrictionSwitch = zero.value.record.contact.filter(frame => frame.t > zero.value.applied.time_s + .002 && frame.t <= 2);
const tailContacts = afterFrictionSwitch.flatMap(frame => frame.manifolds.filter(contact => contact.id === tailId));
assert(tailContacts.length > 0);
assert(tailContacts.every(contact => contact.solverContacts.every(point => point.friction === 0)));
const atSwitch = zero.value.applied.frame;
const later = zero.value.record.solverTrace[Math.round(2 * zero.row.frequency)];
const speedAtSwitch = Math.hypot(...atSwitch.v), speedLater = Math.hypot(...later.v);
const speedLossFraction = 1 - speedLater / speedAtSwitch;
assert(speedLossFraction > .99);

const tail = zero.value.record.plan.entities.find(body => body.id === tailId);
const mesh = nativeProbeMeshes(zero.value.record.scheme).find(mesh => mesh.id === tailId);
function faceNormal(triangle) {
    const values = mesh.positions.slice(triangle * 9, triangle * 9 + 9);
    const points = [0, 3, 6].map(offset => applyR(tail.r, values.slice(offset, offset + 3)));
    const a = points[1].map((value, axis) => value - points[0][axis]);
    const b = points[2].map((value, axis) => value - points[0][axis]);
    const cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const length = Math.hypot(...cross);
    return length > 1e-15 ? cross.map(value => value / length) : null;
}
const dot = (a, b) => a.reduce((sum, value, axis) => sum + value * b[axis], 0);
const edgeEvents = [];
for (const frame of afterFrictionSwitch) {
    const before = zero.value.record.solverTrace[Math.round(frame.t * zero.row.frequency) - 1];
    for (const contact of frame.manifolds.filter(contact => contact.id === tailId && contact.normalImpulse_Ns > .00005)) {
        let face = faceNormal(contact.triangle); if (!face) continue;
        if (dot(face, contact.normalFromSurface) < 0) face = face.map(value => -value);
        const faceApproach = dot(face, before.v), actualApproach = dot(contact.normalFromSurface, before.v);
        if (Math.abs(faceApproach) < .0001 && actualApproach < -.0015) edgeEvents.push({
            time_s: frame.t, triangle: contact.triangle, geometricFaceNormal: face,
            contactNormal: contact.normalFromSurface, faceApproach_mps: faceApproach,
            contactApproach_mps: actualApproach, normalImpulse_Ns: contact.normalImpulse_Ns,
            angle_deg: Math.acos(Math.min(1, Math.max(-1, dot(face, contact.normalFromSurface)))) * 180 / Math.PI,
            position_mm: frame.p.map(value => value * 1000)});
    }
}
assert(edgeEvents.length > 0);
edgeEvents.sort((a, b) => -a.contactApproach_mps * a.normalImpulse_Ns
    - -b.contactApproach_mps * b.normalImpulse_Ns);
const edgeExample = edgeEvents.at(-1);
const rested = ['straight-2', 'curve-8'].map(name => {
    const original = replay(name).row, extended = replay(name + '-longer-rest-observation');
    assert.equal(extended.value.record.simulation.stop_policy.rest_s, 5);
    assert(!extended.row.summary.passedTail && extended.row.summary.captureTime_s === null);
    return {name, oldTermination_s: original.summary.termination.t, newTermination_s: extended.row.summary.termination.t,
        beforeAxial_mm: original.summary.finalAxialToExit_mm, afterAxial_mm: extended.row.summary.finalAxialToExit_mm};
});

const source = read(report.protocol.sourceReport), {WTrack} = renderedCatalog();
const frozen = read('output/gnn-kit-refinement/v1/schemes/kit-04.json').kit;
const frozenDefinitions = new Map(frozen.data.items.map(item => [item.definition.model_id, item.definition]));
mkdirSync(resolve(directory, 'examples'), {recursive: true});
const exported = [];
const labels = {'straight-2': '直轨在MK入口前受阻', 'curve-6': '弯道6默认通过_低频停住',
    'curve-8': '弯道8默认通过_低频停住', 'junction-12': '12号落入低通道', 'cross-4': '4号十字口继续直行'};
for (const [name, label] of Object.entries(labels)) {
    const original = replay(name).row;
    const sourceRow = source.rows.find(row => row.candidateId === original.candidateId);
    const entry = read(sourceRow.result.entryFile), scheme = structuredClone(entry.static.scheme);
    scheme.kit = frozen;
    for (const [key, definition] of Object.entries(scheme.definitions)) {
        const snapshot = frozenDefinitions.get(definition.model_id);
        assert.equal(snapshot.model_sha256, definition.model_sha256); scheme.definitions[key] = structuredClone(snapshot);
    }
    scheme.name = '下层延长诊断 · ' + label;
    scheme.description = `原始候选诊断。重力9.81，初速度0.85，摩擦1.0，恢复系数0.05。${label}。弯道例在默认3840Hz通过，在1920Hz停住。`;
    WTrack.validate(scheme); assert.equal(WTrack.inventory(scheme).issues.length, 0);
    const file = resolve(directory, 'examples', name + '.json');
    writeFileSync(file, JSON.stringify(scheme, null, 2) + '\n');
    exported.push({name, label, file, sha256: sha(readFileSync(file))});
}

const categoryNames = {'12-shared-junction': '12号共用腔体与低出口', 'straight-tail': '2/4/9号直轨接MK',
    'curved-tail': '5/6/7/8号弯道', 'open-cross-turn': '4号十字口选转弯'};
const plain = report.cases.filter(row => row.category === 'straight-tail');
const straightDistances = plain.map(row => -row.measurements[0].finalAxialToExit_mm);
const entrySpeeds = report.cases.map(row => row.measurements[0].forwardSpeedAtEntry_mps);
const junction = replay('junction-12').row, cross = replay('cross-4').row;
assert(junction.summary.maximumDropBelowInput_mm > 30);
assert(cross.summary.unexpectedExits.some(value => value.world.normal[0] === 1));
assert(report.cases.filter(row => row.category === '12-shared-junction')
    .every(row => row.measurements[0].maximumDropBelowInput_mm > 8));
const receipt = {completed: true, candidates: report.cases.length, groups: report.groups,
    baselineReplaysExact: report.replays.filter(row => !row.control).length,
    diagnosticControls: report.replays.filter(row => row.control).length,
    straightStopBeforeMK_mm: {minimum: Math.min(...straightDistances), maximum: Math.max(...straightDistances)},
    tailEntrySpeed_mps: {minimum: Math.min(...entrySpeeds), maximum: Math.max(...entrySpeeds)},
    edgeExample, curveChecks, zeroFrictionSpeedLossFraction: speedLossFraction, extendedRestChecks: rested,
    exportedOriginalCandidates: exported,
    reportSHA256: sha(readFileSync(resolve(directory, 'report.json'))),
    sourceReportSHA256: report.protocol.sourceReportSHA256,
    activeFilesVerified: Object.keys(report.protocol.protectedHashes).length,
    diagnosticOnly: true, trainingAdmission: false, changesAppliedToDeployment: false,
    limitations: ['One shared core and a finite24-candidate tail portfolio.',
        'Normal and friction energy losses are not individually apportioned.',
        'Collider-removal controls can change solver ordering. Late collision-disable controls also preserve the entire approach state.',
        'Counterfactual controls are excluded from usable schemes and training samples.']};
writeFileSync(resolve(directory, 'delivery.json'), JSON.stringify(receipt, null, 2) + '\n');

const fixed = (value, digits = 3) => value.toFixed(digits);
const lines = ['# 24条下层延长候选的失败原因', '',
    '全部24条都已完整按序走到新增积木入口。问题发生在新增末段与终点衔接处。采用重力9.81 m/s²、初速度0.85 m/s、摩擦1.0、恢复系数0.05、8 mm球半径。', '',
    '## 汇总', '',
    '| 类别 | 候选数 | 默认3840Hz通过 | 默认停稳 | 默认落地 | 1920Hz失败 |',
    '| --- | --- | --- | --- | --- | --- |',
    ...Object.entries(report.groups).map(([key, value]) => `| ${categoryNames[key]} | ${value.candidates} | ${value.defaultPassed} | ${value.defaultRested} | ${value.defaultGrounded} | ${value.lowerStepFailures} |`), '',
    '默认通过的4条弯道均在1920Hz停住。原检查按失败提前结束，因此这些候选的7680Hz结果未纳入本轮24条统计。', '',
    '## 12号与十字口的实际走向', '',
    `12号的12个候选都在默认步长失败。代表方案的声明路径高度为48 mm，实际球心在积木范围内下降约${fixed(junction.summary.maximumDropBelowInput_mm)} mm，进入较低通道。声明路径中点向下约${fixed(report.cases.find(row => row.candidateId === junction.candidateId).floorRays[2].distance_mm)} mm才遇到原始表面，普通直槽相应距离约9.43 mm。`, '',
    '当前静态球心路径可以穿过自由空间，但12号共用腔体内的承托与实际重力运动会使滚珠落入低通道。该处需要进一步检查平面通道的沿程承托连续性与实际出口。', '',
    '4号十字口代表选择了90°转弯出口，滚珠实际继续沿原方向通过另一侧出口并落地。被声明为centre-elbow的自由空间折线路径，还需要真实侧壁引导或可复核的转向动力学。', '',
    '## 直轨接往MK的入口阻力', '',
    `7条直轨候选都在MK入口之前约${fixed(Math.min(...straightDistances))}～${fixed(Math.max(...straightDistances))} mm停稳。2号代表在入口前${fixed(-straight.row.summary.finalAxialToExit_mm)} mm处结束，MK前沿接触法向约为[${straight.row.strongestOpposingMK.normalFromSurface.map(value => fixed(value, 4)).join(', ')}]，带有明显反向水平分量。`, '',
    `该代表两侧入口槽底的高度差绝对值约${fixed(Math.abs(straight.row.summary.outletFloorHeightDifference_mm), 6)} mm，槽底高度接近。局部边缘接触与允许接触穿入会对低速滚珠形成额外阻力。进入新增末段的向前速度约${fixed(Math.min(...entrySpeeds), 4)}～${fixed(Math.max(...entrySpeeds), 4)} m/s。`, '',
    '在MK首次逆向接触前禁用其碰撞的诊断对照中，前段状态完全保持一致，滚珠随后越过了新增直轨出口。该对照仅用于定位入口碰撞影响。', '',
    '## 弯道内部的步长敏感耗散', '',
    '| 弯道 | 停在出口前/mm | 观察到MK逆向冲量 | 接近受阻点后禁用MK碰撞能否通过末段 | 禁用后球体求解状态全程一致 |',
    '| --- | --- | --- | --- | --- |',
    ...curveChecks.map(value => `| ${value.name} | ${fixed(value.stoppedBeforeExit_mm)} | ${value.opposingMKImpulseObserved ? '是' : '否'} | ${value.passedAfterMKDisabled ? '是' : '否'} | ${value.solverStatesIdenticalWithMKDisabled ? '是' : '否'} |`), '',
    '6号弯道的代表在接近受阻点后禁用MK碰撞便能越过末段，终点入口接触是该候选的主要阻力。5、7、8号代表在禁用MK碰撞后球体求解状态全程一致，定位到弯道内部的减速过程。', '',
    `8号代表在1920Hz结束时距离声明出口约${fixed(-curved.row.summary.finalAxialToExit_mm)} mm，接触记录中没有MK的逆向冲量。在接近该位置后禁用MK碰撞，滚珠仍未越过弯道出口。`, '',
    `从${fixed(zero.value.applied.time_s, 6)} s开始，局部球体与弯道接触对的摩擦均设为0，线速度仍从约${fixed(speedAtSwitch, 6)}降至2 s时约${fixed(speedLater, 6)} m/s，下降${fixed(speedLossFraction * 100, 2)}%。该对照运行到45 s安全预算，仍未通过弯道出口。`, '',
    `零摩擦接触记录中可定位到网格边缘法向的逆向分量。例如${fixed(edgeExample.time_s, 6)} s处，三角面几何法向与实际接触法向相差约${fixed(edgeExample.angle_deg, 2)}°。按原速度投影，几何面法向速度约${fixed(edgeExample.faceApproach_mps, 6)} m/s，实际接触法向速度约${fixed(edgeExample.contactApproach_mps, 6)} m/s，显示边缘接触也参与减速。`, '',
    '弯道涉及低速滚动、多面网格接触及法向碰撞耗散。摩擦与法向碰撞各自的能量损失比例仍需进一步分离。', '',
    '## 停稳观察对照', '',
    '| 代表 | 停稳观察 | 结束时间/s | 距离出口/mm | 通过末段 |', '| --- | --- | --- | --- | --- |',
    ...rested.flatMap(value => [`| ${value.name} | 0.5 s | ${fixed(value.oldTermination_s)} | ${fixed(-value.beforeAxial_mm)} | 否 |`,
        `| ${value.name} | 5 s | ${fixed(value.newTermination_s)} | ${fixed(-value.afterAxial_mm)} | 否 |`]), '',
    '两条代表在延长观察后仍停在出口之前，并有小幅后退。', '',
    '## 后续处理位置', '',
    '先收紧12号平面通道与十字口转向的静态准入，补充实际承托和出口验证。对直轨重点处理新增轨道到MK的低速入口接触。弯道需要单独复核网格边缘法向和法向碰撞处理，再开展同一参数下的延长验证。', '',
    '## 证据与可查看方案', '',
    `${receipt.baselineReplaysExact}条代表的逐求解子步接触回放与旧记录完全匹配，另完成${receipt.diagnosticControls}个诊断对照。观察参数与碰撞干预均仅用于离线对照。控制轨迹独立保存，原始候选可通过下列JSON在平台查看。`, '',
    ...exported.map(value => `- [${value.label}](<${value.file.replaceAll('\\', '/')}>)`), '',
    '原始候选中的弯道在平台默认3840Hz下会完整通过，1920Hz失败记录保存在诊断证据中。', '',
    '本轮统计覆盖同一核心结构衍生的24个候选。五类代表和局部干预用于定位这批候选的失败位置，其他长轨道与实物对应关系仍需验证。', '',
    '复现命令为 `node scripts/diagnose_gnn_tail_extensions.mjs`，随后运行 `node scripts/finalize_gnn_tail_diagnosis.mjs`。', ''];
writeFileSync(resolve(directory, '诊断报告.md'), lines.join('\n'));
console.log(JSON.stringify({completed: true, groups: report.groups, straightStopBeforeMK_mm: receipt.straightStopBeforeMK_mm,
    edgeExample, exported: exported.length, controls: receipt.diagnosticControls}));
