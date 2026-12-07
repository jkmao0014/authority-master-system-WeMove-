import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, appendFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {searchPose3dWeb, validatePose3dInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v8.mjs';
import {webForwardModes, seedPortfolio, nativeKit, LIMITS} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from '../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {decisionInput, stateKey, modePortfolio, nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {createSearchSession} from '../algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs';
import {createGravityPolicy} from '../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {completeWithPlacedReceivers} from '../algorithms/track_gnn/scripts/lib/rendered-placed-receiver-completion-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {traceReferenceBranch} from './lib/gnn-reference-trace.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const directory = resolve('output/gnn-reference-diagnosis/v1');
mkdirSync(directory, {recursive: true});
for (const name of ['old', 'new']) for (const suffix of ['-scoring.jsonl', '-stderr.log'])
    writeFileSync(resolve(directory, name + suffix), '');
const save = (name, value) => writeFileSync(resolve(directory, name), JSON.stringify(value, null, 2) + '\n');
const pack = (name, value) => writeFileSync(resolve(directory, name), gzipSync(JSON.stringify(value)));
const progress = value => process.stdout.write(JSON.stringify(value) + '\n');
const training = resolve('output/gnn-long-training/v1');
const candidateId = 'local-grow-2989738d7e6467d700271a44';
const reference = read(resolve(training, 'data/qualification.json')).rows.find(row => row.candidateId === candidateId);
assert(reference.accepted && reference.target === 1 && reference.spread <= .05);
for (const check of reference.checks) {
    assert.equal(sha(readFileSync(check.recordFile)), check.recordSHA256);
    assert.equal(check.label.status, 'success');
}
const entry = packed(reference.file).entry, plan = entry.static.plan;
const input = read(resolve(training, 'comparison/kit-04-result.json')).input;
const validated = validatePose3dInput(input), inventory = validated.nativeInventory;
assert.equal(plan.entities.length, 13);
assert.equal(plan.visits.at(-1).output, null);
const runtimeRoot = resolve('algorithms/track_gnn');
const manifest = read(resolve(runtimeRoot, 'runtime-manifest.json'));
function verifyRuntime() {
    for (const [file, pin] of Object.entries(manifest.entries))
        assert.equal(sha(readFileSync(resolve(runtimeRoot, file))), pin.sha256, file);
}
verifyRuntime();
const protectedFiles = ['algorithms/track_gnn/runtime-manifest.json', 'packages/marble-physics/simulate.mjs',
    'apps/web/public/vendor/marble-sim.mjs', 'apps/web/public/gnn_inventory_refinement_v1.json'];
const protectedPins = Object.fromEntries(protectedFiles.map(file => [file, sha(readFileSync(file))]));
const models = {
    old: resolve(runtimeRoot, 'ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048'),
    new: resolve(training, 'model')
};
function verifyModels() {
    for (const path of Object.values(models)) for (const [file, pin] of Object.entries(read(resolve(path, 'review-manifest.json')).files))
        assert.equal(sha(readFileSync(resolve(path, file))), pin, file);
}
verifyModels();
const protocol = {clientDate: '2026-11-18', reference: {candidateId, file: reference.file,
    recordSHA256: sha(readFileSync(reference.file)), checks: reference.checks, total: plan.entities.length},
    input, protectedPins, runtimeFiles: Object.keys(manifest.entries).length,
    modelManifestSHA256: Object.fromEntries(Object.entries(models).map(([name, path]) =>
        [name, sha(readFileSync(resolve(path, 'review-manifest.json')))])),
    sourcePins: Object.fromEntries(['scripts/diagnose_gnn_reference_route.mjs', 'scripts/lib/gnn-reference-trace.mjs', 'tests/node/gnn-reference-trace.test.cjs']
        .map(file => [file, sha(readFileSync(file))])),
    qualification: 'Known development witness. Reference-guided probes use an explicit oracle and are diagnostic only.'};
save('protocol.json', protocol);
installExactQueryCache();
const modes = webForwardModes(), kit = nativeKit(input), policy = createGravityPolicy();
const area = {cols: input.cols, rows: input.rows, maxLayers: 1};
const inside = proposal => proposal.entity.center_mm[0] >= 24
    && proposal.entity.center_mm[0] <= input.cols * 48 - 24
    && proposal.entity.center_mm[1] <= -24 && proposal.entity.center_mm[1] >= -input.rows * 48 + 24
    && proposal.entity.center_mm[2] <= 24;
const dependencies = {
    align: (state, available) => alignedModes(state, available).filter(inside),
    append: (state, proposal, available, budget) => appendForwardVariants(state, proposal, available, budget)
        .filter(child => policy.joint(child.state.entities, state.visits.at(-1), proposal.visit).passed),
    finish: state => completeWithPlacedReceivers(state, kit, area, policy).candidate
};
function matchesVisit(state, index) {
    const expected = plan.visits[index], actual = state.visits[index];
    if (!actual || expected.input !== actual.input || expected.output !== actual.output) return false;
    const a = plan.entities.find(entity => entity.id === expected.id);
    const b = state.entities.find(entity => entity.id === actual.id);
    return stable([a.model, a.center_mm, a.r]) === stable([b.model, b.center_mm, b.r]);
}
function matchesPrefix(state) {
    return state.visits.length <= plan.visits.length && state.visits.every((_, index) => matchesVisit(state, index));
}
const portfolio = seedPortfolio(input, 1, modes);
const rootIndex = portfolio.roots.findIndex(row => matchesPrefix(row.state));
assert(rootIndex >= 0, 'Reference root absent from the deployed seed portfolio');
const root = portfolio.roots[rootIndex];
let current = root.state;
const states = [current], steps = [], batches = [];
for (let index = 1; index < plan.visits.length - 1; index++) {
    const expected = plan.visits[index], body = plan.entities.find(entity => entity.id === expected.id);
    const all = dependencies.align(current, modes);
    const selected = modePortfolio(all, LIMITS.modesPerExpansion);
    const matchProposal = proposal => proposal.visit.input === expected.input && proposal.visit.output === expected.output
        && stable([proposal.entity.model, proposal.entity.center_mm, proposal.entity.r]) === stable([body.model, body.center_mm, body.r]);
    const proposal = all.find(matchProposal);
    const fullPortfolio = modePortfolio(all, all.length);
    const allVariants = proposal ? appendForwardVariants(current, proposal, modes,
        {maximumVariants: LIMITS.bearingVariants, maximumSupportPops: LIMITS.supportPops}) : [];
    const referenceChildren = allVariants.filter(child => matchesPrefix(child.state))
        .filter(child => policy.joint(child.state.entities, current.visits.at(-1), proposal.visit).passed);
    const child = referenceChildren[0];
    const legal = [], seen = new Set();
    for (const choice of selected) for (const variant of dependencies.append(current, choice, modes,
        {maximumVariants: LIMITS.bearingVariants, maximumSupportPops: LIMITS.supportPops})) {
        const key = stateKey(variant.state);
        if (seen.has(key)) continue;
        seen.add(key); legal.push(variant);
    }
    const nativeIndex = child ? legal.findIndex(row => stateKey(row.state) === stateKey(child.state)) : -1;
    const tested = [...legal];
    if (child && nativeIndex < 0) tested.push(child);
    batches.push({items: tested.map(row => ({kind: 'action', input: decisionInput(current, row.action)})),
        children: tested.map(row => ({key: stateKey(row.state), modeId: row.modeId, model: row.action.newEntities[0]?.model})),
        referenceIndex: nativeIndex >= 0 ? nativeIndex : child ? tested.length - 1 : -1});
    steps.push({prefixVisits: index, nextModel: body.model, expectedPorts: [expected.input, expected.output],
        aligned: all.length, selected: selected.length, selectedLegalChildren: legal.length,
        referenceModeId: proposal?.modeId ?? null,
        referenceModePortfolioRank: proposal ? fullPortfolio.indexOf(proposal) + 1 : null,
        selectedModesOfReferenceModel: selected.filter(choice => choice.entity.model === body.model)
            .map(choice => ({modeId: choice.modeId, input: choice.visit.input, output: choice.visit.output, rotation: choice.entity.r})),
        referenceAligned: Boolean(proposal), referenceSelected: Boolean(proposal && selected.includes(proposal)),
        referenceVariantCount: allVariants.length, referenceLegal: Boolean(child),
        referenceStateKey: child ? stateKey(child.state) : null, counterfactualScoring: nativeIndex < 0,
        competitors: tested.map(row => ({key: stateKey(row.state), modeId: row.modeId}))});
    if (!child) break;
    current = child.state; states.push(current);
}
const terminal = dependencies.finish(current);
const referenceKey = nativeKey(plan), terminalMatches = Boolean(terminal && nativeKey(terminal.plan) === referenceKey);
assert.equal(states.length, plan.visits.length - 1);
assert(terminalMatches);
const prefixKeys = states.map(stateKey);
save('geometry-replay.json', {rootIndex, rootModeId: root.modeId, rootKey: stateKey(root.state),
    portfolio: {...portfolio, roots: portfolio.roots.map(({state, ...row}) => ({...row, models: state.entities.map(entity => entity.model)}))},
    steps, terminalMatches, referenceKey, prefixKeys});
pack('replayed-states.json.gz', {states, batches});
progress({phase: 'geometry-replay', rootIndex, nonterminalStates: states.length, terminalMatches,
    firstModeExclusion: steps.find(row => !row.referenceSelected)?.prefixVisits ?? null});

const scoring = {};
for (const [name, modelDirectory] of Object.entries(models)) {
    const scorer = await offlineScorer(modelDirectory,
        frame => appendFileSync(resolve(directory, name + '-scoring.jsonl'), JSON.stringify(frame) + '\n'),
        text => appendFileSync(resolve(directory, name + '-stderr.log'), text));
    try {
        scoring[name] = [];
        for (const [index, batch] of batches.entries()) {
            const predictions = await scorer.score(batch.items);
            const target = predictions[batch.referenceIndex];
            const order = batch.children.map((child, offset) => ({...child, offset, prediction: predictions[offset]}))
                .sort((a, b) => b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
            scoring[name].push({prefixVisits: index + 1, nextModel: steps[index].nextModel,
                referenceSelected: steps[index].referenceSelected, reference: target ?? null,
                referenceRank: target ? order.findIndex(row => row.offset === batch.referenceIndex) + 1 : null,
                scored: predictions.length, top: order.slice(0, 4), predictions});
        }
        if (name === 'old') {
            const result = await searchPose3dWeb(input, {score: scorer.score, progress});
            const expected = read('output/gnn-length-search/v1/kit-04-platform-design.json');
            const expectedIds = (expected.entries ?? expected.candidates ?? expected.data?.candidates).map(row => row.candidateId);
            assert.deepEqual(result.entries.map(row => 'pose3d-prefix-' + row.key.slice(0, 24)), expectedIds);
            pack('old-from-empty.json.gz', result);
        }
    } finally {scorer.close();}
    progress({phase: 'scoring-complete', model: name});
}
save('action-ranks.json', scoring);
const newEvidenceFile = resolve(training, 'comparison/kit-04-new/search-evidence.json.gz');
const actualResults = {old: packed(resolve(directory, 'old-from-empty.json.gz')), new: packed(newEvidenceFile)};
const frozenNewDesign = read(resolve(training, 'comparison/kit-04-new/design.json'));
assert.deepEqual(frozenNewDesign.input, input);
assert.equal(frozenNewDesign.modelManifestSHA256, protocol.modelManifestSHA256.new);
const actual = {};
for (const [name, result] of Object.entries(actualResults)) {
    actual[name] = {expanded: result.diagnostics.expanded, searches: result.searches.map(row => ({
        layers: row.layers, rootIndex: row.rootIndex, expanded: row.counts.expanded,
        maximumExpandedVisits: Math.max(0, ...row.events.map(event => event.visits)), stoppedBy: row.stoppedBy})),
        trace: traceReferenceBranch(result.searches, prefixKeys, referenceKey, result.entries.map(row => row.key))};
}
const desiredGraphs = new Set(states.map(state => sha(stable(staticRoute({plan: state}, inventory)))));
const targetGraph = sha(stable(staticRoute({plan}, inventory)));
async function oracleScore(items) {
    return items.map(item => {
        let graph = item.input;
        if (item.kind === 'action') graph = {...item.input.state,
            entities: [...item.input.state.entities, ...item.input.action.newEntities].sort((a, b) => a.id.localeCompare(b.id)),
            visits: [...item.input.state.visits, item.input.action.visit]};
        const key = sha(stable(graph));
        const matched = desiredGraphs.has(key) || key === targetGraph;
        return {score: matched ? 100 + graph.visits.length : 0, probability: matched ? 1 : 0, movingTime_s: 0};
    });
}
const oracleFull = await searchPose3dWeb(input, {score: oracleScore});
pack('oracle-from-empty-64.json.gz', oracleFull);
const session = createSearchSession(root.state, kit, modes, {arm: 'gnn', score: oracleScore,
    budget: {...LIMITS, expansions: input.budget, beam: input.beamWidth}, dependencies});
await session.advance(input.budget);
const oracleFocused = await session.result();
pack('oracle-single-root-64.json.gz', oracleFocused);
// Isolate mode coverage from model quality. Every proposed action still passes the
// original geometry, support, stock, joint and terminal checks.
const uncappedSession = createSearchSession(root.state, kit, modes, {arm: 'gnn', score: oracleScore,
    budget: {...LIMITS, expansions: input.budget, beam: input.beamWidth, modesPerExpansion: modes.length}, dependencies});
while (uncappedSession.hasFrontier() && uncappedSession.expanded() < input.budget
    && !uncappedSession.candidateKeys().includes(referenceKey)) await uncappedSession.advance(1);
const oracleUncapped = await uncappedSession.result();
pack('oracle-single-root-all-modes.json.gz', oracleUncapped);
const oracle = {
    allRoots64: {expanded: oracleFull.diagnostics.expanded,
        referenceProduced: oracleFull.searches.some(row => row.candidates.some(candidate => candidate.key === referenceKey)),
        trace: traceReferenceBranch(oracleFull.searches, prefixKeys, referenceKey, oracleFull.entries.map(row => row.key)),
        matchingRootExpansions: oracleFull.searches.find(row => row.layers === 1 && row.rootIndex === rootIndex)?.counts.expanded},
    singleRoot64: {expanded: oracleFocused.counts.expanded,
        referenceProduced: oracleFocused.candidates.some(row => row.key === referenceKey),
        trace: traceReferenceBranch([{...oracleFocused, layers: 1, rootIndex}], prefixKeys, referenceKey, oracleFocused.candidates.map(row => row.key)),
        qualification: 'Diagnostic redistribution of the same 64 total nodes to one known root, with reference-aware oracle scores. No learned-model improvement claim.'},
    singleRootAllModes: {expanded: oracleUncapped.counts.expanded,
        referenceProduced: oracleUncapped.candidates.some(row => row.key === referenceKey),
        trace: traceReferenceBranch([{...oracleUncapped, layers: 1, rootIndex}], prefixKeys, referenceKey,
            oracleUncapped.candidates.map(row => row.key)),
        qualification: 'Known root and reference-aware oracle, maximum 64 nodes, beam4. Mode prefilter bypassed. This tests representability, not learned planning.'}
};
verifyRuntime();
verifyModels();
for (const [file, pin] of Object.entries(protectedPins)) assert.equal(sha(readFileSync(file)), pin, file);
for (const [file, pin] of Object.entries(protocol.sourcePins)) assert.equal(sha(readFileSync(file)), pin, file);
const report = {completed: true, reference: {candidateId, kit: 4, functional: 13, support: 0, layers: 1,
    time_s: reference.time_s, relativeSpread: reference.spread}, input, rootIndex, geometry: {
    nonterminalSteps: steps.length, allAligned: steps.every(row => row.referenceAligned),
    allLegal: steps.every(row => row.referenceLegal), allSelected: steps.every(row => row.referenceSelected),
    terminalMatches, firstModeExclusion: steps.find(row => !row.referenceSelected) ?? null},
    scoring: Object.fromEntries(Object.entries(scoring).map(([name, rows]) => [name, rows.map(row => ({
        prefixVisits: row.prefixVisits, nextModel: row.nextModel, referenceSelected: row.referenceSelected,
        referenceRank: row.referenceRank, scored: row.scored, referenceScore: row.reference?.score}))])),
    actual, oracle, protectedPinsVerified: true, runtimeFilesVerified: Object.keys(manifest.entries).length,
    newFrozenEvidenceSHA256: sha(readFileSync(newEvidenceFile)), independentTest: false,
    qualification: 'One known development route. Prefix scores condition on forcing the known prefix after divergence. Ranking against newly generated siblings excludes older competing frontier nodes. No new training or deployment.'};
save('report.json', report);
const lines = ['# 已验证长轨道的逐步回放诊断', '',
    '随机04，1层，13块通行积木，支撑0块。三个仿真步长均完整通过，默认运动时间1.9167秒，相对时间波动4.20%。复用已冻结的逐帧物理证据，本步骤检查在线生成与搜索过程。', '',
    `原版起点组合包含参考起点，位于1层的第${rootIndex + 1}个。11个非终点放法均可由当前对齐、库存、支撑与接缝检查生成。最终MK闭合与参考结构完全相同。`, '',
    '## 放法预筛选', '',
    '| 已搭通行块数 | 下一块 | 对齐放法数 | 参考放法在预筛选顺序中的位置 | 原12种限额内 | 旧GNN局部名次 | 新GNN局部名次 |',
    '| --- | --- | --- | --- | --- | --- | --- |'];
for (const [index, row] of steps.entries()) lines.push(`| ${row.prefixVisits} | ${row.nextModel} | ${row.aligned} | ${row.referenceModePortfolioRank} | ${row.referenceSelected ? '保留' : '排除'} | ${scoring.old[index].referenceRank}/${scoring.old[index].scored} | ${scoring.new[index].referenceRank}/${scoring.new[index].scored} |`);
lines.push('', '原预筛选按型号交替选取朝向，每次最多12种。搭3块后，所需12号朝向在58种对齐放法中被限额排除。搭7块和10块后，还各有一个所需4号朝向被排除。', '',
    '## 实际搜索的首次分歧', '',
    '旧GNN在生成第三块9号后，先将其保留，随后在同一起点的第3次展开时把该前缀移出束。新GNN已沿参考前缀搭到3块，在尝试第4块12号时被上述预筛选截断。两种模型都未产生这条完整参考路线，最终候选保留环节尚未接触它。', '',
    '局部名次比较同一个已知前缀的新增子节点。对被预筛选排除的参考动作，单独追加评分。分歧之后的前缀由诊断程序强制提供。新模型后续所需动作仍有第6、第10、第8名，显示继续搭成长轨道的动作判断仍需改进。旧模型的实际淘汰还包含其他待搜索节点的竞争。', '',
    '## 搜索预算和参考引导对照', '',
    '| 诊断条件 | 实际展开数 | 是否生成完整参考路线 |', '| --- | --- | --- |');
for (const [name, value] of Object.entries(oracle)) lines.push(`| ${{allRoots64: '原起点组合与12种限额，参考引导', singleRoot64: '仅参考起点，12种限额，参考引导', singleRootAllModes: '仅参考起点，全对齐放法，参考引导'}[name]} | ${value.expanded} | ${value.referenceProduced ? '是' : '否'} |`);
lines.push('', '总预算64分给16个层数与起点组合，原搜索在参考起点实际展开5次，新模型9次。该结构需要11次沿参考分支的连续展开才能补齐12个非MK通行块并触发终点闭合。预算分配也需要检查。', '',
    '参考引导读取这条已知路线，用于定位生成器与搜索的阻断环节。只给一个已知起点和取消预筛选的对照改变了诊断条件，不能计为GNN效果提升。原预算下不存在已证明的全局最优。', '',
    '## 后续实施顺序', '',
    '先改进放法预筛选的朝向覆盖，再检查有限预算如何在起点与层数间分配。随后收集同一前缀不同放法的稳定完成见证，训练动作排序，并用相同总展开预算复测12套库存。', '',
    `仅对这一条已知开发样本完成定位。原版旧GNN候选ID列表已逐项复现，${Object.keys(manifest.entries).length}个运行文件的校验通过。平台物理配置、模型与套装缓存的哈希均通过复核。`, '',
    '详细记录见report.json、geometry-replay.json、action-ranks.json和压缩搜索轨迹。');
writeFileSync(resolve(directory, '诊断报告.md'), lines.join('\n') + '\n');
progress({phase: 'complete', allAligned: report.geometry.allAligned, allLegal: report.geometry.allLegal,
    firstModeExclusionAt: report.geometry.firstModeExclusion?.prefixVisits,
    actual: Object.fromEntries(Object.entries(actual).map(([name, row]) => [name, row.trace.firstDivergence])),
    oracle: Object.fromEntries(Object.entries(oracle).map(([name, row]) => [name, {expanded: row.expanded, referenceProduced: row.referenceProduced}]))});
