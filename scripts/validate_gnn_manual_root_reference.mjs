import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {seedPortfolio, webForwardModes, nativeKit} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {completeWithPlacedReceivers} from '../algorithms/track_gnn/scripts/lib/rendered-placed-receiver-completion-v1.mjs';
import {createGravityPolicy} from '../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {stateKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {applyR, transpose, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory = resolve('output/gnn-fair-root-search/v1');
const read = file => JSON.parse(readFileSync(file));
const protocol = read(resolve(directory, 'protocol.json'));
for (const [file, hash] of Object.entries(protocol.physicsPins)) assert.equal(sha(readFileSync(file)), hash);
const ranks = read(resolve(directory, 'conditional-action-ranks.json'));
const manual = read(ranks.manualFile), input = read('output/gnn-all-actions/v1/report.json').kits[0].input;
assert.equal(sha(readFileSync(ranks.manualFile)), ranks.manualSHA256);
installExactQueryCache();
const root = seedPortfolio(input, 1, webForwardModes()).roots.find(root => root.modeId === ranks.rootModeId);
assert(root);
const visits = manual.visits.filter(visit => visit.output), used = new Set(visits.map(visit => visit.id));
const source = manual.entities.find(entity => entity.id === visits[0].id);
const target = root.state.entities.find(entity => entity.id === root.state.visits[0].id);
const multiply = (a, b) => a.map(row => transpose(b).map(column => row.reduce((sum, x, i) => sum + x * column[i], 0)));
const entities = manual.entities.filter(entity => used.has(entity.id)).map(entity => {
    const offset = applyR(ranks.globalRotation, entity.center_mm.map((x, axis) => x - source.center_mm[axis]));
    const r = multiply(ranks.globalRotation, entity.r);
    return {...entity, r, quaternion_xyzw: quaternion(r), center_mm: offset.map((x, axis) => x + target.center_mm[axis])};
});
const state = {inventory: root.state.inventory, entities, visits};
assert.equal(stateKey(state), ranks.steps.at(-1).targetKey);
const completion = completeWithPlacedReceivers(state, nativeKit(input), {cols: input.cols, rows: input.rows, maxLayers: 1}, createGravityPolicy());
assert(completion.candidate, 'Actual generator closure must accept the manual final prefix');
const entry = {candidateId: 'manual-auto-root-closure-reference', static: {
    geometryFamily: 'rendered-pose3d', plan: completion.candidate.plan, scheme: completion.candidate.scheme}};
const result = await simulatePose3dCandidate(entry);
assert(result.productionParity.passed);
const rawFile = resolve(directory, 'manual-auto-root-reference.json.gz');
writeFileSync(rawFile, gzipSync(JSON.stringify({...result, entry, physicsPins: protocol.physicsPins})));
const summary = {referenceOnly: true, generatedAutonomously: false, trainingDataWritten: false,
    manualFile: ranks.manualFile, manualSHA256: ranks.manualSHA256, rootModeId: root.modeId,
    globalRotation: ranks.globalRotation, generatorClosureAccepted: true,
    bodies: entry.static.plan.entities.length, visits: entry.static.plan.visits.length,
    label: result.label, quality: result.quality, productionParity: result.productionParity,
    physicsPins: protocol.physicsPins, rawFile, rawSHA256: sha(readFileSync(rawFile)),
    qualification: 'Supplied complete manual nonterminal prefix, transformed to the automatic root. Terminal MK is produced by the unchanged actual generator, not copied from the manual file. Not included in autonomous candidate counts, best times or training.'};
writeFileSync(resolve(directory, 'manual-auto-root-reference.json'), JSON.stringify(summary, null, 2) + '\n');
const exported = {...entry.static.scheme, name: '手工12块参考 · 自动起点朝向 · 同参数复核',
    description: '人工提供非终点路线，按原生成器规则接入MK。当前GNN未自主生成此方案，仅作物理与搜索验收参考。'};
const {name: oldName, description: oldDescription, ...originalPhysics} = entry.static.scheme;
const {name: newName, description: newDescription, ...exportedPhysics} = exported;
assert.deepEqual(exportedPhysics, originalPhysics);
writeFileSync(resolve(directory, 'manual-auto-root-reference-scheme.json'), JSON.stringify(exported, null, 2) + '\n');
console.log(JSON.stringify({bodies: summary.bodies, generatorClosureAccepted: true, label: summary.label,
    productionParity: summary.productionParity}, null, 2));
