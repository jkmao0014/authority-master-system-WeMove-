import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {seedPortfolio, webForwardModes} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from '../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy} from '../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {stateKey, decisionInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {applyR, transpose, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {MODEL_DIRECTORY} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v12.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
const directory = resolve('output/gnn-fair-root-search/v1');
const read = file => JSON.parse(readFileSync(file));
const input = read('output/gnn-all-actions/v1/report.json').kits[0].input;
const manualFile = resolve('output/gnn-user-route-audit/v1/declared-plan.json');
const manual = read(manualFile), source = manual.entities.find(e => e.id === manual.visits[0].id);
installExactQueryCache();
const modes = webForwardModes(), policy = createGravityPolicy();
const root = seedPortfolio(input, 1, modes).roots.find(root => {
    const visit = root.state.visits[0], entity = root.state.entities.find(e => e.id === visit.id);
    return entity.model === source.model && visit.input === manual.visits[0].input && visit.output === manual.visits[0].output;
});
assert(root);
const start = root.state.entities.find(e => e.id === root.state.visits[0].id);
const multiply = (a, b) => a.map(row => transpose(b).map(column => row.reduce((sum, x, i) => sum + x * column[i], 0)));
const rotation = multiply(start.r, transpose(source.r));
assert.deepEqual(applyR(rotation, [0, 0, 1]), [0, 0, 1]);
const entities = manual.entities.map(entity => {
    const offset = applyR(rotation, entity.center_mm.map((x, axis) => x - source.center_mm[axis]));
    const r = multiply(rotation, entity.r);
    return {...entity, r, quaternion_xyzw: quaternion(r), center_mm: offset.map((x, axis) => x + start.center_mm[axis])};
});
const visits = manual.visits.filter(visit => visit.output);
const state = count => {
    const prefix = visits.slice(0, count), used = new Set(prefix.map(visit => visit.id));
    return {inventory: root.state.inventory, entities: entities.filter(entity => used.has(entity.id)), visits: prefix};
};
assert.equal(stateKey(state(1)), stateKey(root.state));
const scorer = await offlineScorer(resolve('algorithms/track_gnn', MODEL_DIRECTORY), undefined,
    value => process.stderr.write(value));
const steps = [];
try {
    for (let count = 1; count < visits.length; count++) {
        const current = state(count), target = stateKey(state(count + 1)), unique = new Map();
        const proposals = alignedModes(current, modes).filter(proposal => proposal.entity.center_mm[0] >= 24
            && proposal.entity.center_mm[0] <= input.cols * 48 - 24 && proposal.entity.center_mm[1] <= -24
            && proposal.entity.center_mm[1] >= -input.rows * 48 + 24 && proposal.entity.center_mm[2] <= 24);
        for (const proposal of proposals) {
            for (const child of appendForwardVariants(current, proposal, modes, {maximumVariants: 3, maximumSupportPops: 48})
                .filter(child => policy.joint(child.state.entities, current.visits.at(-1), proposal.visit).passed)) {
                const key = stateKey(child.state);
                if (!unique.has(key)) unique.set(key, {...child, key, modeId: proposal.modeId});
            }
        }
        const children = [...unique.values()];
        assert(children.some(child => child.key === target), 'Manual next step must remain statically expressible');
        const scores = await scorer.score(children.map(child => ({kind: 'action', input: decisionInput(current, child.action)})));
        const ranked = children.map((child, index) => ({key: child.key, modeId: child.modeId, score: scores[index]}))
            .sort((a, b) => b.score.score - a.score.score || a.key.localeCompare(b.key));
        const result = {prefixVisits: count, nextModel: entities.find(entity => entity.id === visits[count].id).model,
            stateKey: stateKey(current), targetKey: target, legalActions: ranked.length,
            targetRank: ranked.findIndex(row => row.key === target) + 1,
            targetScore: ranked.find(row => row.key === target).score, ranked};
        steps.push(result);
        console.log(JSON.stringify({prefixVisits: count, nextModel: result.nextModel, rank: result.targetRank, total: ranked.length}));
    }
} finally {scorer.close();}
assert.equal(steps[0].targetRank, 2);
assert.equal(steps[1].targetRank, 5);
const output = {manualFile, manualSHA256: sha(readFileSync(manualFile)), modelDirectory: resolve('algorithms/track_gnn', MODEL_DIRECTORY),
    rootModeId: root.modeId, globalRotation: rotation, steps, suppliedPrefixes: true, autonomousRun: false,
    trainingDataWritten: false, beam8InsufficientEvenWithinSiblings: steps.some(step => step.targetRank > 8),
    qualification: 'Each prefix is supplied only to diagnose the frozen GNN. These are local sibling ranks, not autonomous frontier events. A rank above a beam bound shows an exclusion risk; ranks within the bound do not guarantee survival against other parents. No teacher prefix is added to the autonomous search.'};
writeFileSync(resolve(directory, 'conditional-action-ranks.json'), JSON.stringify(output, null, 2) + '\n');
