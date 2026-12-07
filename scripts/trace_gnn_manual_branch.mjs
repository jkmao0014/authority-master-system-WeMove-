import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {seedPortfolio, webForwardModes} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {stateKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {applyR, transpose, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file));
const baseline = read('output/gnn-all-actions/v1/report.json');
const manualFile = resolve('output/gnn-user-route-audit/v1/declared-plan.json');
const manual = read(manualFile), source = manual.entities.find(entity => entity.id === manual.visits[0].id);
const input = baseline.kits.find(row => row.kitNumber === 1).input;
const roots = seedPortfolio(input, 1, webForwardModes());
const equivalentRoots = roots.roots.filter(root => {
    const visit = root.state.visits[0], entity = root.state.entities.find(entity => entity.id === visit.id);
    return entity.model === source.model && visit.input === manual.visits[0].input && visit.output === manual.visits[0].output;
});
assert(equivalentRoots.length);
const multiply = (a, b) => a.map(row => transpose(b).map(column => row.reduce((sum, x, i) => sum + x * column[i], 0)));
function prefixStates(root) {
    const rootSource = root.state.entities.find(entity => entity.id === root.state.visits[0].id);
    const rotation = multiply(rootSource.r, transpose(source.r));
    const entities = manual.entities.map(entity => {
        const offset = applyR(rotation, entity.center_mm.map((x, axis) => x - source.center_mm[axis]));
        const r = multiply(rotation, entity.r);
        return {...entity, r, quaternion_xyzw: quaternion(r), center_mm: offset.map((x, axis) => x + rootSource.center_mm[axis])};
    });
    const states = manual.visits.filter(visit => visit.output).map((_, index) => {
        const visits = manual.visits.slice(0, index + 1), ids = new Set(visits.map(visit => visit.id));
        const state = {inventory: root.state.inventory, entities: entities.filter(entity => ids.has(entity.id)), visits};
        return {key: stateKey(state), visits: index + 1,
            models: visits.map(visit => entities.find(entity => entity.id === visit.id).model)};
    });
    assert.equal(states[0].key, stateKey(root.state), 'Rotated manual prefix must match the actual autonomous root exactly');
    return {rotation, states};
}

function trace(evidence, root) {
    const search = evidence.searches.find(row => row.layers === 1 && row.rootKey === root.key);
    assert(search);
    const {rotation, states} = prefixStates(root);
    assert.equal(search.events[0].stateKey, states[0].key);
    const generated = new Map(search.events.flatMap(event => event.children.map(child => [child.key, child])));
    const steps = [];
    for (let index = 0; index < states.length - 1; index++) {
        const parent = states[index], next = states[index + 1];
        const eventIndex = search.events.findIndex(event => event.stateKey === parent.key);
        if (eventIndex < 0) break;
        const event = search.events[eventIndex], target = event.children.find(child => child.key === next.key);
        if (!target) {
            const generatedElsewhere = search.events.find(event => event.children.some(child => child.key === next.key));
            steps.push({parentVisits: parent.visits, nextModel: next.models.at(-1), parentKey: parent.key, targetKey: next.key,
                expansion: event.expansion, generated: false,
                reason: generatedElsewhere ? 'already-generated-at-another-expansion' : 'target-child-absent-from-expanded-parent'});
            break;
        }
        const siblings = [...event.children].sort((a, b) => b.score.score - a.score.score || a.key.localeCompare(b.key));
        const targetExpansionIndex = search.events.findIndex(event => event.stateKey === next.key);
        const keptImmediately = event.keptKeys.includes(next.key);
        const removalIndex = search.events.findIndex((event, i) => i > eventIndex
            && i !== targetExpansionIndex && (targetExpansionIndex < 0 || i < targetExpansionIndex) && !event.keptKeys.includes(next.key));
        const reason = !keptImmediately ? 'beam-pruned-immediately'
            : targetExpansionIndex >= 0 ? 'expanded'
            : removalIndex >= 0 ? 'beam-pruned-at-later-expansion' : 'frontier-unexpanded-at-budget';
        const lossEvent = !keptImmediately ? event : removalIndex >= 0 && targetExpansionIndex < 0 ? search.events[removalIndex] : null;
        const lossFrontier = lossEvent?.keptKeys.map(key => ({key, visits: generated.get(key)?.visits,
            score: generated.get(key)?.score})) ?? null;
        if (lossFrontier) assert(lossFrontier.every(node => Number.isFinite(node.score?.score)));
        steps.push({parentVisits: parent.visits, nextModel: next.models.at(-1), parentKey: parent.key, targetKey: next.key,
            expansion: event.expansion, generated: true, siblingCount: siblings.length,
            siblingRank: siblings.findIndex(child => child.key === next.key) + 1,
            strictlyHigherSiblingScores: siblings.filter(child => child.score.score > target.score.score + 1e-12).length,
            equalSiblingScores: siblings.filter(child => Math.abs(child.score.score - target.score.score) < 1e-12).length,
            score: target.score, keptImmediately, expandedAt: search.events[targetExpansionIndex]?.expansion ?? null,
            droppedAt: reason === 'beam-pruned-at-later-expansion' ? search.events[removalIndex].expansion : null,
            lossFrontier, reason});
        if (reason !== 'expanded') break;
    }
    return {rootKey: root.key, modeId: root.modeId, globalRotationFromManual: rotation,
        seedPrefixKeyMatched: true, actualSearchExpanded: search.counts.expanded,
        minimumExpansionsForExactManualNonterminalSequence: states.length - 1,
        rootBudgetSufficientEvenWithPerfectDecisions: search.counts.expanded >= states.length - 1,
        budgetProofScope: 'Each of these manual nonterminal visits adds one distinct new body. A search expansion adds at most the next visited body, and closure only traverses already placed bodies before MK. This lower bound is for the exact manual sequence, not all possible long tracks.',
        rootStoppedBy: search.stoppedBy, steps,
        firstLoss: steps.find(step => step.reason !== 'expanded') ?? null,
        interpretation: 'Actual saved autonomous search events, with the manual route only used after the run to identify matching states. No route injected. Sibling rank is local, and actual keptKeys decides beam survival. Tracks nonterminal prefixes; terminal MK orientation is not assumed invariant.'};
}
const files = {gnn: 'output/gnn-all-actions/v1/kit-01/all/search-evidence.json.gz',
    rule: 'output/gnn-rule-comparison/v1/kit-01/search-evidence.json.gz'};
const arms = {};
for (const [arm, file] of Object.entries(files)) {
    const evidence = JSON.parse(gunzipSync(readFileSync(file)));
    arms[arm] = {evidenceFile: resolve(file), sha256: sha(readFileSync(file)), roots: equivalentRoots.map(root => trace(evidence, root))};
}
const output = {manualFile, manualSHA256: sha(readFileSync(manualFile)), input,
    scope: 'Kit 01 single-layer manual-route rotational equivalent, actual node-budget-64 autonomous searches.',
    arms, teacherRoutesInjected: false};
writeFileSync('output/gnn-rule-comparison/v1/manual-branch-trace.json', JSON.stringify(output, null, 2) + '\n');
console.log(JSON.stringify(Object.fromEntries(Object.entries(arms).map(([arm, value]) =>
    [arm, value.roots.map(root => ({expanded: root.actualSearchExpanded, steps: root.steps, firstLoss: root.firstLoss}))])), null, 2));
