import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {seedPortfolio, webForwardModes} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {stateKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {applyR, transpose, quaternion} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-fair-root-search/v1');
const read = file => JSON.parse(readFileSync(file));
const baseline = read('output/gnn-all-actions/v1/report.json');
const manualFile = resolve('output/gnn-user-route-audit/v1/declared-plan.json');
const manual = read(manualFile), source = manual.entities.find(entity => entity.id === manual.visits[0].id);
const input = baseline.kits.find(row => row.kitNumber === 1).input;
const roots = seedPortfolio(input, 1, webForwardModes()).roots.filter(root => {
    const visit = root.state.visits[0], entity = root.state.entities.find(entity => entity.id === visit.id);
    return entity.model === source.model && visit.input === manual.visits[0].input && visit.output === manual.visits[0].output;
});
assert(roots.length);
const multiply = (a, b) => a.map(row => transpose(b).map(column => row.reduce((sum, x, i) => sum + x * column[i], 0)));
function expectedStates(root) {
    const target = root.state.entities.find(entity => entity.id === root.state.visits[0].id);
    const rotation = multiply(target.r, transpose(source.r));
    assert.deepEqual(applyR(rotation, [0, 0, 1]), [0, 0, 1]);
    const entities = manual.entities.map(entity => {
        const offset = applyR(rotation, entity.center_mm.map((x, axis) => x - source.center_mm[axis]));
        const r = multiply(rotation, entity.r);
        return {...entity, r, quaternion_xyzw: quaternion(r), center_mm: offset.map((x, axis) => x + target.center_mm[axis])};
    });
    const states = manual.visits.filter(visit => visit.output).map((_, index) => {
        const visits = manual.visits.slice(0, index + 1), ids = new Set(visits.map(visit => visit.id));
        const state = {inventory: root.state.inventory, entities: entities.filter(entity => ids.has(entity.id)), visits};
        return {key: stateKey(state), visits: index + 1,
            models: visits.map(visit => entities.find(entity => entity.id === visit.id).model)};
    });
    assert.equal(states[0].key, stateKey(root.state));
    return states;
}
function trace(evidence, root) {
    const search = evidence.searches.find(row => row.layers === 1 && row.rootKey === root.key), states = expectedStates(root);
    assert(search);
    assert.equal(search.events[0].stateKey, states[0].key);
    const steps = [];
    for (let index = 0; index < states.length - 1; index++) {
        const parent = states[index], target = states[index + 1];
        const eventIndex = search.events.findIndex(event => event.stateKey === parent.key);
        if (eventIndex < 0) break;
        const event = search.events[eventIndex], child = event.children.find(child => child.key === target.key);
        if (!child) {steps.push({nextModel: target.models.at(-1), parentVisits: parent.visits, generated: false, reason: 'target-child-absent'}); break;}
        const expandedIndex = search.events.findIndex(event => event.stateKey === target.key);
        const removalIndex = search.events.findIndex((event, i) => i > eventIndex
            && (expandedIndex < 0 || i < expandedIndex) && !event.keptKeys.includes(target.key));
        const kept = event.keptKeys.includes(target.key);
        const reason = !kept ? 'beam-pruned-immediately' : expandedIndex >= 0 ? 'expanded'
            : removalIndex >= 0 ? 'beam-pruned-later' : 'frontier-unexpanded-at-budget';
        const siblings = [...event.children].sort((a, b) => b.score.score - a.score.score || a.key.localeCompare(b.key));
        steps.push({nextModel: target.models.at(-1), parentVisits: parent.visits, generated: true,
            parentKey: parent.key, targetKey: target.key, expansion: event.expansion,
            siblingCount: siblings.length, siblingRank: siblings.findIndex(row => row.key === target.key) + 1,
            keptImmediately: kept, expandedAt: search.events[expandedIndex]?.expansion ?? null,
            droppedAt: reason === 'beam-pruned-later' ? search.events[removalIndex].expansion : null, reason});
        if (reason !== 'expanded') break;
    }
    return {rootKey: root.key, expanded: search.counts.expanded, seedPrefixKeyMatched: true,
        minimumExpansionsForManual: states.length - 1,
        steps, firstLoss: steps.find(step => step.reason !== 'expanded') ?? null,
        fullNonterminalPrefixGenerated: search.events.some(event => event.children.some(child => child.key === states.at(-1).key)),
        frontier: search.frontier};
}
const files = {'legacy-64-01': 'output/gnn-all-actions/v1/kit-01/all/search-evidence.json.gz'};
for (const name of ['fair-64-01', 'fair-256-01', 'legacy-256-01']) {
    const file = resolve(directory, name, 'search-evidence.json.gz');
    if (existsSync(file)) files[name] = file;
}
const cases = {};
for (const [name, file] of Object.entries(files)) {
    const evidence = JSON.parse(gunzipSync(readFileSync(file)));
    cases[name] = {file: resolve(file), sha256: sha(readFileSync(file)), roots: roots.map(root => trace(evidence, root))};
}
const output = {manualFile, manualSHA256: sha(readFileSync(manualFile)), cases,
    teacherRoutesInjected: false, diagnosticOnly: true,
    qualification: 'Manual route identities are matched only after autonomous runs. Tracks nonterminal prefixes, with no assumed MK yaw symmetry. Deeper unmatched suffixes are not described as generated or scored.'};
writeFileSync(resolve(directory, 'manual-branch-trace.json'), JSON.stringify(output, null, 2) + '\n');
console.log(JSON.stringify(Object.fromEntries(Object.entries(cases).map(([name, value]) => [name,
    value.roots.map(root => ({expanded: root.expanded, steps: root.steps, firstLoss: root.firstLoss,
        fullNonterminalPrefixGenerated: root.fullNonterminalPrefixGenerated}))])), null, 2));
