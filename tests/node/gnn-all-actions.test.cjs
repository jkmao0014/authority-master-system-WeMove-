const test = require('node:test');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const library = path.resolve(__dirname, '../../algorithms/track_gnn/scripts/lib');

test('all aligned proposals reach geometry checks and every unique legal action reaches GNN scoring', async () => {
    const {createSearchSession} = await import(pathToFileURL(path.join(library, 'rendered-resumable-pose3d-search-v1.mjs')));
    const proposals = Array.from({length: 58}, (_, index) => ({modeId: String(index).padStart(3, '0'),
        entity: {model: '9', center_mm: [24, -24, 24]}, index}));
    const run = async allActions => {
        const appended = [], scored = [];
        const session = createSearchSession({key: 'root', entities: [], visits: []}, {}, [], {
            arm: 'gnn', budget: {expansions: 1, beam: 4, modesPerExpansion: 12, maximumVisits: 64},
            score: async items => {scored.push(...items.map(item => item.input.index)); return items.map(() => ({score: 1}));},
            dependencies: {
                selectModes: allActions ? values => values : undefined,
                align: () => proposals,
                append: (state, proposal) => {
                    appended.push(proposal.index);
                    if (proposal.index === 13) return [];
                    return [{state: {key: 'child-' + proposal.index, entities: [], visits: []}, action: {index: proposal.index}}];
                },
                finish: () => null, key: state => state.key, decision: (state, action) => action
            }
        });
        await session.advance(1);
        return {appended, scored, result: await session.result()};
    };
    const previous = await run(false), current = await run(true);
    assert.equal(previous.appended.length, 12);
    assert.equal(current.appended.length, 58);
    assert.equal(current.scored.length, 57);
    assert(!current.scored.includes(13));
    assert(current.scored.includes(57));
    assert.equal(current.result.counts.modePruned, 0);
    assert.equal(current.result.counts.scoredActions, 57);
    assert.equal(current.result.counts.expanded, 1);
    assert.equal(current.result.counts.beamPruned, 53);
});

test('the manually demonstrated 10-to-9 straight action reaches scoring with the actual geometry', async () => {
    const load = name => import(pathToFileURL(path.join(library, name)));
    const {createSearchSession} = await load('rendered-resumable-pose3d-search-v1.mjs');
    const {webForwardModes} = await load('rendered-pose3d-web-search-v5.mjs');
    const {alignedModes, appendForwardVariants} = await load('rendered-forward-pose3d-v3.mjs');
    const {installExactQueryCache} = await load('rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const modes = webForwardModes();
    const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const mode = modes.find(m => m.model === '10' && m.input === 'y-:2' && m.output === 'y+:1'
        && JSON.stringify(m.r) === JSON.stringify(identity));
    assert(mode);
    const inventory = Object.fromEntries([...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'].map(m => [m, 1]));
    for (const m of ['8', '9', '12']) inventory[m]++;
    const state = {inventory, entities: [{id: 'start', model: '10', center_mm: [312, -312, 24],
        r: mode.r, quaternion_xyzw: mode.quaternion_xyzw}],
        visits: [{id: 'start', input: mode.input, output: mode.output, kind: mode.kind,
            provenance: mode.provenance, witness: mode.localPoints}]};
    const scored = [];
    const session = createSearchSession(state, {}, modes, {arm: 'gnn',
        budget: {modesPerExpansion: 12, maximumVisits: 64, beam: 4, bearingVariants: 3, supportPops: 48},
        score: async items => {scored.push(...items.map(item => item.input)); return items.map(() => ({score: 1}));},
        dependencies: {selectModes: values => values, align: alignedModes, append: appendForwardVariants,
            finish: () => null, decision: (before, action) => action}});
    await session.advance(1);
    const result = await session.result();
    assert.equal(result.counts.modePruned, 0);
    assert.equal(result.counts.appendAttempts, 58);
    assert(scored.some(action => action.visit.input === 'y-:2' && action.visit.output === 'y+:1'
        && action.newEntities.some(e => e.model === '9'
            && JSON.stringify(e.r) === JSON.stringify(identity)
            && JSON.stringify(e.center_mm) === JSON.stringify([312, -264, 24]))));
});
