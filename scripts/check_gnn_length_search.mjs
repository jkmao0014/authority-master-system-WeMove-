import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';

const root = resolve('.'), output = resolve(root, 'output/gnn-length-search/v1');
const cases = JSON.parse(readFileSync(resolve(root, 'output/gnn-cache/v1/api-cases.json')));
const baseline = resolve(root, 'output/gnn-migration/v1/488135e9-4e55-434f-a23a-6bfc44e0d248');
const base = process.env.GNN_CACHE_API_URL || 'http://127.0.0.1:5173';
const selectedNumbers = process.argv.find(argument => argument.startsWith('--kits='))?.slice(7).split(',').map(Number);
const compare = process.argv.includes('--compare');
mkdirSync(output, {recursive: true});
async function api(action, body) {
    const response = await fetch(base + '/api/v1/gnn/' + action, {
        method: body ? 'POST' : 'GET', headers: {'content-type': 'application/json'},
        body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(750000)
    });
    const value = await response.json();
    assert(response.ok && !value.error, JSON.stringify({action, status: response.status, value}));
    return value.data;
}
const metadata = await api('model');
assert.equal(metadata.rendered.searchVersion, 'functional-count-diverse-pose3d-search-v8');
const rows = [];
for (const selected of cases.filter(row => !selectedNumbers || selectedNumbers.includes(row.number))) {
    const prefix = 'kit-' + String(selected.number).padStart(2, '0');
    const {inventory, geometryFamily, ...input} = selected.input;
    const body = {...input, kit: {id: selected.kitId, version: selected.kitVersion, project_id: selected.projectId}};
    const started = performance.now(), round = await api('design', body);
    const elapsedMs = performance.now() - started;
    writeFileSync(resolve(output, prefix + '-platform-design.json'), JSON.stringify(round, null, 2) + '\n');
    assert.equal(round.diagnostics.version, metadata.rendered.searchVersion);
    assert(round.diagnostics.expanded <= input.budget);
    for (const entry of round.entries) {
        const {plan} = entry.static, {prediction} = entry;
        const active = new Set(plan.visits.map(visit => visit.id));
        assert.equal(prediction.functionalEntities, active.size);
        assert.equal(prediction.totalEntities, plan.entities.length);
        assert.equal(prediction.supportEntities, plan.entities.length - active.size);
        assert(plan.entities.length <= 16);
        for (const [model, count] of Object.entries(prediction.used)) {
            assert(count <= (selected.input.inventory[model + '.glb'] ?? 0));
        }
    }
    console.log(JSON.stringify({kit: selected.number, phase: 'design', candidates: round.entries.length,
        maximumFunctional: Math.max(0, ...round.entries.map(entry => entry.prediction.functionalEntities)), elapsedMs}));
    let physical;
    if (compare) {
        physical = await api('compare', {searchId: round.searchId});
        writeFileSync(resolve(output, prefix + '-platform-comparison.json'), JSON.stringify(physical, null, 2) + '\n');
        assert.equal(physical.rows.length, round.entries.length);
        console.log(JSON.stringify({kit: selected.number, phase: 'compare', successful: physical.successfulCandidates,
            bestTime_s: physical.bestSuccessfulTime_s}));
    }
    const repeatedAt = performance.now(), repeated = await api('design', body);
    const cacheMs = performance.now() - repeatedAt;
    assert(repeated.cache.hit);
    assert.notEqual(repeated.searchId, round.searchId);
    assert.deepEqual(repeated.entries, round.entries);
    if (compare && physical.rows.every(row => row.label.status !== 'execution-error')) {
        assert(repeated.cachedComparison);
        assert.deepEqual(repeated.cachedComparison.rows, physical.rows);
    }
    const candidate = physical?.bestCandidateId || round.entries[0]?.candidateId;
    if (candidate) {
        const scheme = await api('scheme', {searchId: repeated.searchId, candidateId: candidate});
        assert.equal(scheme.kit.id, selected.kitId);
        assert(scheme.instances.length <= 16);
    }
    const previous = JSON.parse(readFileSync(resolve(baseline, prefix + '-platform-design.json')));
    const retainedIds = new Set(round.entries.map(entry => entry.candidateId));
    assert(previous.entries.every(entry => retainedIds.has(entry.candidateId)), 'Original portfolio must remain available');
    const previousPhysical = JSON.parse(readFileSync(resolve(baseline, prefix + '-platform-comparison.json')));
    if (physical && previousPhysical.bestSuccessfulTime_s !== null) {
        assert(physical.bestSuccessfulTime_s >= previousPhysical.bestSuccessfulTime_s - 1e-12,
            'Existing successful result must remain available for measured comparison');
    }
    rows.push({kit: selected.number, candidates: round.entries.length, elapsedMs, cacheMs,
        previousMaximumFunctional: Math.max(0, ...previous.entries.map(entry => entry.prediction.functionalEntities)),
        maximumFunctional: Math.max(0, ...round.entries.map(entry => entry.prediction.functionalEntities)),
        maximumFunctionalByLayer: Object.fromEntries([1, 2, 3, 4].map(layer => [layer,
            Math.max(0, ...round.entries.filter(entry => entry.prediction.actualLayers === layer).map(entry => entry.prediction.functionalEntities))])),
        physical: physical ? {successful: physical.successfulCandidates, bestTime_s: physical.bestSuccessfulTime_s,
            maximumSuccessfulFunctional: Math.max(0, ...physical.rows.filter(row => row.label.status === 'success').map(row => row.functionalEntities))} : null,
        baselinePreserved: true, searchId: round.searchId, cacheExpiresAt: repeated.cache.expiresAt});
    writeFileSync(resolve(output, 'api-validation.json'), JSON.stringify({passed: true, base,
        searchVersion: metadata.rendered.searchVersion, physicalCompared: compare, cases: rows.length, rows}, null, 2) + '\n');
}
console.log(JSON.stringify({passed: true, cases: rows.length, physicalCompared: compare}));
