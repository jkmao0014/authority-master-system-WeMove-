import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const directory = resolve(process.argv[2]);
const selected = JSON.parse(readFileSync(resolve(directory, 'platform-case.json')));
const base = process.env.GNN_PLATFORM_URL || 'http://127.0.0.1:5273';
const save = (name, value) => writeFileSync(resolve(directory, name), JSON.stringify(value, null, 2) + '\n');
async function api(path, body) {
    const response = await fetch(base + '/api/v1/' + path, {
        method: body ? 'POST' : 'GET', headers: {'content-type': 'application/json'},
        body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(740000)
    });
    const value = await response.json();
    assert(response.ok && !value.error, JSON.stringify({path, status: response.status, error: value.error}));
    return value.data;
}
const model = await api('gnn/model');
assert.equal(model.runtime.owner, 'platform');
const {inventory, geometryFamily, ...input} = selected.input;
const design = await api('gnn/design', {...input, kit: {
    id: selected.kitId, version: selected.kitVersion, project_id: selected.projectId
}});
assert(design.entries.length);
assert.equal(design.kit.id, selected.kitId);
save('platform-api-design.json', design);
console.log(JSON.stringify({phase: 'platform-designed', candidates: design.entries.length}));
const comparison = await api('gnn/compare', {searchId: design.searchId});
assert(comparison.bestCandidateId);
save('platform-api-comparison.json', comparison);
const scheme = await api('gnn/scheme', {searchId: design.searchId, candidateId: comparison.bestCandidateId});
assert.equal(scheme.kit.id, selected.kitId);
assert(scheme.instances.length <= 16);
save('platform-api-scheme.json', scheme);
await api('track-schemes/validate', {scheme});
const job = await api('marble-simulation-jobs', {project_id: selected.projectId, scheme});
save('platform-api-job.json', job);
let completed;
for (let attempt = 0; attempt < 120; attempt++) {
    completed = await api('jobs/' + job.id);
    if (['succeeded', 'failed', 'cancelled'].includes(completed.status)) break;
    await delay(1000);
}
assert.equal(completed.status, 'succeeded', JSON.stringify(completed.error));
const simulation = completed.result.outputs.simulation;
const compared = comparison.bestPhysical.simulation;
const fields = ['elapsed_s', 'goal_event', 'termination', 'ball', 'time_step_s', 'gravity_mps2',
    'stop_policy', 'trajectory', 'reached', 'physics_profile_id'];
for (const field of fields) assert.deepEqual(simulation[field], compared[field], field);
save('platform-api-completed-job.json', completed);
const result = {passed: true, base, kitId: selected.kitId, projectId: selected.projectId,
    searchId: design.searchId, jobId: job.id, runtime: model.runtime, candidates: design.entries.length,
    successfulCandidates: comparison.successfulCandidates, usedEntities: scheme.instances.length,
    bestTime_s: comparison.bestSuccessfulTime_s, actualGoalTime_s: simulation.goal_event.t,
    actualPlatformTraceMatched: true, fields, trajectoryFrames: simulation.trajectory.length};
save('platform-api-result.json', result);
console.log(JSON.stringify(result));
