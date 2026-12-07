import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {pose3dModel, MODEL_DIRECTORY} from './rendered-pose3d-model-v7.mjs';
import {PROJECT_ROOT as root, stable} from './platform-simulation.mjs';

export async function boundaryScorer({onFrame = () => {}, modelDirectory = MODEL_DIRECTORY, entryScript = 'ml/serve_rendered_pose3d_boundary_v1.py'} = {}) {
    if (modelDirectory === MODEL_DIRECTORY) pose3dModel();
    const child = spawn(resolve(root, '.venv-p98/Scripts/python.exe'), [
        '-u', '-X', 'utf8', entryScript, modelDirectory
    ], {cwd: root, windowsHide: true});
    const lines = createInterface({input: child.stdout});
    const pending = new Map();
    let sequence = 0, closing = false, readyYes, readyNo;
    const ready = new Promise((yes, no) => {readyYes = yes; readyNo = no;});
    const initializationTimer = setTimeout(() => fail(Error('GNN initialization timed out')), 120000);
    function fail(error) {
        clearTimeout(initializationTimer);
        readyNo(error);
        for (const request of pending.values()) {
            clearTimeout(request.timer);
            request.no(error);
        }
        pending.clear();
        if (!closing) {closing = true; child.kill();}
        lines.close();
    }
    child.on('error', fail);
    child.stdin.on('error', fail);
    child.on('exit', code => {if (!closing) fail(Error('GNN process exited ' + code));});
    child.stderr.on('data', data => process.stderr.write(data));
    lines.on('line', line => {
        try {
            const value = JSON.parse(line);
            if (value.ready) {clearTimeout(initializationTimer); readyYes(value); return;}
            const request = pending.get(value.id);
            assert(request);
            pending.delete(value.id);
            clearTimeout(request.timer);
            if (value.error) request.no(Error(value.error));
            else {
                assert.equal(value.results.length, request.items.length);
                onFrame({id: value.id, items: request.items, results: value.results,
                    ...(value.candidateGraph ? {candidateGraph:value.candidateGraph}: {})});
                request.yes(value.results);
            }
        } catch (error) {fail(error);}
    });
    const description = await ready;
    return {
        async score(items) {
            assert(!closing);
            const results = new Array(items.length);
            const batches = scoringBatches(items, Boolean(description.candidateGraphVersion));
            for (const indices of batches) {
                const group = indices.map(i=>items[i]), id = ++sequence;
                const scores = await new Promise((yes, no) => {
                    const timer = setTimeout(() => fail(Error('GNN scoring timed out')), 60000);
                    pending.set(id, {items: group, yes, no, timer});
                    child.stdin.write(JSON.stringify({id, items: group}) + '\n');
                });
                for (const [i, index] of indices.entries()) results[index] = scores[i];
            }
            return results;
        },
        close() {
            if (closing) return;
            closing = true;
            clearTimeout(initializationTimer);
            for (const request of pending.values()) {
                clearTimeout(request.timer);
                request.no(Error('GNN scoring cancelled'));
            }
            pending.clear();
            child.stdin.end();
            child.kill();
            lines.close();
        }
    };
}

export function scoringBatches(items, shared) {
    const groups = new Map();
    for (const [i, item] of items.entries()) {
        const key = shared && item.kind==='action' ? stable(item.input.state) : i;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(i);
    }
    const batches = [];
    let batch = [];
    for (const indices of groups.values()) {
        assert(indices.length <= 4096, 'Too many legal actions from one partial layout');
        if (batch.length && batch.length + indices.length > 512) {
            batches.push(batch);
            batch = [];
        }
        batch.push(...indices);
    }
    if (batch.length) batches.push(batch);
    return batches;
}
