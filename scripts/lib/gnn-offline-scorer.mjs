import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {resolve} from 'node:path';

export async function offlineScorer(modelDirectory, onFrame = () => {}, onErrorText = () => {}) {
    const moduleRoot = resolve('algorithms/track_gnn');
    const child = spawn(resolve('.venv-gnn/Scripts/python.exe'), ['-u', '-X', 'utf8',
        'ml/serve_rendered_pose3d_boundary_v1.py', resolve(modelDirectory)],
    {cwd: moduleRoot, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],
        env: {...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1'}});
    const lines = createInterface({input: child.stdout}), pending = new Map();
    let readyYes, readyNo, sequence = 0, closing = false;
    const ready = new Promise((yes, no) => {readyYes = yes; readyNo = no;});
    const initialization = setTimeout(() => fail(Error('Offline GNN initialization timed out')), 120000);
    function fail(error) {
        clearTimeout(initialization);
        readyNo(error);
        for (const request of pending.values()) {clearTimeout(request.timer); request.no(error);}
        pending.clear();
        if (!closing) {closing = true; child.kill();}
        lines.close();
    }
    child.on('error', fail);
    child.stdin.on('error', fail);
    child.on('exit', code => {if (!closing) fail(Error('Offline GNN exited ' + code));});
    child.stderr.on('data', data => onErrorText(String(data)));
    lines.on('line', line => {
        try {
            const value = JSON.parse(line);
            if (value.ready) {clearTimeout(initialization); readyYes(value); return;}
            const request = pending.get(value.id);
            assert(request);
            clearTimeout(request.timer); pending.delete(value.id);
            if (value.error) request.no(Error(value.error));
            else {assert.equal(value.results.length, request.items.length); onFrame({items: request.items, results: value.results}); request.yes(value.results);}
        } catch (error) {fail(error);}
    });
    await ready;
    return {
        async score(items) {
            assert(!closing);
            const results = [];
            for (let start = 0; start < items.length; start += 512) {
                const group = items.slice(start, start + 512), id = ++sequence;
                results.push(...await new Promise((yes, no) => {
                    const timer = setTimeout(() => fail(Error('Offline GNN scoring timed out')), 120000);
                    pending.set(id, {items: group, yes, no, timer});
                    child.stdin.write(JSON.stringify({id, items: group}) + '\n');
                }));
            }
            return results;
        },
        close() {if (!closing) {closing = true; clearTimeout(initialization); child.stdin.end(); child.kill(); lines.close();}}
    };
}
