import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { validateCompletionWebConfig, COMPLETION_WEB_VERSION } from '../../assets/vendor/motion-design/IdealCompletionWebConfig.js';
import { runCompletionSearch } from '../../assets/vendor/motion-design/IdealCompletionSearchBenchmark.js';
import { listFreeDurationVerifiedModes, createFreeDurationPlacement, buildFreeDurationConnection,
    buildFreeDurationCandidate, FREE_DURATION_OBJECTIVE } from '../../assets/vendor/motion-design/FreeDurationPlanner.js';
import { createIdealMotionRecord } from '../../assets/vendor/motion-design/IdealMotionObjective.js';
import { buildIdealTrackPath } from '../../assets/vendor/motion-design/IdealTrackPath.js';

export function completionTask(config, searchId) {
    // Wall-clock search IDs identify UI runs, never alter search tie-breaking.
    const taskHash = createHash('sha256').update(JSON.stringify(config)).digest('hex');
    const familyHash = createHash('sha256').update(JSON.stringify({ inventory: config.inventory,
        workspace: config.workspace, length: config.minFunctionalCount })).digest('hex');
    return { ...config, taskId: `interactive-completion-${taskHash.slice(0,20)}`, taskFamilyId: `interactive-completion-family-${familyHash.slice(0,20)}`,
        targetRouteLength: config.minFunctionalCount, startCell: { col: 1, row: 1, layer: 0 }, startOutputDirection: 0 };
}
export function hydrateCompletionCandidate(row, config, search) {
    const modes = listFreeDurationVerifiedModes();
    const sequence = row.nodes.map((node, index) => {
        const mode = modes[node.modelName]?.find(mode => mode.id === node.modeId);
        if (!mode) throw new Error('completion-mode-unavailable');
        return createFreeDurationPlacement(node.modelName, mode, node, index);
    });
    const connections = sequence.slice(1).map((node,index) => buildFreeDurationConnection(sequence[index], node,
        node.modelName === 'MK.glb' ? 'capture' : 'contact'));
    if (connections.some(edge => !edge.geometry?.hardConstraintPassed)) throw new Error('completion-port-check-failed');
    const candidate = buildFreeDurationCandidate({ ...config, initialSpeedCells: 0.70, objective: FREE_DURATION_OBJECTIVE }, sequence, connections, search);
    candidate.candidateId = row.candidateId;
    candidate.taskId = row.taskId;
    candidate.taskFamilyId = completionTask(config, '').taskFamilyId;
    candidate.centerline = buildIdealTrackPath(candidate);
    candidate.idealMotion = createIdealMotionRecord(candidate, config);
    if (candidate.idealMotion.centerlineStatus !== 'available') throw new Error('completion-centerline-unavailable');
    Object.assign(candidate, { idealPathStatus: 'not-run', realityStatus: 'not-tested', formalTrainingEligible: false,
        completionPredictionSemantics: 'prefix-completion-feasibility-not-physical-capture' });
    return candidate;
}
export async function searchCompletionWeb(root, body, signal) {
    if (!/^ideal638c-\d+-[0-9a-f]{8}$/.test(body.searchId || '')) throw new Error('invalid-completion-search-id');
    const input = validateCompletionWebConfig(body.input);
    const task = completionTask(input, body.searchId);
    const worker = spawn(process.env.IDEAL_GNN_PYTHON || 'py', ['ml/score_ideal_completion_search.py'], { cwd: root, windowsHide: true });
    let pending, readyResolve, readyReject, stderr = '', stopped = false;
    const ready = new Promise((yes,no) => { readyResolve = yes; readyReject = no; });
    const abort = () => { const error = new Error('completion-search-cancelled'); readyReject(error); pending?.reject(error); worker.kill(); };
    signal?.addEventListener('abort', abort, { once: true });
    const timeout = setTimeout(abort, 90000);
    worker.stderr.on('data', data => { stderr = (stderr + data).slice(-4000); });
    worker.stdin.on('error', error => { readyReject(error); pending?.reject(error); });
    worker.on('error', error => { readyReject(error); pending?.reject(error); });
    worker.on('exit', code => { if (!stopped) { const error = new Error(`completion-worker-exit:${code}:${stderr}`); readyReject(error); pending?.reject(error); } });
    createInterface({ input: worker.stdout }).on('line', line => {
        try { const value = JSON.parse(line); if (value.ready) readyResolve(value);
            else if (pending) { const current = pending; pending = null; current.resolve(value.probabilities); }
        } catch(error) { readyReject(error); pending?.reject(error); }
    });
    try {
        const modelContext = (await ready).frozenModels;
        const result = await runCompletionSearch(task, { method: 'gnn', maxNodes: input.maxNodes, beamWidth: input.beamWidth,
            scoreActions: (method, rows) => new Promise((yes,no) => {
                if (signal?.aborted) return no(new Error('completion-search-cancelled'));
                pending = { resolve: yes, reject: no }; worker.stdin.write(`${JSON.stringify({ method, rows })}\n`);
            }) });
        if (signal?.aborted) throw new Error('completion-search-cancelled');
        const search = { status: result.budgetStatus, nodesExpanded: result.nodesExpanded, maxNodes: input.maxNodes };
        result.completeCandidates = result.completeCandidates.map(row => hydrateCompletionCandidate(row, input, search));
        Object.assign(result, { search, topCandidates: result.completeCandidates.slice(0,input.topK), input,
            searchId: body.searchId, modelContext, version: COMPLETION_WEB_VERSION,
            limitation: 'Only 2/5/6/MK, exact 10/12; automatic fixed 2.glb origin (1,1,0), output 0; exploratory beyond training distribution',
            ranking: 'prefix-GNN-guidance; completed-candidates-centerline-length-desc', formalTrainingEligible: false });
        const payload = { version: COMPLETION_WEB_VERSION, searchId: body.searchId, input, result,
            createdAt: new Date().toISOString(), physicalExperiments: 0, formalTrainingEligible: false };
        payload.inputSha256 = createHash('sha256').update(JSON.stringify(input)).digest('hex');
        const dir = resolve(root,'output/interactive/phase638f6f'); await mkdir(dir,{recursive:true});
        await writeFile(resolve(dir,`${body.searchId}.json`),`${JSON.stringify(payload,null,2)}\n`,{flag:'wx'});
        return payload;
    } finally {
        stopped = true; clearTimeout(timeout); signal?.removeEventListener('abort',abort);
        worker.stdin.end('{"method":"stop"}\n');
        const cleanup = setTimeout(() => worker.kill(), 2000); cleanup.unref(); worker.once('exit',() => clearTimeout(cleanup));
    }
}
