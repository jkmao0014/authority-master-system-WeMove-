import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import fs from 'node:fs';
import {syncBuiltinESMExports} from 'node:module';
import {dirname, isAbsolute, relative, resolve, sep} from 'node:path';
import {fileURLToPath} from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const [sourceArg, outputArg, architectureArg, caseList] = process.argv.slice(2);
assert(sourceArg && outputArg, 'Pass original root, output directory, architecture, and optional case list');
const source = resolve(sourceArg);
const output = resolve(outputArg);
const architectures = architectureArg ? [architectureArg] : ['gcn', 'graph-transformer'];
assert(architectures.every(name => ['gcn', 'graph-transformer'].includes(name)));
const caseNumbers = new Set((caseList ?? '1,2,3,4').split(',').map(Number));
assert([...caseNumbers].every(n => Number.isInteger(n) && n >= 1 && n <= 4));
const lib = '../../algorithms/track_gnn/scripts/lib/';
const {PROJECT_ROOT: algorithmRoot, sha} = await import(lib + 'platform-simulation.mjs');
const read = path => JSON.parse(fs.readFileSync(path, 'utf8'));
const anchorPath = resolve(source, 'output/gravity-start-gcn-4215-upright12-v1');
const anchors = ['01', '05'].map(id => read(resolve(anchorPath, `baseline6238-random${id}.json`)));
const matchedPlan = read(resolve(source, 'output/gravity-upright12-matched-continuations-v3/plan.json'));
const heldStocks = [...new Map(matchedPlan.test.map(({stock}) => [stock.id, stock])).values()]
    .sort((a, b) => a.id.localeCompare(b.id));
assert(heldStocks.length >= 2);
const cases = [
    ...anchors.map(({settings}, i) => ({stock: ['随机01', '随机05'][i], settings})),
    ...heldStocks.slice(0, 2).map(({id, inventory}) => ({
        stock: id,
        settings: {
            ...anchors[0].settings,
            inventory: Object.fromEntries(Object.entries(inventory).map(([model, count]) => [model + '.glb', count])),
        },
    })),
];

const children = new Set();
const originalSpawn = childProcess.spawn;
const originalMkdir = fs.mkdirSync;
const originalWrite = fs.writeFileSync;
const evidenceRoot = resolve(algorithmRoot, 'output/platform-web');
let runOutput;
let ranking;

function evidencePath(path) {
    if (typeof path !== 'string') return path;
    const suffix = relative(evidenceRoot, path);
    if (isAbsolute(suffix) || suffix === '..' || suffix.startsWith('..' + sep)) return path;
    assert(runOutput, 'Experiment output is missing');
    return resolve(runOutput, 'platform-evidence', suffix);
}

// Use the real platform runtime in this process, with its evidence and scorer
// redirected to the experiment. Other child processes and files pass through.
fs.mkdirSync = (path, ...args) => originalMkdir(evidencePath(path), ...args);
fs.writeFileSync = (path, ...args) => originalWrite(evidencePath(path), ...args);
childProcess.spawn = (command, args, options) => {
    const worker = args?.[3];
    if (!worker?.endsWith('gravity_joint_gnn_v1.py') || args[4] !== 'serve') {
        return originalSpawn(command, args, options);
    }
    const child = originalSpawn(command, [
        ...args.slice(0, 3), resolve(here, 'ranker.py'), ...args.slice(4),
    ], options);
    children.add(child);
    child.once('exit', () => children.delete(child));
    let pending;
    const write = child.stdin.write.bind(child.stdin);
    child.stdin.write = (payload, ...rest) => {
        const {graphs} = JSON.parse(payload.toString());
        ranking.requests += 1;
        ranking.graphs += graphs.length;
        for (const graph of graphs) {
            ranking.choices += graph.choices.length;
            ranking.maxNodes = Math.max(ranking.maxNodes, graph.nodes.length);
        }
        pending = performance.now();
        return write(payload, ...rest);
    };
    child.stdout.on('data', chunk => {
        if (pending !== undefined && chunk.includes(10)) {
            ranking.ipcMs += performance.now() - pending;
            pending = undefined;
        }
    });
    return child;
};
syncBuiltinESMExports();

const [{createGravityGcnSearch}, {compareBullet}, {revision}] = await Promise.all([
    import(lib + 'gravity-gcn-platform-v1.mjs'), import(lib + 'bullet-comparison.mjs'),
    import('../../packages/marble-physics/bullet.mjs'),
]);
for (const anchor of anchors) assert.equal(anchor.physicsRevision, revision);
const existingWeights = resolve(root, 'algorithms/track_gnn/ml/models/gravity-gcn-full-6238.pt');
assert.equal(sha(fs.readFileSync(existingWeights)), anchors[0].checkpointSha256);

const signal = new AbortController().signal;
try {
    for (const architecture of architectures) {
        const checkpoint = resolve(output, architecture, 'model.pt');
        const checkpointSha256 = sha(fs.readFileSync(checkpoint));
        const model = {checkpoint, checkpointSha256, trainingSamples: 6238, modelId: 'offline-' + architecture};
        const design = createGravityGcnSearch(model);
        for (const [caseIndex, {stock, settings}] of cases.entries()) {
            if (!caseNumbers.has(caseIndex + 1)) continue;
            assert.equal(settings.budget, 144);
            assert.equal(settings.beamWidth, 6);
            runOutput = resolve(output, architecture, `case-${caseIndex + 1}`);
            originalMkdir(runOutput, {recursive: true});
            ranking = {requests: 0, graphs: 0, choices: 0, maxNodes: 0, ipcMs: 0};
            console.log('searching', architecture, stock);
            const started = performance.now();
            const round = await design(settings, signal);
            const searchMs = performance.now() - started;
            assert.match(round.completionVersion, /-v7$/);
            assert(fs.existsSync(resolve(runOutput, 'platform-evidence/v1/designs', round.searchId + '.json')),
                'Search evidence was not captured in the experiment directory');
            const replay = await compareBullet(round, ({static: data}) => data.scheme, signal);
            assert(!replay.rows.some(row => row.label.status === 'execution-error'), 'Bullet replay failed');
            const byLayer = {};
            for (const layer of [2, 3]) {
                const stats = round.diagnostics.layers[layer];
                assert.equal(stats.budget, 72);
                const passes = replay.rows.filter(row => row.layers === layer && row.label.status === 'success');
                passes.sort((a, b) => b.label.captureTime_s - a.label.captureTime_s ||
                    a.candidateId.localeCompare(b.candidateId));
                const best = passes[0] ?? null;
                assert.equal(stats.successfulCandidates > 0, best !== null);
                assert(Math.abs((stats.longestSuccessfulTime_s ?? 0) - (best?.label.captureTime_s ?? 0)) <= 1 / 240);
                byLayer[layer] = {
                    trials: stats.physicsRuns,
                    passes: stats.successfulCandidates,
                    maxPieces: Math.max(0, ...passes.map(row => row.totalEntities)),
                    best,
                };
            }
            assert(ranking.requests > 0, 'Platform bypassed the scorer');
            const result = {
                architecture, stock, settings, checkpointSha256, completionVersion: round.completionVersion,
                physicsRevision: replay.physicsRevision, physicsProfile: replay.physicsProfile,
                searchMs, ranking, byLayer, replay,
            };
            originalWrite(resolve(runOutput, 'result.json'), JSON.stringify(result, null, 2) + '\n');
            console.log(JSON.stringify({architecture, stock, searchMs, ranking, byLayer}));
        }
    }
} finally {
    for (const child of children) {
        child.stdin.end();
        child.kill();
    }
    Object.assign(fs, {mkdirSync: originalMkdir, writeFileSync: originalWrite});
    childProcess.spawn = originalSpawn;
    syncBuiltinESMExports();
}
