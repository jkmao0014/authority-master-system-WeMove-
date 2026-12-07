import { spawn } from 'node:child_process';
import { existsSync, readFileSync, mkdirSync, realpathSync } from 'node:fs';
import { resolve, relative, dirname, delimiter } from 'node:path';
import { root } from './run-balanced-physical-batch.mjs';
import { P36_PROTECTED } from './run-sealed-counterflow-physics.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable } from './lib/physical-pilot-files.mjs';

export const P37_PROTECTED = [...P36_PROTECTED, 'output/physical-counterflow-sealed-run/p36-v1/bbacd37c7b3ea6a7'];
export const trainingSnapshot = () => Object.fromEntries(P37_PROTECTED.map(d => [d, treeHashes(resolve(root, d))]));
function python(args) {
    const executable = process.env.P37_PYTHON ?? resolve(process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe');
    if (!existsSync(executable)) throw Error('P37-Python-not-found-set-P37_PYTHON');
    return new Promise(done => {
        const child = spawn(executable, ['ml/train_physical_gnn_development.py', ...args], { cwd: root, windowsHide: true,
            env: { ...process.env, PYTHONUTF8: '1', PYTHONPATH: [existsSync('C:/pt312') ? 'C:/pt312' : null, process.env.PYTHONPATH].filter(Boolean).join(delimiter) } });
        let stdout = '', stderr = '', error = null;
        child.stdout.on('data', b => { stdout += b.toString('utf8'); });
        child.stderr.on('data', b => { const s = b.toString('utf8'); stderr += s; process.stderr.write(s); });
        child.on('error', e => { error = e.message; }); child.on('close', code => done({ code, stdout, stderr, error }));
    });
}
export async function runDevelopment({ mode, directory, maxNew = 3, ...unsupported }) {
    if (!['prepare-only', 'train', 'verify-only'].includes(mode) || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 9
        || Object.keys(unsupported).length || mode !== 'prepare-only' && !directory || mode === 'prepare-only' && (directory || maxNew !== 3)) throw Error('P37-invalid-options');
    const before = trainingSnapshot(), invocationAt = new Date().toISOString();
    let output = directory ? realpathSync(resolve(root, directory)) : null;
    if (output && (dirname(output) !== resolve(root, 'ml/experiments/physical-gnn-development/p37-v1') || !/^[a-f0-9]{16}$/.test(output.split(/[\\/]/).at(-1)))) throw Error('P37-output-scope');
    if (output) {
        const audit = read(resolve(output, 'protected-data-audit.json'));
        if (JSON.stringify(audit.protectedBeforeTraining) !== JSON.stringify(before) || audit.wrapperSHA256 !== digest(readFileSync(new URL(import.meta.url)))) throw Error('P37-protected-inputs-or-wrapper-changed');
    }
    const result = await python(mode === 'prepare-only' ? ['--prepare-only'] : ['--' + mode, '--directory', output, '--max-new-runs', String(maxNew)]);
    if (JSON.stringify(trainingSnapshot()) !== JSON.stringify(before)) throw Error('P37-protected-data-changed-during-training-or-validation');
    if (result.code !== 0 || result.error) throw Error('P37-Python-failed-no-test-opening-authorized');
    const parsed = JSON.parse(result.stdout); output = realpathSync(parsed.output);
    const auditFile = resolve(output, 'protected-data-audit.json');
    if (mode === 'prepare-only') immutable(auditFile, json({ version: 'development-training-protection-p37-v1',
        protocolSHA256: parsed.protocolSHA256, protectedBeforeTraining: before, wrapperSHA256: digest(readFileSync(new URL(import.meta.url))),
        accessScope: 'snapshot hashing only, not parsing sealed labels or using them in model selection', formalTrainingEligible: false }));
    const logDirectory = resolve(root, 'output/physical-gnn-development-invocations/p37-v1', invocationAt.replaceAll(/[:.]/g, '-'));
    mkdirSync(logDirectory, { recursive: true });
    const files = { 'python-result.json': result.stdout, 'training.log': result.stderr, 'invocation.json': json({ mode, invocationAt,
        finishedAt: new Date().toISOString(), output: relative(root, output).replaceAll('\\', '/'), maxNew,
        protectedArtifactsUnchanged: true, modelTestOpened: false, newPhysicalRuns: 0, formalTrainingEligible: false }) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(logDirectory, f), content);
    immutable(resolve(logDirectory, 'output-manifest.json'), json({ files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])) }));
    return { output: relative(root, output).replaceAll('\\', '/'), mode, protocolSHA256: parsed.protocolSHA256,
        executedRunsThisInvocation: parsed.executedRunsThisInvocation ?? 0, optimizerStepsThisInvocation: parsed.optimizerStepsThisInvocation,
        completedRuns: parsed.completedRuns ?? 0, reportDirectory: parsed.reportDirectory ?? null,
        learnedMethods: parsed.comparison?.learnedMethods ?? null, selection: parsed.selection ?? null,
        protectedArtifactsUnchanged: true, testOrSealedLabelsUsed: false, newPhysicalRuns: 0,
        invocationDirectory: relative(root, logDirectory).replaceAll('\\', '/'), formalTrainingEligible: false };
}
if (process.argv[1] && new URL('file:///' + realpathSync(process.argv[1]).replaceAll('\\', '/')).href === import.meta.url) {
    try { const a = process.argv.slice(2);
        if (a.length === 1 && a[0] === '--prepare-only') console.log(JSON.stringify(await runDevelopment({ mode: 'prepare-only' }), null, 2));
        else if (['--train', '--verify-only'].includes(a[0]) && [3, 5].includes(a.length) && a[1] === '--directory'
            && (a.length === 3 || a[0] === '--train' && a[3] === '--max-new-runs' && /^[1-9]$/.test(a[4]))) {
            console.log(JSON.stringify(await runDevelopment({ mode: a[0].slice(2), directory: a[2], maxNew: a.length === 5 ? Number(a[4]) : 3 }), null, 2));
        } else throw Error('P37-usage: --prepare-only | --train|--verify-only --directory ml/experiments/physical-gnn-development/p37-v1/HASH [--max-new-runs1..9]');
    } catch (error) { console.error(error.message); process.exitCode = 1; }
}
