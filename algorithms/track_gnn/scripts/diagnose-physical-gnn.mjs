import { spawn } from 'node:child_process';
import { existsSync, readFileSync, realpathSync, mkdirSync } from 'node:fs';
import { resolve, relative, delimiter } from 'node:path';
import { pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { trainingSnapshot } from './run-physical-gnn-development.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable } from './lib/physical-pilot-files.mjs';

export const P37_TRAINING = 'ml/experiments/physical-gnn-development/p37-v1/3df412d899cb0423';
export const diagnosticSnapshot = () => ({ protected: trainingSnapshot(), frozenTraining: treeHashes(resolve(root, P37_TRAINING)) });
export async function diagnose(mode) {
    if (!['analyze', 'verify-only'].includes(mode)) throw Error('P38-mode-analyze-or-verify-only');
    const before = diagnosticSnapshot(), audit = read(resolve(root, P37_TRAINING, 'protected-data-audit.json'));
    if (JSON.stringify(audit.protectedBeforeTraining) !== JSON.stringify(before.protected)) throw Error('P38-old-inputs-changed');
    const startedAt = new Date().toISOString();
    const executable = process.env.P37_PYTHON ?? resolve(process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe');
    if (!existsSync(executable)) throw Error('P38-Python-not-found');
    const result = await new Promise(done => {
        const child = spawn(executable, ['ml/diagnose_physical_gnn.py', '--' + mode], { cwd: root, windowsHide: true,
            env: { ...process.env, PYTHONUTF8: '1', PYTHONPATH: [existsSync('C:/pt312') ? 'C:/pt312' : null, process.env.PYTHONPATH].filter(Boolean).join(delimiter) } });
        let stdout = '', stderr = '', error = null;
        child.stdout.on('data', b => { stdout += b.toString('utf8'); });
        child.stderr.on('data', b => { stderr += b.toString('utf8'); });
        child.on('error', e => { error = e.message; }); child.on('close', code => done({ code, stdout, stderr, error }));
    });
    if (JSON.stringify(diagnosticSnapshot()) !== JSON.stringify(before)) throw Error('P38-immutable-data-or-model-changed');
    const output = resolve(root, 'output/physical-gnn-diagnostic-invocations/p38-v1', startedAt.replaceAll(/[:.]/g, '-'));
    mkdirSync(output, { recursive: true });
    const logFiles = { 'python-output.log': result.stdout + result.stderr,
        'invocation.json': json({ mode, startedAt, finishedAt: new Date().toISOString(), exitCode: result.code, error: result.error,
            protectedAndModelsUnchanged: true, modelTestOpened: false, optimizerSteps: 0, newPhysicalTrials: 0,
            wrapperSHA256: digest(readFileSync(new URL(import.meta.url))), formalTrainingEligible: false }) };
    for (const [name, content] of Object.entries(logFiles)) immutable(resolve(output, name), content);
    immutable(resolve(output, 'output-manifest.json'), json({ files: Object.fromEntries(Object.entries(logFiles).map(([name, c]) => [name, digest(c)])) }));
    if (result.code !== 0 || result.error) throw Error('P38-Python-failed-see-' + relative(root, output));
    const parsed = JSON.parse(result.stdout);
    return { ...parsed, output: relative(root, parsed.output).replaceAll('\\', '/'),
        invocationDirectory: relative(root, output).replaceAll('\\', '/'), protectedAndModelsUnchanged: true };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2);
        if (a.length !== 1 || !['--analyze', '--verify-only'].includes(a[0])) throw Error('P38-usage: --analyze | --verify-only');
        console.log(JSON.stringify(await diagnose(a[0].slice(2)), null, 2));
    } catch (error) { console.error(error.message); process.exitCode = 1; }
}
