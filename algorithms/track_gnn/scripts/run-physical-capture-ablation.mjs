import { spawn } from 'node:child_process';
import { existsSync, readFileSync, realpathSync, mkdirSync } from 'node:fs';
import { resolve, relative, dirname, delimiter } from 'node:path';
import { pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { diagnosticSnapshot } from './diagnose-physical-gnn.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable } from './lib/physical-pilot-files.mjs';
export const P38_DIAGNOSIS = 'output/physical-gnn-diagnostics/p38-v1/a815cf0683e09109';
export const ablationSnapshot = () => ({ prior: diagnosticSnapshot(), diagnosis: treeHashes(resolve(root, P38_DIAGNOSIS)) });
export async function runAblation({ mode, directory, maxNew = 2, ...extra }) {
    if (!['prepare-only', 'train', 'verify-only'].includes(mode) || !Number.isInteger(maxNew) || maxNew < 1 || maxNew > 6
        || Object.keys(extra).length || mode !== 'prepare-only' && !directory || mode === 'prepare-only' && (directory || maxNew !== 2)) throw Error('P39-invalid-options');
    const before = ablationSnapshot(), startedAt = new Date().toISOString();
    let output = directory ? realpathSync(resolve(root, directory)) : null;
    if (output && dirname(output) !== resolve(root, 'ml/experiments/physical-capture-ablation/p39-v1')) throw Error('P39-directory-scope');
    if (output) {
        const audit = read(resolve(output, 'protected-audit.json'));
        if (JSON.stringify(audit.before) !== JSON.stringify(before) || audit.wrapperSHA256 !== digest(readFileSync(new URL(import.meta.url)))) throw Error('P39-protected-or-wrapper-changed');
    }
    const exe = process.env.P37_PYTHON ?? resolve(process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe');
    if (!existsSync(exe)) throw Error('P39-Python-not-found');
    const result = await new Promise(done => {
        const args = mode === 'prepare-only' ? ['--prepare-only'] : ['--' + mode, '--directory', output, '--max-new-runs', String(maxNew)];
        const child = spawn(exe, ['ml/train_physical_capture_ablation.py', ...args], { cwd: root, windowsHide: true,
            env: { ...process.env, PYTHONUTF8: '1', PYTHONPATH: [existsSync('C:/pt312') ? 'C:/pt312' : null, process.env.PYTHONPATH].filter(Boolean).join(delimiter) } });
        let stdout = '', stderr = '', error = null;
        child.stdout.on('data', b => { stdout += b.toString('utf8'); });
        child.stderr.on('data', b => { const s = b.toString('utf8'); stderr += s; process.stderr.write(s); });
        child.on('error', e => { error = e.message; }); child.on('close', code => done({ code, stdout, stderr, error }));
    });
    if (JSON.stringify(ablationSnapshot()) !== JSON.stringify(before)) throw Error('P39-protected-inputs-changed');
    const log = resolve(root, 'output/physical-capture-ablation-runs/p39-v1', startedAt.replaceAll(/[:.]/g, '-'));
    mkdirSync(log, { recursive: true });
    const files = { 'python-output.json': result.stdout, 'training.log': result.stderr,
        'invocation.json': json({ startedAt, finishedAt: new Date().toISOString(), mode, directory, maxNew,
            exitCode: result.code, error: result.error, oldDataAndModelsUnchanged: true, modelTestOpened: false, newPhysicalRuns: 0, formalTrainingEligible: false }) };
    for (const [name, c] of Object.entries(files)) immutable(resolve(log, name), c);
    immutable(resolve(log, 'output-manifest.json'), json({ files: Object.fromEntries(Object.entries(files).map(([n, c]) => [n, digest(c)])) }));
    if (result.code !== 0 || result.error) throw Error('P39-Python-failed-see-' + relative(root, log));
    const parsed = JSON.parse(result.stdout); output = realpathSync(parsed.output);
    if (mode === 'prepare-only') immutable(resolve(output, 'protected-audit.json'), json({ before, protocolSHA256: parsed.protocolSHA256,
        wrapperSHA256: digest(readFileSync(new URL(import.meta.url))), hashSealedBytesOnlyNoOutcomeParsing: true, formalTrainingEligible: false }));
    return { ...parsed, output: relative(root, output).replaceAll('\\', '/'),
        invocationDirectory: relative(root, log).replaceAll('\\', '/'), oldDataAndModelsUnchanged: true, newPhysicalRuns: 0, modelTestOpened: false };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2);
        if (a.length === 1 && a[0] === '--prepare-only') console.log(JSON.stringify(await runAblation({ mode: 'prepare-only' }), null, 2));
        else if ([3, 5].includes(a.length) && ['--train', '--verify-only'].includes(a[0]) && a[1] === '--directory'
            && (a.length === 3 || a[0] === '--train' && a[3] === '--max-new-runs' && /^[1-6]$/.test(a[4]))) {
            console.log(JSON.stringify(await runAblation({ mode: a[0].slice(2), directory: a[2], maxNew: a.length === 5 ? Number(a[4]) : 2 }), null, 2));
        } else throw Error('P39-usage: --prepare-only | --train|--verify-only --directory DIR [--max-new-runs1..6]');
    } catch (e) { console.error(e.message); process.exitCode = 1; }
}
