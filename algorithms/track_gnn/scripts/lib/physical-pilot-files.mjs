import { readFileSync, writeFileSync, existsSync, mkdirSync, openSync, fsyncSync, closeSync, renameSync } from 'node:fs';
import { resolve, relative, dirname } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { root } from '../run-balanced-physical-batch.mjs';
export const digest = b => createHash('sha256').update(b).digest('hex');
export const json = v => JSON.stringify(v) + '\n';
export const read = f => JSON.parse(readFileSync(f));
export function immutable(file, content, verifyOnly = false) {
    if (existsSync(file)) { if (readFileSync(file, 'utf8') !== content) throw Error('pilot-immutable-mismatch: ' + file); return; }
    if (verifyOnly) throw Error('pilot-missing-frozen-file: ' + file);
    const fd = openSync(file, 'wx'); try { writeFileSync(fd, content); fsyncSync(fd); } finally { closeSync(fd); }
}
export function sourceTreeHashes(entry) {
    const seen = new Map();
    function visit(f) {
        if (seen.has(f)) return; const bytes = readFileSync(f); seen.set(f, digest(bytes));
        if (/\.(js|mjs)$/.test(f)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(f), m[1]));
    }
    visit(entry); return Object.fromEntries([...seen].map(([f, h]) => [relative(root, f).replaceAll('\\', '/'), h]).sort(([a], [b]) => a < b ? -1 : 1));
}
export function publishPilotReport(state, ledger, projection, summarize, verifyOnly) {
    const records = projection.rows.filter(r => ['completed', 'execution-error'].includes(r.runStatus)).map(r => ledger.result(r.candidateId));
    const report = summarize(state, records, projection), index = state.rows.map(row => ({ candidateId: row.candidate.candidateId,
        parentCandidateId: row.candidate.ancestry.candidateId, runIndex: row.runIndex, geometryAudit: row.geometryAudit,
        prospectiveDevelopmentRole: state.reservation.assignments[row.candidate.candidateId], ...projection.rows.find(r => r.candidateId === row.candidate.candidateId),
        evaluation: records.find(r => r.candidateId === row.candidate.candidateId)?.evaluation ?? null,
        executionError: records.find(r => r.candidateId === row.candidate.candidateId)?.executionError ?? null, formalTrainingEligible: false }));
    const files = { 'quality-report.json': json(report), 'candidate-index.jsonl': index.map(json).join('') }, manifest = { physicalContextHash: state.physicalContextHash,
        files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])),
        resultEnvelopes: Object.fromEntries(records.map(r => ['ledger/results/' + r.candidateId + '.json', digest(readFileSync(ledger.file('results/' + r.candidateId + '.json')))])) };
    const h = digest(json(manifest)), reportDirectory = resolve(state.output, 'reports', h);
    if (!verifyOnly) mkdirSync(reportDirectory, { recursive: true });
    for (const [f, content] of Object.entries({ ...files, 'output-manifest.json': json(manifest) })) immutable(resolve(reportDirectory, f), content, verifyOnly);
    const pointer = json({ physicalContextHash: state.physicalContextHash, reportDirectory: 'reports/' + h, manifestSHA256: h }), file = resolve(state.output, 'latest-report.json');
    if (verifyOnly) { if (readFileSync(file, 'utf8') !== pointer) throw Error('pilot-report-pointer-mismatch'); }
    else if (!existsSync(file) || readFileSync(file, 'utf8') !== pointer) { const next = file + '.' + randomUUID() + '.next'; immutable(next, pointer); renameSync(next, file); }
    return { reportDirectory, report };
}
