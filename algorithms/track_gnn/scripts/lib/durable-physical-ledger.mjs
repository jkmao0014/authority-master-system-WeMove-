import { mkdirSync, readFileSync, existsSync, readdirSync, openSync, writeFileSync, fsyncSync, closeSync, linkSync, unlinkSync, renameSync } from 'node:fs';
import { resolve } from 'node:path';
import { randomUUID, createHash } from 'node:crypto';

const json = v => JSON.stringify(v) + '\n', sha = bytes => createHash('sha256').update(bytes).digest('hex');
function finite(v) { if (typeof v === 'number' && !Number.isFinite(v)) throw Error('ledger-nonfinite'); if (v && typeof v === 'object') Object.values(v).forEach(finite); }
// Append-only results are authoritative. Checkpoints are disposable projections.
// A persisted attempt with no intact result is NEVER automatically re-executed.
export class DurablePhysicalLedger {
    constructor({ directory, contextHash, candidateIds, validateRecord, purpose, fault = () => {}, verifyOnly = false }) {
        if (!/^[a-f0-9]{64}$/.test(contextHash) || !Array.isArray(candidateIds) || !candidateIds.length || new Set(candidateIds).size !== candidateIds.length
            || candidateIds.some(id => !/^[a-zA-Z0-9][a-zA-Z0-9-]{0,100}$/.test(id)) || typeof validateRecord !== 'function' || typeof fault !== 'function'
            || !purpose || typeof verifyOnly !== 'boolean') throw Error('ledger-invalid-options');
        this.directory = resolve(directory); this.contextHash = contextHash; this.candidateIds = [...candidateIds]; this.validateRecord = validateRecord; this.fault = fault; this.verifyOnly = verifyOnly;
        if (!verifyOnly) for (const part of ['', 'claims', 'results', 'staging', 'views']) mkdirSync(resolve(this.directory, part), { recursive: true });
        this.plan = { version: 'append-only-physical-ledger-p27-v1', contextHash, candidateIds, purpose, formalTrainingEligible: false };
        this.immutable('plan.json', json(this.plan));
    }
    file(path) { return resolve(this.directory, path); }
    read(path) { return JSON.parse(readFileSync(this.file(path))); }
    immutable(path, content) {
        const target = this.file(path);
        if (existsSync(target)) { if (readFileSync(target, 'utf8') !== content) throw Error('ledger-immutable-context-mismatch: ' + path); return; }
        if (this.verifyOnly) throw Error('ledger-missing-file');
        this.publish(target, content, 'metadata');
    }
    writeSynced(file, content) { const fd = openSync(file, 'wx'); try { writeFileSync(fd, content); fsyncSync(fd); } finally { closeSync(fd); } }
    publish(target, content, category) {
        if (this.verifyOnly) throw Error('ledger-read-only');
        const stage = this.file('staging/' + category + '-' + randomUUID() + '.stage'); this.writeSynced(stage, content);
        if (category === 'record') this.fault('record-staged');
        try { linkSync(stage, target); } catch (error) {
            if (error.code !== 'EEXIST' || readFileSync(target, 'utf8') !== content) throw error;
        }
        if (category === 'record') this.fault('record-published');
        // Only remove our own staging link after the immutable destination exists.
        unlinkSync(stage);
    }
    checkId(id) { if (!this.candidateIds.includes(id)) throw Error('ledger-unknown-candidate'); }
    claim(id) {
        this.checkId(id); if (this.verifyOnly) throw Error('ledger-read-only');
        if (existsSync(this.file('results/' + id + '.json'))) { this.result(id); return { status: 'already-recorded' }; }
        if (existsSync(this.file('claims/' + id + '.json'))) return { status: 'unresolved-attempt', claim: this.read('claims/' + id + '.json') };
        const claim = { candidateId: id, contextHash: this.contextHash, nonce: randomUUID() };
        try { this.publish(this.file('claims/' + id + '.json'), json(claim), 'claim'); }
        catch (e) { if (e.code !== 'EEXIST') throw e; return { status: 'unresolved-attempt', claim: this.read('claims/' + id + '.json') }; }
        this.fault('claim-published'); return { status: 'claimed', claim };
    }
    checkEnvelope(envelope) {
        this.checkId(envelope.candidateId); const id = envelope.candidateId, { envelopeSHA256, ...body } = envelope;
        if (sha(json(body)) !== envelopeSHA256 || envelope.contextHash !== this.contextHash || sha(json(envelope.record)) !== envelope.recordSHA256) throw Error('ledger-result-hash-or-context-mismatch');
        const claim = this.read('claims/' + id + '.json');
        if (claim.contextHash !== this.contextHash || claim.candidateId !== id || claim.nonce !== envelope.claimNonce) throw Error('ledger-claim-context-mismatch');
        const r = envelope.record; finite(r);
        if (r.candidateId !== id || r.physicalContextHash !== this.contextHash || !['completed', 'execution-error'].includes(r.runStatus)) throw Error('ledger-record-identity-mismatch');
        this.validateRecord(r, id); return r;
    }
    result(id) { this.checkId(id); return this.checkEnvelope(this.read('results/' + id + '.json')); }
    commit(id, record, claim) {
        this.checkId(id); if (this.verifyOnly) throw Error('ledger-read-only'); finite(record);
        const body = { candidateId: id, contextHash: this.contextHash, claimNonce: claim.nonce, recordSHA256: sha(json(record)), record };
        const envelope = { ...body, envelopeSHA256: sha(json(body)) }; this.checkEnvelope(envelope);
        const file = this.file('results/' + id + '.json');
        if (existsSync(file)) { if (readFileSync(file, 'utf8') !== json(envelope)) throw Error('ledger-result-overwrite-refused'); return this.projection(); }
        this.publish(file, json(envelope), 'record'); return this.projection();
    }
    recover() {
        for (const f of readdirSync(this.file('results'))) {
            if (!this.candidateIds.some(id => id + '.json' === f)) throw Error('ledger-unexpected-result'); this.result(f.slice(0, -5));
        }
        for (const f of readdirSync(this.file('claims'))) {
            const id = f.slice(0, -5); this.checkId(id); const claim = this.read('claims/' + f);
            if (f !== id + '.json' || claim.contextHash !== this.contextHash || claim.candidateId !== id || !claim.nonce) throw Error('ledger-invalid-claim');
        }
        const recovered = [];
        for (const f of readdirSync(this.file('staging')).filter(f => /^record-[a-f0-9-]+\.stage$/.test(f))) {
            let envelope; try { envelope = this.read('staging/' + f); } catch { throw Error('ledger-partial-record-requires-manual-audit'); }
            this.checkEnvelope(envelope); const target = this.file('results/' + envelope.candidateId + '.json'), content = readFileSync(this.file('staging/' + f), 'utf8');
            if (existsSync(target)) { if (readFileSync(target, 'utf8') !== content) throw Error('ledger-conflicting-staged-result'); }
            else { if (this.verifyOnly) throw Error('ledger-recovery-required'); linkSync(this.file('staging/' + f), target); recovered.push(envelope.candidateId); }
            if (!this.verifyOnly) unlinkSync(this.file('staging/' + f));
        }
        return { recovered, projection: this.projection() };
    }
    projection() {
        const rows = this.candidateIds.map(id => {
            if (existsSync(this.file('results/' + id + '.json'))) { const r = this.result(id); return { candidateId: id, runStatus: r.runStatus,
                captureLabel: r.evaluation?.captureLabel ?? null, labelMask: r.evaluation?.labelMask ?? false, recordSHA256: sha(json(r)) }; }
            if (existsSync(this.file('claims/' + id + '.json'))) return { candidateId: id, runStatus: 'interrupted-unresolved', captureLabel: null, labelMask: false };
            return { candidateId: id, runStatus: 'not-run', captureLabel: null, labelMask: false };
        });
        const view = { contextHash: this.contextHash, rows, counts: rows.reduce((m, r) => (m[r.runStatus] = (m[r.runStatus] ?? 0) + 1, m), {}), formalTrainingEligible: false };
        const content = json(view), h = sha(content), viewName = 'views/' + h + '.json';
        this.immutable(viewName, content);
        const pointer = json({ contextHash: this.contextHash, view: viewName, SHA256: h }), pointerFile = this.file('checkpoint.json');
        if (existsSync(pointerFile)) {
            const old = this.read('checkpoint.json');
            if (old.contextHash !== this.contextHash || !/^views\/[a-f0-9]{64}\.json$/.test(old.view) || sha(readFileSync(this.file(old.view))) !== old.SHA256) throw Error('ledger-checkpoint-corrupt');
            if (readFileSync(pointerFile, 'utf8') === pointer) return view;
        }
        if (this.verifyOnly) throw Error('ledger-projection-rebuild-required');
        const stage = this.file('staging/checkpoint-' + randomUUID() + '.stage'); this.writeSynced(stage, pointer); this.fault('checkpoint-staged');
        renameSync(stage, pointerFile); this.fault('checkpoint-published'); return view;
    }
}
