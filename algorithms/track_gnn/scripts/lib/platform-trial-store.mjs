import { readFileSync, writeFileSync, mkdirSync, existsSync, linkSync, unlinkSync } from 'node:fs';
import { resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { sha, stable } from './platform-simulation.mjs';
export function trialFiles(root, context) {
    if (!/^[a-f0-9]{64}$/.test(context)) throw Error('平台仿真上下文无效');
    const directory = resolve(root, 'output/platform-simulation/v1/records', context);
    return { directory, file: resolve(directory, 'record.json'), manifest: resolve(directory, 'record-manifest.json') };
}
export function loadPlatformTrial(root, context, environmentHash) {
    const p = trialFiles(root, context);
    if (!existsSync(p.file) && !existsSync(p.manifest)) return null;
    if (!existsSync(p.file) || !existsSync(p.manifest)) throw Error('平台仿真记录未完整保存，不能当作物理失败');
    const bytes = readFileSync(p.file), manifest = JSON.parse(readFileSync(p.manifest)), record = JSON.parse(bytes);
    if (manifest.recordSHA256 !== sha(bytes) || record.physicalContextHash !== context || record.environmentHash !== environmentHash
        || record.runStatus !== 'completed' || record.trainingEligible !== false) throw Error('平台仿真记录身份或内容不一致');
    return { record, recordSHA256: manifest.recordSHA256, file: p.file };
}
export function savePlatformTrial(root, record) {
    const p = trialFiles(root, record.physicalContextHash), existing = loadPlatformTrial(root, record.physicalContextHash, record.environmentHash);
    if (existing) { if (stable(existing.record) !== stable(record)) throw Error('已有平台仿真记录不能覆盖'); return existing; }
    mkdirSync(p.directory, { recursive: true });
    const bytes = JSON.stringify(record) + '\n', temporary = resolve(p.directory, 'raw-' + randomUUID() + '.tmp');
    writeFileSync(temporary, bytes, { flag: 'wx' });
    try { linkSync(temporary, p.file); } catch(e) { if(e.code!=='EEXIST'||readFileSync(p.file,'utf8')!==bytes)throw e; }
    finally { unlinkSync(temporary); }
    const manifestBytes=JSON.stringify({ version: 'platform-trial-manifest@1', physicalContextHash: record.physicalContextHash,
        environmentHash: record.environmentHash, candidateId: record.candidateId, recordSHA256: sha(bytes), trainingEligible: false }) + '\n';
    try { writeFileSync(p.manifest,manifestBytes,{flag:'wx'}); }
    catch(e){if(e.code!=='EEXIST'||readFileSync(p.manifest,'utf8')!==manifestBytes)throw e;}
    return { record, recordSHA256: sha(bytes), file: p.file };
}
