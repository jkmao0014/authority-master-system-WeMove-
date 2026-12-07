import { spawn } from 'node:child_process';
import { loadPlatformTrial } from './platform-trial-store.mjs';
import { loadDesignTrial } from './interactive-design-store.mjs';
import { createPlatformSimulation } from './platform-simulation.mjs';
function validatePayload(payload) {
    if (!payload || Object.keys(payload).sort().join(',') !== 'candidateId,searchId') throw Error('平台验证只接受searchId和candidateId，参数从统一配置读取');
    if (!/^[a-f0-9]{8}-[a-f0-9-]{27}$/.test(payload.searchId) || !/^interactive-[a-f0-9]{24}$/.test(payload.candidateId)) throw Error('平台验证的搜索或候选ID无效');
}
export async function preparePlatformDesignScheme(payload, { root } = {}) {
    validatePayload(payload);
    const t = loadDesignTrial(root, payload.searchId, payload.candidateId), runtime = await createPlatformSimulation({ root });
    const context = runtime.contextForCandidate(t.entry.row.static, { candidateId: payload.candidateId });
    return { version: 'platform-design-scheme@1', searchId: payload.searchId, candidateId: payload.candidateId,
        environmentHash: runtime.environmentHash, profile: runtime.profile, scheme: context.scheme };
}
export async function verifyPlatformDesign(payload, { root, signal } = {}) {
    validatePayload(payload);
    if (signal?.aborted) throw Error('平台仿真已取消；不生成失败标签');
    return new Promise((accept, reject) => {
        const child = spawn(process.execPath, ['scripts/run-platform-design-trial.mjs', payload.searchId, payload.candidateId], { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
        let output = '', errors = '', settled = false;
        const finish = error => {
            if (settled) return; settled = true; clearTimeout(timer); signal?.removeEventListener('abort', abort);
            if (error) { child.kill(); reject(error); return; }
            try {
                const r = JSON.parse(output);
                if (r.searchId !== payload.searchId || r.candidateId !== payload.candidateId) throw Error('平台验证身份不一致');
                const saved = loadPlatformTrial(root, r.physicalContextHash, r.environmentHash);
                if (!saved || saved.recordSHA256 !== r.recordSHA256) throw Error('平台验证记录不完整');
                accept({ version: 'platform-design-response@1', searchId: r.searchId, candidateId: r.candidateId,
                    physicalContextHash: r.physicalContextHash, environmentHash: r.environmentHash, recordSHA256: saved.recordSHA256,
                    reused: r.reused, record: saved.record, formalTrainingEligible: false });
            } catch (e) { reject(e); }
        };
        const abort = () => finish(Error('平台仿真已中断；不生成失败标签'));
        const timer = setTimeout(() => finish(Error('平台仿真超过180秒墙钟限制；不生成失败标签')), 180000);
        signal?.addEventListener('abort', abort, { once: true }); if (signal?.aborted) abort();
        child.stdout.on('data', b => { output += b; if (output.length > 10000) finish(Error('平台工作进程输出超限')); });
        child.stderr.on('data', b => { errors = (errors + b).slice(-4000); });
        child.on('error', finish); child.on('close', code => finish(code ? Error('平台仿真执行失败：' + errors) : null));
    });
}
