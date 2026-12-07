import { readFileSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { exportWemoveScheme } from '../../assets/vendor/motion-design/WemoveSchemeExport.js';
import { createObserver, VERSION as OBSERVER_VERSION } from './wemove-ordered-observer.mjs';

export const PLATFORM_SIMULATION_VERSION = 'unified-platform-simulation-v1';
export const BUNDLE_MANIFEST_SHA256 = 'b6d3ed8513542b811fcb1ddee7490855be5d67072ccf7cbd49706c55e6e9fa6a';
export const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
export const sha = b => createHash('sha256').update(b).digest('hex');
export const stable = x => Array.isArray(x) ? '[' + x.map(stable).join(',') + ']' : x && typeof x === 'object'
    ? '{' + Object.keys(x).sort().map(k => JSON.stringify(k) + ':' + stable(x[k])).join(',') + '}' : JSON.stringify(x);
const need = (ok, message) => { if (!ok) throw Error('统一平台仿真：' + message); };
const read = p => JSON.parse(readFileSync(p));
const replace = (s, from, to) => { need(s.split(from).length === 2, '平台观察接口与当前引擎版本不符'); return s.replace(from, to); };
const deepFreeze = value => { if(value&&typeof value==='object'&&!Object.isFrozen(value)){Object.values(value).forEach(deepFreeze);Object.freeze(value);}return value; };

export function validatePlatformProfile(profile) {
    need(profile?.schema_version === 'platform-simulation-profile@1', '参数配置版本无效');
    need(Object.keys(profile).sort().join(',') === 'ball,gravity_mps2,id,qualification,schema_version', '参数配置包含未登记字段');
    need(typeof profile.id === 'string' && /^[a-z0-9-]{1,80}$/.test(profile.id), '参数配置ID无效');
    need(profile.gravity_mps2 === -9.81, '重力固定为−9.81 m/s²');
    const b = profile.ball;
    need(b && Object.keys(b).sort().join(',') === 'friction,initial_speed_mps,radius_m,restitution', '滚珠参数字段无效');
    need(Object.values(b).every(Number.isFinite) && b.radius_m >= .002 && b.radius_m <= .009 && b.initial_speed_mps >= 0 && b.initial_speed_mps <= 1
        && b.friction >= 0 && b.friction <= 1 && b.restitution >= 0 && b.restitution <= 1, '滚珠参数超出平台范围');
    need(profile.qualification === 'development-not-final-training', '本阶段仅生成开发验证记录');
    return structuredClone(profile);
}

function runtimeHashes(root) {
    const found = new Map();
    function visit(file) {
        if (found.has(file)) return;
        const bytes = readFileSync(file); found.set(file, sha(bytes));
        if (/\.(?:mjs|js)$/.test(file)) for (const m of bytes.toString().matchAll(/(?:from\s*|import\s*)['"](\.[^'"]+)['"]/g)) visit(resolve(dirname(file), m[1]));
    }
    visit(resolve(root, 'scripts/lib/platform-simulation.mjs'));
    return Object.fromEntries([...found].map(([p, hash]) => [relative(root, p).replaceAll('\\', '/'), hash]).sort(([a], [b]) => a.localeCompare(b)));
}

export async function createPlatformSimulation({ root = PROJECT_ROOT, profile } = {}) {
    const bundleRoot = resolve(root, 'assets/vendor/wemove-physics/v1');
    const manifestBytes = readFileSync(resolve(bundleRoot, 'manifest.json'));
    need(sha(manifestBytes) === BUNDLE_MANIFEST_SHA256, '固定引擎清单被修改');
    const manifest = JSON.parse(manifestBytes);
    for (const [path, pin] of Object.entries(manifest.files)) {
        const bytes = readFileSync(resolve(bundleRoot, path));
        need(bytes.length === pin.bytes && sha(bytes) === pin.sha256, '固定引擎或网格已改变：' + path);
    }
    profile = deepFreeze(validatePlatformProfile(profile ?? read(resolve(root, 'assets/data/platform-physics/platform-default-v1.json'))));
    const { WTrack, WCode } = createRequire(import.meta.url)(resolve(bundleRoot, 'packages/compiled/core.cjs'));
    const catalog = read(resolve(bundleRoot, 'export-catalog.json'));
    const environment = { version: PLATFORM_SIMULATION_VERSION, bundleManifestSHA256: BUNDLE_MANIFEST_SHA256, profile,
        observerVersion: OBSERVER_VERSION, runtimeSHA256: runtimeHashes(root), release: 'platform-endpoint-based',
        stopPolicy: { goal_tail_s: .65, ground_tail_s: .3, rest_s: .5, safety_budget_s: 45 },
        units: { dynamics: 'm,Z-up', replay: '48mm cells,Y-up' }, qualification: 'development-not-final-training' };
    deepFreeze(environment);deepFreeze(manifest);
    const environmentHash = sha(stable(environment));
    let code = readFileSync(resolve(bundleRoot, 'apps/web/public/vendor/marble-sim.mjs'), 'utf8').replaceAll('\r\n', '\n');
    code = replace(code, "'./rapier.mjs'", JSON.stringify(pathToFileURL(resolve(bundleRoot, 'apps/web/public/vendor/rapier.mjs')).href));
    code = replace(code, 'progress = () => {}) {', 'progress = () => {}, observe = () => {}) {');
    code = replace(code, '    trajectory.push(frame());\n    for (let step',
        '    observe({t:0,p:vector(body.translation()),v:vector(body.linvel()),contacts:[],ground:false});\n    trajectory.push(frame());\n    for (let step');
    code = replace(code, '      const onBlock = currentContacts[0];',
        '      observe({t:elapsed,p:vector(body.translation()),v:vector(body.linvel()),contacts:[...currentContacts],ground:onGround});\n      const onBlock = currentContacts[0];');
    const { simulate } = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
    const cache = new Map();
    function buildScheme(s, { candidateId = 'candidate-' + sha(stable(s)).slice(0, 24) } = {}) {
        need(s && Array.isArray(s.entities) && Array.isArray(s.visits), '候选缺少实体与通道');
        need(typeof candidateId === 'string' && candidateId.length > 0 && candidateId.length <= 100, '候选ID无效');
        for (const e of s.entities) {
            need(manifest.modelSources[e.modelName], '未登记型号：' + e.modelName);
            need(sha(readFileSync(resolve(root, 'assets/models/edited', e.modelName))) === manifest.modelSources[e.modelName], '显示GLB与固定碰撞模型不一致：' + e.modelName);
        }
        const physics = { cellSize: 48, radiusCells: profile.ball.radius_m / .048, initialSpeedCells: profile.ball.initial_speed_mps / .048,
            friction: profile.ball.friction, restitution: profile.ball.restitution };
        const searchId = 'unified-platform-simulation', alias = 'interactive-' + sha(candidateId).slice(0, 24);
        const scheme = exportWemoveScheme({ ...s, searchId, candidateId: alias }, { searchId, physics, assetHashes: manifest.modelSources }, catalog);
        scheme.name = ('平台轨道 ' + candidateId).slice(0, 120);
        scheme.connections = WTrack.check(scheme).connections;
        return WTrack.validate(scheme);
    }
    async function simulateScheme(input, { staticCandidate = null, candidateId = null, saveStepSamples = true } = {}) {
        if (staticCandidate) staticCandidate = structuredClone(staticCandidate);
        const scheme = WTrack.validate(input);
        need(scheme.instances.length <= 100, '平台仿真最多100个实体');
        need(stable(scheme.ball) === stable(profile.ball), '方案球参数与当前统一配置不一致，请使用对应配置运行');
        need(WTrack.simulationReady(scheme).ready, '平台方案未准备好');
        if (staticCandidate) {
            const expected = buildScheme(staticCandidate, { candidateId: candidateId ?? undefined });
            for (const k of ['definitions', 'instances', 'build_order', 'start', 'finish', 'ball'])
                need(stable(expected[k]) === stable(scheme[k]), '路线观察与实际方案不一致：' + k);
        }
        const geometry = WTrack.check(scheme);
        const meshes = scheme.instances.map(i => {
            const d = scheme.definitions[i.definition_ref]; need(d.kind === 'catalog', '当前统一接口仅支持已登记积木网格');
            const m = WTrack.model(d.model_id);
            const meshPath = 'apps/web/public/' + m.mesh_url;
            need(manifest.files[meshPath], '该型号不在固定网格包内');
            let positions = cache.get(m.id);
            if (!positions) {
                const bytes = readFileSync(resolve(bundleRoot, meshPath));
                need(sha(bytes) === m.mesh_sha256, '网格摘要不一致');
                const raw = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4); positions = [];
                for (let j = 0; j < raw.length; j += 6) positions.push(raw[j], raw[j + 1], raw[j + 2]);
                cache.set(m.id, positions);
            }
            return { ...i, positions };
        });
        const observer = staticCandidate ? createObserver(staticCandidate, scheme.ball) : null;
        const samples = [], digest = createHash('sha256'); let length = 0, last = null;
        const simulation = await simulate(scheme, meshes, { start: WTrack.endpoint(scheme, scheme.start), finish: scheme.finish ? WTrack.endpoint(scheme, scheme.finish) : null,
            route: geometry.route, connected: geometry.connected }, () => {}, sample => {
            digest.update(JSON.stringify(sample) + '\n'); observer?.observe(sample);
            if (last) length += Math.hypot(...sample.p.map((v, i) => v - last[i])) / .048;
            last = sample.p;
            if (saveStepSamples) samples.push({ time: sample.t, x: sample.p[0] / .048, y: sample.p[2] / .048, z: -sample.p[1] / .048,
                speed: Math.hypot(...sample.v) / .048, contacts: [...sample.contacts], groundContact: sample.ground });
        });
        need(simulation.gravity_mps2[2] === profile.gravity_mps2 && simulation.time_step_s === 1 / 240, '实际引擎参数不一致');
        need(stable(simulation.ball) === stable(profile.ball), '实际球参数不一致');
        simulation.scheme_hash = WCode.sha256(WCode.canonical(scheme)); simulation.geometry_check = geometry;
        const observation = observer?.summarize(simulation) ?? null;
        const termination = observation?.captureObserved ? 'captured' : observation?.failure?.kind ?? simulation.termination.cause;
        const next = observation?.nextUncompletedVisit;
        const evaluation = observation ? { captured: observation.captureObserved, captureLabel: null, labelMask: false,
            elapsedTime: simulation.elapsed_s, effectiveMotionTime: observation.effectiveTime_s, trajectoryLength: length,
            visits: observation.visits.map(v => ({ ...v, sequenceIndex: v.index })),
            firstUncompletedVisit: next ? { ...next, sequenceIndex: next.index } : null,
            failureSequenceIndex: observation.failure?.index ?? observation.failure?.nextVisit ?? null,
            captureEvidence: observation.capture, lastSample: samples.at(-1) ?? null,
            successfulEffectiveMotionTime: null, developmentOnly: true } : null;
        const sourceHash = staticCandidate ? sha(stable(staticCandidate)) : null;
        const physicalContextHash = sha(stable({ environmentHash, schemeHash: simulation.scheme_hash, candidateId, sourceHash }));
        return { version: PLATFORM_SIMULATION_VERSION, candidateId, physicalContextHash, environmentHash, environment,
            sourceHash, scheme, simulation, observation, stepSHA256: digest.digest('hex'),
            runStatus: 'completed', executionError: null, engine: 'Rapier3D', engineVersion: simulation.engine,
            reservedRole: 'platform-development', physics: { cellSize: 48, radiusCells: profile.ball.radius_m / .048, ...profile },
            trajectory: saveStepSamples ? samples : null, evaluation, termination, trainingEligible: false, formalTrainingEligible: false };
    }
    async function simulateCandidate(s, options = {}) {
        s = structuredClone(s);
        const candidateId = options.candidateId ?? s.candidateId ?? 'candidate-' + sha(stable(s)).slice(0, 24);
        return simulateScheme(buildScheme(s, { candidateId }), { ...options, candidateId, staticCandidate: s });
    }
    function contextForCandidate(s, { candidateId = s.candidateId ?? 'candidate-' + sha(stable(s)).slice(0, 24) } = {}) {
        const scheme = buildScheme(s, { candidateId }), schemeHash = WCode.sha256(WCode.canonical(scheme)), sourceHash = sha(stable(s));
        const physicalContextHash = sha(stable({ environmentHash, schemeHash, candidateId, sourceHash }));
        return { scheme, candidateId, sourceHash, physicalContextHash, environmentHash };
    }
    return { environment, environmentHash, manifest, bundleRoot, profile, buildScheme, contextForCandidate, simulateScheme, simulateCandidate };
}
