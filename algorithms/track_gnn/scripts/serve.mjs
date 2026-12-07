import http from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, extname, join, normalize, resolve, sep } from 'node:path';
import { homedir } from 'node:os';
import { spawn } from 'node:child_process';
import { searchCompletionWeb } from './lib/ideal-completion-web.mjs';
import { searchRankingWeb } from './lib/ideal-ranking-web.mjs';
import { searchDemoWeb } from './lib/p57-demo-search.mjs';
import { searchSelectableWeb } from './lib/p63-selectable-demo-web.mjs';
import { inventoryAutoWeb } from './lib/p88-inventory-auto.mjs';
import { protectedAutoWeb } from './lib/p93-protected-auto-web.mjs';
import { designPhysicalGnn } from './lib/physical-gnn-design.mjs';
import { design2250, deploymentInfo } from './lib/physical-gnn-2250-design.mjs';
import { saveDesignRound, storePaths, checkedModelAssets } from './lib/interactive-design-store.mjs';
import { sha as physicalDesignSha } from './lib/physical-gnn-design.mjs';
import { verifyDesignCandidate } from './lib/interactive-design-job.mjs';
import { createPlatformSimulation } from './lib/platform-simulation.mjs';
import { verifyPlatformDesign, preparePlatformDesignScheme } from './lib/platform-design-job.mjs';
import { platformWebApi } from './lib/platform-web-v14.mjs';
let physicalDesignBusy = false;
let physicalTrialBusy = false;
let rankingWebBusy = false;

let completionWebBusy = false;

const root = resolve(process.cwd());
const port = Number(process.env.PORT || process.argv[2] || 8080);
const mime = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.wasm': 'application/wasm',
    '.glb': 'model/gltf-binary',
    '.gltf': 'model/gltf+json',
    '.css': 'text/css; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon'
};

const bundledPython = join(homedir(), '.cache', 'codex-runtimes', 'codex-primary-runtime', 'dependencies', 'python', 'python.exe');
const gnnPython = process.env.PHASE63_PYTHON || process.env.PHASE625B_PYTHON ||
    (existsSync(bundledPython) ? bundledPython : 'python');

function jsonResponse(response, status, value) {
    response.writeHead(status, {
        'content-type': 'application/json; charset=utf-8',
        'cache-control': 'no-store'
    });
    response.end(JSON.stringify(value));
}

function readJsonBody(request, maximumBytes = 8 * 1024 * 1024) {
    return new Promise((resolveBody, reject) => {
        const chunks = [];
        let total = 0;
        request.on('data', chunk => {
            total += chunk.length;
            if (total > maximumBytes) {
                reject(new Error('请求体超过8 MiB限制'));
                request.destroy();
                return;
            }
            chunks.push(chunk);
        });
        request.on('end', () => {
            try {
                resolveBody(JSON.parse(Buffer.concat(chunks).toString('utf8')));
            } catch (error) {
                reject(new Error(`JSON请求无效: ${error.message}`));
            }
        });
        request.on('error', reject);
    });
}

let frozenGnnWorker = null;
let frozenGnnBuffer = '';
const frozenGnnQueue = [];
let longRouteGnnWorker = null;
let longRouteGnnBuffer = '';
const longRouteGnnQueue = [];
let longRouteGnnV4Worker = null;
let longRouteGnnV4Buffer = '';
const longRouteGnnV4Queue = [];

function rejectFrozenGnnQueue(error) {
    while (frozenGnnQueue.length) {
        const pending = frozenGnnQueue.shift();
        clearTimeout(pending.timeout);
        pending.reject(error);
    }
}

function ensureFrozenGnnWorker() {
    if (frozenGnnWorker && !frozenGnnWorker.killed) return frozenGnnWorker;
    const shortTorchPath = 'C:\\pt312';
    const pythonPath = [shortTorchPath, process.env.PYTHONPATH].filter(Boolean).join(';');
    const child = spawn(gnnPython, ['ml/predict_free_duration_candidates.py', '--server'], {
        cwd: root,
        env: { ...process.env, PYTHONPATH: pythonPath },
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe']
    });
    frozenGnnWorker = child;
    frozenGnnBuffer = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', chunk => { stderr = `${stderr}${chunk}`.slice(-8000); });
    child.stdout.on('data', chunk => {
        frozenGnnBuffer += chunk;
        for (;;) {
            const newline = frozenGnnBuffer.indexOf('\n');
            if (newline < 0) break;
            const line = frozenGnnBuffer.slice(0, newline);
            frozenGnnBuffer = frozenGnnBuffer.slice(newline + 1);
            const pending = frozenGnnQueue.shift();
            if (!pending) continue;
            clearTimeout(pending.timeout);
            try {
                const result = JSON.parse(line);
                if (result.__error__) pending.reject(new Error(result.__error__));
                else pending.resolve(result);
            } catch (error) {
                pending.reject(new Error(`冻结GNN返回内容无效: ${error.message}`));
            }
        }
    });
    child.on('error', error => {
        if (frozenGnnWorker === child) frozenGnnWorker = null;
        rejectFrozenGnnQueue(error);
    });
    child.on('close', code => {
        if (frozenGnnWorker === child) frozenGnnWorker = null;
        rejectFrozenGnnQueue(new Error(stderr.trim() || `冻结GNN常驻进程退出码${code}`));
    });
    return child;
}

function runFrozenGnn(payload) {
    return new Promise((resolvePrediction, reject) => {
        const child = ensureFrozenGnnWorker();
        const timeout = setTimeout(() => {
            child.kill();
            rejectFrozenGnnQueue(new Error('冻结GNN推理超过60秒，已终止并重置常驻进程'));
        }, 60000);
        frozenGnnQueue.push({ resolve: resolvePrediction, reject, timeout });
        child.stdin.write(`${JSON.stringify(payload)}\n`);
    });
}

function rejectLongRouteGnnQueue(error) {
    while (longRouteGnnQueue.length) {
        const pending = longRouteGnnQueue.shift();
        clearTimeout(pending.timeout);
        pending.reject(error);
    }
}

function ensureLongRouteGnnWorker() {
    if (longRouteGnnWorker && !longRouteGnnWorker.killed) return longRouteGnnWorker;
    const pythonPath = ['C:\\pt312', process.env.PYTHONPATH].filter(Boolean).join(';');
    const child = spawn(gnnPython, ['ml/predict_long_route_search_v3.py', '--server'], {
        cwd: root,
        env: { ...process.env, PYTHONPATH: pythonPath },
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe']
    });
    longRouteGnnWorker = child;
    longRouteGnnBuffer = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', chunk => { stderr = `${stderr}${chunk}`.slice(-8000); });
    child.stdout.on('data', chunk => {
        longRouteGnnBuffer += chunk;
        for (;;) {
            const newline = longRouteGnnBuffer.indexOf('\n');
            if (newline < 0) break;
            const line = longRouteGnnBuffer.slice(0, newline);
            longRouteGnnBuffer = longRouteGnnBuffer.slice(newline + 1);
            const pending = longRouteGnnQueue.shift();
            if (!pending) continue;
            clearTimeout(pending.timeout);
            try {
                const result = JSON.parse(line);
                if (result.__error__) pending.reject(new Error(result.__error__));
                else pending.resolve(result);
            } catch (error) {
                pending.reject(new Error(`冻结长路线GNN返回内容无效: ${error.message}`));
            }
        }
    });
    child.on('error', error => {
        if (longRouteGnnWorker === child) longRouteGnnWorker = null;
        rejectLongRouteGnnQueue(error);
    });
    child.on('close', code => {
        if (longRouteGnnWorker === child) longRouteGnnWorker = null;
        rejectLongRouteGnnQueue(new Error(stderr.trim() || `冻结长路线GNN进程退出码${code}`));
    });
    return child;
}

function runLongRouteGnn(payload) {
    return new Promise((resolvePrediction, reject) => {
        const child = ensureLongRouteGnnWorker();
        const timeout = setTimeout(() => {
            child.kill();
            rejectLongRouteGnnQueue(new Error('冻结长路线GNN推理超过60秒'));
        }, 60000);
        longRouteGnnQueue.push({ resolve: resolvePrediction, reject, timeout });
        child.stdin.write(`${JSON.stringify(payload)}\n`);
    });
}

function rejectLongRouteGnnV4Queue(error) {
    while (longRouteGnnV4Queue.length) {
        const pending = longRouteGnnV4Queue.shift();
        clearTimeout(pending.timeout);
        pending.reject(error);
    }
}

function ensureLongRouteGnnV4Worker() {
    if (longRouteGnnV4Worker && !longRouteGnnV4Worker.killed) return longRouteGnnV4Worker;
    const pythonPath = ['C:\\pt312', process.env.PYTHONPATH].filter(Boolean).join(';');
    const child = spawn(gnnPython, ['ml/predict_long_route_search_v4.py', '--server'], {
        cwd: root, env: { ...process.env, PYTHONPATH: pythonPath }, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']
    });
    longRouteGnnV4Worker = child;
    longRouteGnnV4Buffer = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', chunk => { stderr = `${stderr}${chunk}`.slice(-8000); });
    child.stdout.on('data', chunk => {
        longRouteGnnV4Buffer += chunk;
        for (;;) {
            const newline = longRouteGnnV4Buffer.indexOf('\n');
            if (newline < 0) break;
            const line = longRouteGnnV4Buffer.slice(0, newline);
            longRouteGnnV4Buffer = longRouteGnnV4Buffer.slice(newline + 1);
            const pending = longRouteGnnV4Queue.shift();
            if (!pending) continue;
            clearTimeout(pending.timeout);
            try {
                const result = JSON.parse(line);
                if (result.__error__) pending.reject(new Error(result.__error__));
                else pending.resolve(result);
            } catch (error) { pending.reject(new Error(`冻结长路线GNN v4返回内容无效: ${error.message}`)); }
        }
    });
    child.on('error', error => { if (longRouteGnnV4Worker === child) longRouteGnnV4Worker = null; rejectLongRouteGnnV4Queue(error); });
    child.on('close', code => { if (longRouteGnnV4Worker === child) longRouteGnnV4Worker = null; rejectLongRouteGnnV4Queue(new Error(stderr.trim() || `冻结长路线GNN v4进程退出码${code}`)); });
    return child;
}

function runLongRouteGnnV4(payload) {
    return new Promise((resolvePrediction, reject) => {
        const child = ensureLongRouteGnnV4Worker();
        const timeout = setTimeout(() => { child.kill(); rejectLongRouteGnnV4Queue(new Error('冻结长路线GNN v4推理超过60秒')); }, 60000);
        longRouteGnnV4Queue.push({ resolve: resolvePrediction, reject, timeout });
        child.stdin.write(`${JSON.stringify(payload)}\n`);
    });
}

const server = http.createServer(async (request, response) => {
    const rawPath = decodeURIComponent((request.url || '/').split('?')[0]);
    const currentUrl=new URL(request.url,'http://127.0.0.1');
    if((rawPath==='/PhysicalGnn2250Design.html'||rawPath==='/GnnTrainingData.html')&&!currentUrl.searchParams.has('legacy')){
        response.writeHead(302,{location:rawPath==='/GnnTrainingData.html'?'/PlatformGnnDesign.html#dataset':'/PlatformGnnDesign.html','cache-control':'no-store'});response.end();return;
    }
    if(await platformWebApi(request,response,currentUrl,{jsonResponse,readJsonBody}))return;
    if(rawPath==='/PhysicalGnnDesign.html'&&!new URL(request.url,'http://127.0.0.1').searchParams.has('legacy')){
        response.writeHead(302,{location:'/PhysicalGnn2250Design.html','cache-control':'no-store'});response.end();return;
    }
    if(rawPath==='/api/physical-gnn-2250/model'&&request.method==='GET'){
        try{jsonResponse(response,200,deploymentInfo(root));}catch(error){jsonResponse(response,400,{error:error.message});}return;
    }
    if(rawPath==='/api/platform-physics/environment'&&request.method==='GET'){
        try{const runtime=await createPlatformSimulation({root});jsonResponse(response,200,{version:runtime.environment.version,environmentHash:runtime.environmentHash,environment:runtime.environment});}
        catch(error){jsonResponse(response,400,{error:error.message});}return;
    }
    if(rawPath==='/api/platform-physics/verify'||rawPath==='/api/platform-physics/scheme'){
        if(request.method!=='POST'){jsonResponse(response,405,{error:'请从当前路线发起平台仿真或导出'});return;}
        const origin=request.headers.origin;
        if(!String(request.headers['content-type']||'').startsWith('application/json')||origin&&origin!==`http://${request.headers.host}`){jsonResponse(response,403,{error:'仅接受同源JSON请求'});return;}
        const simulate=rawPath.endsWith('/verify');
        if(simulate&&physicalTrialBusy){jsonResponse(response,409,{error:'已有物理验证正在运行，请稍后重试'});return;}
        const abort=new AbortController();response.on('close',()=>{if(!response.writableEnded)abort.abort();});
        if(simulate)physicalTrialBusy=true;
        try{const body=await readJsonBody(request,4096),value=await (simulate?verifyPlatformDesign:preparePlatformDesignScheme)(body,{root,signal:abort.signal});if(!response.destroyed)jsonResponse(response,200,value);}
        catch(error){if(!response.destroyed)jsonResponse(response,400,{error:error.message||String(error)});}
        finally{if(simulate)physicalTrialBusy=false;}return;
    }
    if(rawPath==='/api/physical-gnn/benchmark'&&request.method==='GET'){
        try{
            const index=resolve(root,'output/interactive-design-physics/benchmark-v1/latest.json');
            if(!existsSync(index)){jsonResponse(response,200,{found:false});return;}
            const ref=JSON.parse(await readFile(index,'utf8'));
            if(!/^output\/interactive-design-physics\/benchmark-v1\/[a-f0-9]{16}$/.test(ref.directory))throw Error('实验报告目录非法');
            const bytes=await readFile(resolve(root,ref.directory,'report.json'));
            if(physicalDesignSha(bytes)!==ref.reportSHA256){
                const checkpoint=JSON.parse(await readFile(resolve(root,ref.directory,'checkpoint.json'),'utf8'));
                if(checkpoint.remaining>0){jsonResponse(response,200,{found:false,inProgress:true,processed:checkpoint.completedCandidateIds.length,planned:checkpoint.planned});return;}
                throw Error('实验报告正在发布或哈希不一致，请稍后刷新');
            }
            jsonResponse(response,200,{found:true,report:JSON.parse(bytes),reportSHA256:ref.reportSHA256});
        }catch(error){jsonResponse(response,400,{error:error.message});}return;
    }
    if(rawPath==='/api/physical-gnn/round'&&request.method==='GET'){
        try{
            const id=new URL(request.url,'http://127.0.0.1').searchParams.get('searchId'),file=storePaths(root,id).round;
            const snapshot=JSON.parse(await readFile(file,'utf8'));
            if(snapshot.modelConfigSHA256!==checkedModelAssets(root))throw Error('历史设计的模型或资产上下文不匹配');
            jsonResponse(response,200,snapshot.result);
        }catch(error){jsonResponse(response,400,{error:error.message});}return;
    }
    if (rawPath === '/api/physical-gnn/verify') {
        if(request.method !== 'POST'){jsonResponse(response,405,{error:'请在设计页面验证当前路线'});return;}
        if(physicalTrialBusy){jsonResponse(response,409,{error:'已有真实物理验证正在运行，请稍后重试'});return;}
        const origin=request.headers.origin;
        if(!String(request.headers['content-type']||'').startsWith('application/json')||origin&&origin!==`http://${request.headers.host}`){jsonResponse(response,403,{error:'仅接受同源JSON请求'});return;}
        const abort=new AbortController();response.on('close',()=>{if(!response.writableEnded)abort.abort();});physicalTrialBusy=true;
        try{const body=await readJsonBody(request,4096),result=await verifyDesignCandidate(body,{root,signal:abort.signal});if(!response.destroyed)jsonResponse(response,200,result);}
        catch(error){if(!response.destroyed)jsonResponse(response,400,{error:error.message||String(error)});}
        finally{physicalTrialBusy=false;}return;
    }
    if (rawPath === '/api/physical-gnn/design' || rawPath === '/api/physical-gnn-2250/design') {
        if (request.method !== 'POST') { jsonResponse(response, 405, {error:'请使用库存设计页面发起搜索'}); return; }
        if (physicalDesignBusy) { jsonResponse(response, 409, {error:'已有物理GNN设计正在运行，请稍后重试'}); return; }
        const origin = request.headers.origin;
        if (!String(request.headers['content-type'] || '').startsWith('application/json') ||
            origin && origin !== `http://${request.headers.host}`) {
            jsonResponse(response, 403, {error:'仅接受本地同源JSON设计请求'}); return;
        }
        const abort = new AbortController();
        response.on('close', () => { if (!response.writableEnded) abort.abort(); });
        physicalDesignBusy = true;
        try {
            const body = await readJsonBody(request, 16384);
            const current=rawPath==='/api/physical-gnn-2250/design';
            const result = await (current?design2250:designPhysicalGnn)(body, {root, python:current?(process.env.PHYSICAL_GNN_2250_PYTHON||resolve(root,'.venv-p98/Scripts/python.exe')):gnnPython, signal:abort.signal,onPrepared:snapshot=>saveDesignRound(root,snapshot)});
            if (!response.destroyed) jsonResponse(response, 200, result);
        } catch (error) { if (!response.destroyed) jsonResponse(response, 400, {error:error.message || String(error)}); }
        finally { physicalDesignBusy = false; }
        return;
    }
    if (rawPath === '/api/p93-auto/search' && request.method === 'POST') {
        const abort = new AbortController();
        response.on('close', () => { if (!response.writableEnded) abort.abort(); });
        try { const body = await readJsonBody(request, 32768); const payload = await protectedAutoWeb(body, abort.signal); if (!response.destroyed) jsonResponse(response, 200, payload); }
        catch (error) { if (!response.destroyed) jsonResponse(response, 400, {error:error.message}); }
        return;
    }
    if (rawPath === '/api/p88-auto/search' && request.method === 'POST') {
        const abort = new AbortController();
        response.on('close', () => { if (!response.writableEnded) abort.abort(); });
        try { const body = await readJsonBody(request, 32768); const payload = await inventoryAutoWeb(body, abort.signal); if (!response.destroyed) jsonResponse(response, 200, payload); }
        catch (error) { if (!response.destroyed) jsonResponse(response, 400, {error:error.message}); }
        return;
    }
    if (rawPath === '/api/p63-demo/search' && request.method === 'POST') {
        const abort = new AbortController();
        response.on('close', () => { if (!response.writableEnded) abort.abort(); });
        try { const body = await readJsonBody(request, 32768); const payload = await searchSelectableWeb(root, body, abort.signal); if (!response.destroyed) jsonResponse(response, 200, payload); }
        catch (error) { if (!response.destroyed) jsonResponse(response, 400, {error:error.message}); }
        return;
    }
    if (rawPath === '/api/p57-demo/search' && request.method === 'POST') {
        const abort = new AbortController();
        response.on('close', () => { if (!response.writableEnded) abort.abort(); });
        try { const body = await readJsonBody(request, 32768); const payload = await searchDemoWeb(root, body, abort.signal); if (!response.destroyed) jsonResponse(response, 200, payload); }
        catch (error) { if (!response.destroyed) jsonResponse(response, 400, {error:error.message}); }
        return;
    }
    if (rawPath === '/api/ideal-ranking/search' && request.method === 'POST') {
        if (rankingWebBusy) { jsonResponse(response, 409, {error:'排序搜索正在运行'}); return; }
        rankingWebBusy=true;const abort=new AbortController();response.on('close',()=>{if(!response.writableEnded)abort.abort();});
        try { const body=await readJsonBody(request,32768);const payload=await searchRankingWeb(root,body,abort.signal);if(!response.destroyed)jsonResponse(response,200,payload); }
        catch(error){if(!response.destroyed)jsonResponse(response,400,{error:error.message});}
        finally{rankingWebBusy=false;}return;
    }
    if (rawPath === '/api/ideal-completion/search' && request.method === 'POST') {
        response.setHeader('Content-Type', 'application/json; charset=utf-8');
        if (completionWebBusy) { response.writeHead(409); response.end(JSON.stringify({ error: '完成性GNN正在搜索，请稍后重试' })); return; }
        completionWebBusy = true;
        const abort = new AbortController();
        response.on('close', () => { if (!response.writableEnded) abort.abort(); });
        try {
            const body = await readJsonBody(request, 32768);
            const payload = await searchCompletionWeb(root, body, abort.signal);
            if (!response.destroyed) response.end(JSON.stringify(payload));
        } catch (error) {
            if (!response.destroyed) { response.writeHead(400); response.end(JSON.stringify({ error: error.message })); }
        } finally { completionWebBusy = false; }
        return;
    }
    if (rawPath === '/api/phase638c/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 256 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.8-C-ideal-motion-ui-v1') throw new Error('6.3.8-C理想设计版本不正确');
            if (payload?.searchVersion !== '6.3.8-B-ideal-motion-search-v1') throw new Error('理想搜索版本不正确');
            if (payload?.objectiveVersion !== 'ideal-motion-v1') throw new Error('理想目标版本不正确');
            if (!/^ideal638c-\d+-[0-9a-f]{8}$/.test(String(payload.searchId || ''))) throw new Error('searchId格式不正确');
            if (payload?.dataQualification?.formalTrainingEligible !== false) throw new Error('理想交互结果不能升级为正式训练数据');
            if (payload?.physicsIsolation?.gnnUsedForRanking !== false || payload?.physicsIsolation?.rapierUsedForRanking !== false || payload?.physicsIsolation?.historicalLabelsModified !== false) {
                throw new Error('理想交互结果必须保持GNN和物理标签隔离');
            }
            const allowed = new Set([...Array.from({ length: 10 }, (_, index) => `${index + 2}.glb`), '11.glb', 'MK.glb']);
            for (const candidate of payload?.result?.completeCandidates || []) {
                if ((candidate.functionalSequence || []).some(node => !allowed.has(node.modelName))) throw new Error('理想候选包含未授权型号');
                if (candidate.formalTrainingEligible !== false) throw new Error('理想候选不能升级为正式训练数据');
                if (candidate.geometryStatus !== 'geometry-verified') throw new Error('理想候选必须通过几何门禁');
                if (candidate.idealMotion?.objectiveVersion !== 'ideal-motion-v1') throw new Error('候选缺少理想运动记录');
                if (!Number.isFinite(Number(candidate.idealMotion?.centerlineLengthCells)) || !Number.isFinite(Number(candidate.idealMotion?.idealMotionTimeSeconds))) throw new Error('候选理想长度或时间无效');
            }
            const outputDir = resolve(root, 'output', 'interactive', 'phase638c');
            const outputPath = resolve(outputDir, `${payload.searchId}.json`);
            if (!outputPath.startsWith(`${outputDir}${sep}`)) throw new Error('理想交互输出路径非法');
            await mkdir(outputDir, { recursive: true });
            const serialized = `${JSON.stringify(payload)}\n`;
            await writeFile(outputPath, serialized, 'utf8');
            await writeFile(resolve(outputDir, 'latest.json'), serialized, 'utf8');
            jsonResponse(response, 200, { saved: true, searchId: payload.searchId, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) { jsonResponse(response, 400, { error: error.message || String(error) }); }
        return;
    }
    if (rawPath === '/api/phase638c/latest' && request.method === 'GET') {
        try {
            const latestPath = resolve(root, 'output', 'interactive', 'phase638c', 'latest.json');
            if (!existsSync(latestPath)) { jsonResponse(response, 200, { found: false, status: 'not-run' }); return; }
            jsonResponse(response, 200, JSON.parse(await readFile(latestPath, 'utf8')));
        } catch (error) { jsonResponse(response, 500, { error: `6.3.8-C最近理想设计读取失败：${error.message || error}` }); }
        return;
    }
    if (rawPath === '/api/phase637a/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 256 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.7-A-full-model-static-geometry-v1') throw new Error('6.3.7-A交互设计版本不正确');
            if (!/^fd637a-\d+-[0-9a-f]{8}$/.test(String(payload.searchId || ''))) throw new Error('searchId格式不正确');
            if (payload?.dataQualification?.formalTrainingEligible !== false || payload?.testV4UsedForTuning !== false) throw new Error('全型号交互结果必须保持开发数据隔离');
            const allowed = new Set([...Array.from({ length: 11 }, (_, index) => `${index + 2}.glb`), 'MK.glb']);
            const candidates = payload?.result?.completeCandidates || [];
            for (const candidate of candidates) {
                if ((candidate.functionalSequence || []).some(node => !allowed.has(node.modelName))) throw new Error('全型号交互结果包含未授权或支撑型号');
                if (candidate.formalTrainingEligible !== false) throw new Error('交互候选不能升级为正式训练数据');
                if (!['geometry-verified', 'geometry-invalid', 'pending-evidence'].includes(candidate.geometryStatus)) throw new Error('geometryStatus不合法');
                if (!['not-run', 'completed', 'centerline-unavailable'].includes(candidate.idealPathStatus)) throw new Error('idealPathStatus不合法');
                if (!candidate.centerline || !Number.isFinite(Number(candidate.centerline.totalLengthCells))) throw new Error('候选缺少中心线记录');
                if (!['historical-gnn-v4-supported', 'unsupported-model-vocabulary'].includes(candidate.gnnStatus?.code)) throw new Error('候选缺少GNN词表隔离状态');
                if (candidate.gnnStatus.code === 'unsupported-model-vocabulary' && candidate.gnnPrediction != null) throw new Error('词表外候选不得保存伪造GNN预测');
            }
            const outputDir = resolve(root, 'output', 'interactive', 'phase637a');
            const outputPath = resolve(outputDir, `${payload.searchId}.json`);
            if (!outputPath.startsWith(`${outputDir}${sep}`)) throw new Error('交互输出路径非法');
            await mkdir(outputDir, { recursive: true });
            const serialized = `${JSON.stringify(payload)}\n`;
            await writeFile(outputPath, serialized, 'utf8');
            await writeFile(resolve(outputDir, 'latest.json'), serialized, 'utf8');
            jsonResponse(response, 200, { saved: true, searchId: payload.searchId, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) { jsonResponse(response, 400, { error: error.message || String(error) }); }
        return;
    }
    if (rawPath === '/api/phase637a/latest' && request.method === 'GET') {
        try {
            const latestPath = resolve(root, 'output', 'interactive', 'phase637a', 'latest.json');
            if (!existsSync(latestPath)) { jsonResponse(response, 200, { found: false, status: 'not-run' }); return; }
            jsonResponse(response, 200, JSON.parse(await readFile(latestPath, 'utf8')));
        } catch (error) { jsonResponse(response, 500, { error: `6.3.7-A最近设计读取失败：${error.message || error}` }); }
        return;
    }
    if (rawPath === '/api/phase636b/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 256 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.6-B-geometry-physics-decoupled-v1') throw new Error('6.3.6-B交互设计版本不正确');
            if (!/^fd636b-\d+-[0-9a-f]{8}$/.test(String(payload.searchId || ''))) throw new Error('searchId格式不正确');
            if (payload?.dataQualification?.formalTrainingEligible !== false || payload?.testV4UsedForTuning !== false) throw new Error('交互结果必须保持开发数据隔离');
            const candidates = payload?.result?.completeCandidates || [];
            for (const candidate of candidates) {
                if ((candidate.functionalSequence || []).some(node => !['2.glb', '5.glb', '6.glb', 'MK.glb'].includes(node.modelName))) throw new Error('交互结果包含未授权型号');
                if (candidate.formalTrainingEligible !== false) throw new Error('交互候选不能升级为正式训练数据');
                if (!['geometry-verified', 'geometry-invalid', 'pending-evidence'].includes(candidate.geometryStatus)) throw new Error('geometryStatus不合法');
                if (!['not-run', 'completed', 'centerline-unavailable'].includes(candidate.idealPathStatus)) throw new Error('idealPathStatus不合法');
                if (!candidate.centerline || !Number.isFinite(Number(candidate.centerline.totalLengthCells))) throw new Error('候选缺少真实中心线记录');
            }
            const outputDir = resolve(root, 'output', 'interactive', 'phase636b');
            const outputPath = resolve(outputDir, `${payload.searchId}.json`);
            if (!outputPath.startsWith(`${outputDir}${sep}`)) throw new Error('交互输出路径非法');
            await mkdir(outputDir, { recursive: true });
            const serialized = `${JSON.stringify(payload)}\n`;
            await writeFile(outputPath, serialized, 'utf8');
            await writeFile(resolve(outputDir, 'latest.json'), serialized, 'utf8');
            jsonResponse(response, 200, { saved: true, searchId: payload.searchId, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) { jsonResponse(response, 400, { error: error.message || String(error) }); }
        return;
    }
    if (rawPath === '/api/phase636b/latest' && request.method === 'GET') {
        try {
            const latestPath = resolve(root, 'output', 'interactive', 'phase636b', 'latest.json');
            if (!existsSync(latestPath)) { jsonResponse(response, 200, { found: false, status: 'not-run' }); return; }
            jsonResponse(response, 200, JSON.parse(await readFile(latestPath, 'utf8')));
        } catch (error) { jsonResponse(response, 500, { error: `6.3.6-B最近设计读取失败：${error.message || error}` }); }
        return;
    }
    if (rawPath === '/api/phase636a/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 256 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.6-A-interactive-design-v3') throw new Error('交互设计版本不正确');
            if (!/^fd636a-\d+-[0-9a-f]{8}$/.test(String(payload.searchId || ''))) throw new Error('searchId格式不正确');
            if (payload?.dataQualification?.formalTrainingEligible !== false || payload?.testV4UsedForTuning !== false) throw new Error('交互结果必须保持开发数据隔离');
            const candidates = payload?.result?.topCandidates || [];
            for (const candidate of candidates) {
                if ((candidate.functionalSequence || []).some(node => !['2.glb', '5.glb', '6.glb', 'MK.glb'].includes(node.modelName))) throw new Error('交互结果包含未授权型号');
                if (candidate.formalTrainingEligible !== false) throw new Error('交互候选不能升级为正式训练数据');
            }
            const outputDir = resolve(root, 'output', 'interactive', 'phase636a');
            const outputPath = resolve(outputDir, `${payload.searchId}.json`);
            if (!outputPath.startsWith(`${outputDir}${sep}`)) throw new Error('交互输出路径非法');
            await mkdir(outputDir, { recursive: true });
            const serialized = `${JSON.stringify(payload)}\n`;
            await writeFile(outputPath, serialized, 'utf8');
            await writeFile(resolve(outputDir, 'latest.json'), serialized, 'utf8');
            jsonResponse(response, 200, { saved: true, searchId: payload.searchId, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) { jsonResponse(response, 400, { error: error.message || String(error) }); }
        return;
    }
    if (rawPath === '/api/phase636a/latest' && request.method === 'GET') {
        try {
            const latestPath = resolve(root, 'output', 'interactive', 'phase636a', 'latest.json');
            if (!existsSync(latestPath)) { jsonResponse(response, 200, { found: false, status: 'not-run' }); return; }
            jsonResponse(response, 200, JSON.parse(await readFile(latestPath, 'utf8')));
        } catch (error) { jsonResponse(response, 500, { error: `最近设计读取失败：${error.message || error}` }); }
        return;
    }
    if (rawPath === '/api/phase632/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 64 * 1024 * 1024);
            const payload = body?.payload;
            if (!['6.3.2-gnn-guided-beam-v1', '6.3.2-B-top3-rapier-v1'].includes(payload?.version) || payload?.rootSeed !== 20260912) {
                throw new Error('只允许保存阶段6.3.2固定根种子20260912的实验结果');
            }
            const outputRoot = resolve(root, 'output');
            const outputPath = resolve(root, String(body.output || 'output/playwright/phase632-gnn-beam-20260912.json'));
            if (outputPath !== outputRoot && !outputPath.startsWith(`${outputRoot}${sep}`)) throw new Error('阶段6.3.2输出必须位于项目output目录');
            await mkdir(dirname(outputPath), { recursive: true });
            await writeFile(outputPath, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
            jsonResponse(response, 200, { saved: true, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) {
            jsonResponse(response, 400, { error: error.message || String(error) });
        }
        return;
    }
    if (rawPath === '/api/phase633a/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 256 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.3-A-v1' || payload?.rootSeed !== 20260913 || payload?.candidates?.length !== 1200) {
                throw new Error('只允许保存阶段6.3.3-A固定种子20260913的1200候选检查点');
            }
            const outputRoot = resolve(root, 'output');
            const outputPath = resolve(root, String(body.output || 'output/playwright/phase633a-long-route-20260913.json'));
            if (outputPath !== outputRoot && !outputPath.startsWith(`${outputRoot}${sep}`)) throw new Error('阶段6.3.3-A输出必须位于项目output目录');
            await mkdir(dirname(outputPath), { recursive: true });
            await writeFile(outputPath, `${JSON.stringify(payload)}\n`, 'utf8');
            jsonResponse(response, 200, { saved: true, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) {
            jsonResponse(response, 400, { error: error.message || String(error) });
        }
        return;
    }
    if (rawPath === '/api/phase635a/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 512 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.5-A-v1' || payload?.rootSeed !== 20260921 || payload?.candidates?.length !== 900) {
                throw new Error('只允许保存阶段6.3.5-A固定种子20260921的900候选检查点');
            }
            const outputRoot = resolve(root, 'output');
            const outputPath = resolve(root, String(body.output || 'output/playwright/phase635a-long-route-v4-pilot-20260921.json'));
            if (outputPath !== outputRoot && !outputPath.startsWith(`${outputRoot}${sep}`)) throw new Error('阶段6.3.5-A输出必须位于项目output目录');
            await mkdir(dirname(outputPath), { recursive: true });
            await writeFile(outputPath, `${JSON.stringify(payload)}\n`, 'utf8');
            jsonResponse(response, 200, { saved: true, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) {
            jsonResponse(response, 400, { error: error.message || String(error) });
        }
        return;
    }
    if (rawPath === '/api/phase634/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 512 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.4-search-eval-v1' || payload?.rootSeed !== 20260920 || payload?.tasks?.length !== 36) {
                throw new Error('只允许保存阶段6.3.4固定种子20260920的36任务结果');
            }
            const outputRoot = resolve(root, 'output');
            const outputPath = resolve(root, String(body.output || 'output/playwright/phase634-search-eval-v1.json'));
            if (outputPath !== outputRoot && !outputPath.startsWith(`${outputRoot}${sep}`)) throw new Error('阶段6.3.4输出必须位于项目output目录');
            await mkdir(dirname(outputPath), { recursive: true });
            await writeFile(outputPath, `${JSON.stringify(payload)}\n`, 'utf8');
            jsonResponse(response, 200, { saved: true, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) {
            jsonResponse(response, 400, { error: error.message || String(error) });
        }
        return;
    }
    if (rawPath === '/api/phase635d/save' && request.method === 'POST') {
        try {
            const body = await readJsonBody(request, 768 * 1024 * 1024);
            const payload = body?.payload;
            if (payload?.version !== '6.3.5-D-search-eval-v1' || payload?.rootSeed !== 20260925 || payload?.tasks?.length !== 12) {
                throw new Error('只允许保存阶段6.3.5-D固定种子20260925的12任务结果');
            }
            const outputRoot = resolve(root, 'output');
            const outputPath = resolve(root, String(body.output || 'output/playwright/phase635d-design-eval-v1-20260925-corrected.json'));
            if (outputPath !== outputRoot && !outputPath.startsWith(`${outputRoot}${sep}`)) throw new Error('阶段6.3.5-D输出必须位于项目output目录');
            await mkdir(dirname(outputPath), { recursive: true });
            await writeFile(outputPath, `${JSON.stringify(payload)}\n`, 'utf8');
            jsonResponse(response, 200, { saved: true, output: outputPath.slice(root.length + 1), bytes: statSync(outputPath).size });
        } catch (error) { jsonResponse(response, 400, { error: error.message || String(error) }); }
        return;
    }
    if (rawPath === '/api/gnn/free-duration/status' && request.method === 'GET') {
        jsonResponse(response, 200, {
            available: gnnPython === 'python' || existsSync(gnnPython),
            version: '6.3.1-web-gnn-inference-v1',
            model: 'C5-focal-capture/seed-20260910',
            inferenceOnly: true
        });
        return;
    }
    if (rawPath === '/api/gnn/free-duration/score' && request.method === 'POST') {
        try {
            const payload = await readJsonBody(request);
            const result = await runFrozenGnn(payload);
            jsonResponse(response, 200, result);
        } catch (error) {
            jsonResponse(response, 400, { error: error.message || String(error) });
        }
        return;
    }
    if (rawPath === '/api/gnn/long-route-v3/score' && request.method === 'POST') {
        try {
            const payload = await readJsonBody(request, 32 * 1024 * 1024);
            jsonResponse(response, 200, await runLongRouteGnn(payload));
        } catch (error) {
            jsonResponse(response, 400, { error: error.message || String(error) });
        }
        return;
    }
    if (rawPath === '/api/gnn/long-route-v4/score' && request.method === 'POST') {
        try {
            const payload = await readJsonBody(request, 32 * 1024 * 1024);
            jsonResponse(response, 200, await runLongRouteGnnV4(payload));
        } catch (error) { jsonResponse(response, 400, { error: error.message || String(error) }); }
        return;
    }
    const relative = rawPath === '/' ? 'StandardBuild.html' : rawPath.replace(/^\/+/, '');
    const candidate = normalize(join(root, relative));
    if (!candidate.startsWith(root) || !existsSync(candidate)) {
        response.writeHead(404, { 'content-type': 'text/plain; charset=utf-8' });
        response.end('Not found');
        return;
    }
    let filePath = candidate;
    if (statSync(filePath).isDirectory()) filePath = join(filePath, 'index.html');
    response.writeHead(200, {
        'content-type': mime[extname(filePath).toLowerCase()] || 'application/octet-stream',
        'cache-control': 'no-cache'
    });
    createReadStream(filePath).pipe(response);
});

server.listen(port, '127.0.0.1', () => {
    console.log(`http://127.0.0.1:${port}/StandardBuild.html`);
});
