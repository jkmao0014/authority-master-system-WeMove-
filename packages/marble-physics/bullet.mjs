import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync,readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';

const script = fileURLToPath(new URL('./bullet_worker.py',import.meta.url));
const venv = fileURLToPath(new URL(process.platform==='win32' ? '../../.venv/Scripts/python.exe' :
    '../../.venv/bin/python',import.meta.url));
export const revision = createHash('sha256')
    .update(readFileSync(script)).update(readFileSync(new URL('./basin-witness.json',import.meta.url))).digest('hex');
export const PHYSICS_PROFILE = Object.freeze({id:'bullet-mesh-v1',time_step_s:1/3840,solver_frequency_hz:3840});
export async function runBullet(scheme,meshes,endpoints,options={}) {
    const python = process.env.WEMOVE_BULLET_PYTHON || (existsSync(venv) ? venv : 'python');
    const input = JSON.stringify({scheme,meshes,endpoints,options});
    return new Promise((resolve,reject) => {
        const child = spawn(python,['-X','utf8',script],{windowsHide:true,stdio:['pipe','pipe','pipe']});
        const buffers = [];
        let size = 0, errors = '';
        const timer = setTimeout(() => abort(new Error('Bullet 仿真超时')),100000);
        function abort(error) {
            clearTimeout(timer);
            child.kill();
            reject(error);
        }
        child.on('error',abort);
        child.stdin.on('error',abort);
        child.stderr.setEncoding('utf8');
        child.stderr.on('data',chunk => { errors = (errors + chunk).slice(-1200); });
        child.stdout.on('data',chunk => {
            size += chunk.length;
            if (size > 64 * 1024 * 1024) abort(new Error('Bullet 轨迹超出大小限制'));
            else buffers.push(chunk);
        });
        child.on('close',code => {
            clearTimeout(timer);
            try {
                if (code !== 0) throw Error('Bullet 工作进程退出。' + errors);
                const result = JSON.parse(Buffer.concat(buffers).toString('utf8'));
                if (!result.ok) throw Error(result.error);
                resolve(result);
            } catch (error) { reject(error); }
        });
        child.stdin.end(input,'utf8');
    });
}
export async function simulate(scheme,meshes,endpoints,progress=()=>{},observe,options={}) {
    const {simulation,observations} = await runBullet(scheme,meshes,endpoints,{...options,observe:Boolean(observe)});
    if (observe) for (const frame of observations) observe(frame);
    progress(1);
    return simulation;
}
