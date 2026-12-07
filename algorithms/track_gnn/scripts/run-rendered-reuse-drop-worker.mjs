import {parentPort} from 'node:worker_threads';
import {measureReuseDrop} from './lib/rendered-reuse-drop-observer-v1.mjs';

parentPort.on('message', async entry => {
    try {
        parentPort.postMessage(await measureReuseDrop(entry));
    } catch (error) {
        parentPort.postMessage({label: {status:'execution-error',reason:error.message}});
    }
});
