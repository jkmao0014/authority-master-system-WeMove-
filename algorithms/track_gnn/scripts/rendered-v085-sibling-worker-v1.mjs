import {parentPort,workerData} from 'node:worker_threads';
import {writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
import {dataRuntime,fixedLabel} from './lib/rendered-v085-data-v1.mjs';
import {sha} from './lib/platform-simulation.mjs';
const runtime=await dataRuntime();assert.equal(runtime.environmentHash,workerData.environmentHash);
parentPort.on('message',async job=>{try{const saved=await runtime.simulate(job.static,job.id),label=fixedLabel(saved.record,workerData.protocolHash),
 bytes=gzipSync(JSON.stringify({...saved,label,parentStateId:job.parentStateId,actionId:job.actionId})),file='records/'+job.id+'.json.gz';
 writeFileSync(resolve(workerData.folder,file),bytes,{flag:'wx'});parentPort.postMessage({id:job.id,file,SHA256:sha(bytes),label,frames:saved.record.trace.length,stepSHA256:saved.record.stepSHA256});
}catch(e){parentPort.postMessage({error:e.stack});}});parentPort.postMessage({ready:true});
