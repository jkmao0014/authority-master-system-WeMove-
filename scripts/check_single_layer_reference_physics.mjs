import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {Worker} from 'node:worker_threads';
const reference=JSON.parse(gunzipSync(readFileSync('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz')));
const prior=JSON.parse(readFileSync('output/single-layer-long/v2-batch/report.json'));
const directory=resolve('output/single-layer-long/v3-coverage/reference-physics');mkdirSync(directory,{recursive:true});
const worker=new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url));
try{
    const response=await new Promise((done,reject)=>{
        worker.once('message',done);worker.once('error',reject);
        worker.postMessage({id:'original-manual-reference',entry:reference.entry,file:resolve(directory,'record.json.gz'),physicsPins:prior.config.physicsPins});
    });
    if(response.error)throw Error(response.error);
    writeFileSync(resolve(directory,'report.json'),JSON.stringify({...response,role:'held-out-reference-only',trainingDataWritten:false},null,2)+'\n');
    console.log(JSON.stringify({label:response.label,qualification:response.qualification}));
}finally{await worker.terminate();}
