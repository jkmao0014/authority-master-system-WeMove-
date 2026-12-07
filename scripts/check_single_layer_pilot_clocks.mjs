import {Worker} from 'node:worker_threads';
import {readFileSync,writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
const report=JSON.parse(readFileSync('output/single-layer-long/v1-pilot/report.json'));
const rows=report.rows.filter(row=>row.label.status==='success');
const worker=new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url));
const results=[];
for(const row of rows){
    const value=JSON.parse(gunzipSync(readFileSync(row.file)));
    const response=await new Promise((resolve,reject)=>{
        worker.once('message',resolve);worker.once('error',reject);
        worker.postMessage({id:row.physicalKey,existingFile:row.file,file:row.file,entry:value.entry});
    });
    if(response.error)throw Error(response.error);
    results.push({...response,kit:row.kit,counts:row.counts});
    console.log(JSON.stringify({kit:row.kit,bodies:row.counts.functionalEntities,qualification:response.qualification}));
    writeFileSync('output/single-layer-long/v1-pilot/clocks.json',JSON.stringify(results,null,2)+'\n');
}
await worker.terminate();
