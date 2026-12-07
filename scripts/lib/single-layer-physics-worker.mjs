import {parentPort} from 'node:worker_threads';
import {readFileSync,writeFileSync} from 'node:fs';
import {gzipSync,gunzipSync} from 'node:zlib';
import {installExactQueryCache} from '../../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {simulatePose3dCandidate} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {clockCheck,qualifyClocks} from './single-layer-clock-check.mjs';
installExactQueryCache();
parentPort.on('message',async job=>{
    try {
        const begin=Date.now();
        const value=job.existingFile?JSON.parse(gunzipSync(readFileSync(job.existingFile))):await simulatePose3dCandidate(job.entry);
        if(!job.existingFile)writeFileSync(job.file,gzipSync(JSON.stringify({...value,entry:job.entry,physicsPins:job.physicsPins})));
        const probes=[];
        if(value.label.status==='success')for(const frequency of [1920,7680]){
            const probe=await clockCheck(job.entry,frequency);
            writeFileSync(job.file.replace('.json.gz','-clock-'+frequency+'.json.gz'),gzipSync(JSON.stringify(probe)));
            probes.push(probe);
        }
        const qualification=probes.length?qualifyClocks(value,probes):null;
        parentPort.postMessage({id:job.id,file:job.file,label:value.label,quality:value.quality,
            productionParity:value.productionParity,qualification,wall_ms:Date.now()-begin});
    } catch(error){parentPort.postMessage({id:job.id,error:error.stack});}
});
