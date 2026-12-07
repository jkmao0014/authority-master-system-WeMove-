import assert from 'node:assert/strict';
import {parentPort} from 'node:worker_threads';
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {gzipSync,gunzipSync} from 'node:zlib';
import {clockCheck} from './single-layer-clock-check.mjs';
import {installExactQueryCache} from '../../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {goodQuality} from '../../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
installExactQueryCache();
parentPort.on('message',async job=>{
    try{
        const value=JSON.parse(gunzipSync(readFileSync(job.file)));assert.equal(value.label.status,'failure');
        const runs=[{frequency:3840,status:value.record.observation.status,qualityPassed:goodQuality(value.quality)}];
        for(const frequency of [1920,7680]){
            const file=job.file.replace('.json.gz','-clock-'+frequency+'.json.gz');
            let probe;
            if(existsSync(file)){
                try{probe=JSON.parse(gunzipSync(readFileSync(file)));}
                catch(error){if(!['Z_DATA_ERROR','Z_BUF_ERROR'].includes(error.code)&&!(error instanceof SyntaxError))throw error;}
            }
            const reused=!!probe;if(!probe)probe=await clockCheck(value.entry,frequency);
            assert(probe.productionParity.passed);assert.equal(probe.productionParity.originalSHA256,value.productionParity.originalSHA256);
            if(!reused)writeFileSync(file,gzipSync(JSON.stringify(probe)));
            runs.push({frequency,status:probe.record.observation.status,qualityPassed:goodQuality(probe.quality)});
        }
        runs.sort((a,b)=>a.frequency-b.frequency);
        parentPort.postMessage({id:job.id,failureQualification:{passed:runs.every(run=>run.status==='failure'&&run.qualityPassed),runs,
            meaning:'All three solver clocks observed failure of this complete sampled plan with numerical quality checks passed. This is not an infeasibility label for the chosen first action.'}});
    }catch(error){parentPort.postMessage({id:job.id,error:error.stack});}
});
