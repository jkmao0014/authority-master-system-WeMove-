const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {gunzipSync}=require('node:zlib');
const root=path.resolve(__dirname,'../..');
test('clock wrapper at production frequency exactly reproduces the frozen native trace, parameters, gates and quality',async()=>{
    const report=JSON.parse(fs.readFileSync(path.join(root,'output/single-layer-long/v1-pilot/report.json')));
    const row=report.rows.find(row=>row.label.status==='success');
    const original=JSON.parse(gunzipSync(fs.readFileSync(row.file)));
    const {clockCheck}=await import(pathToFileURL(path.join(root,'scripts/lib/single-layer-clock-check.mjs')));
    const checked=await clockCheck(original.entry,3840);
    assert(checked.passed);
    // The frozen artifact is JSON: compare the same serialization, including JSON's -0 -> 0 normalization.
    for(const key of ['trace','solverTrace','simulation','parameters','observation'])assert.equal(JSON.stringify(checked.record[key]),JSON.stringify(original.record[key]),key);
    assert.deepEqual(checked.quality,original.quality);
    assert.equal(checked.productionParity.originalSHA256,original.productionParity.originalSHA256);
});
test('three-clock admission rejects a failed route even if its other two times agree',async()=>{
    const results=JSON.parse(fs.readFileSync(path.join(root,'output/single-layer-long/v1-pilot/clocks.json')));
    const {qualifyClocks}=await import(pathToFileURL(path.join(root,'scripts/lib/single-layer-clock-check.mjs')));
    const original=JSON.parse(gunzipSync(fs.readFileSync(results[0].file)));
    const probes=[1920,7680].map(hz=>JSON.parse(gunzipSync(fs.readFileSync(results[0].file.replace('.json.gz','-clock-'+hz+'.json.gz')))));
    assert(qualifyClocks(original,probes).passed);
    const broken=structuredClone(probes);broken[0].passed=false;
    assert.equal(qualifyClocks(original,broken).passed,false);
});
