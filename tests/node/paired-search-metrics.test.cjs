const test=require('node:test'),assert=require('node:assert/strict'),path=require('node:path'),{pathToFileURL}=require('node:url');
const load=()=>import(pathToFileURL(path.resolve(__dirname,'../../scripts/lib/paired-search-metrics.mjs')));
test('small default-clock gains with overlapping clock intervals are not robust wins',async()=>{
    const {comparePair}=await load();
    assert.equal(comparePair({bestTime_s:1.3458,interval:{lower_s:1.3,upper_s:1.38}},
        {bestTime_s:1.3542,interval:{lower_s:1.308,upper_s:1.371}}).outcome,'intervals-not-separated');
    assert.equal(comparePair({bestTime_s:1.575,interval:{lower_s:1.566,upper_s:1.58}},
        {bestTime_s:1.904,interval:{lower_s:1.858,upper_s:1.921}}).outcome,'new-robustly-longer');
});
test('operational success and qualified-long count use all candidates, not only the time winner',async()=>{
    const {measureArm,comparePair}=await load();
    const jobs=[{status:'checked',qualification:{passed:true,runs:[{time_s:2},{time_s:2.01},{time_s:2}]},label:{successfulEffectiveMotionTime_s:2}},
        {status:'checked',qualification:{passed:true,runs:[{time_s:1},{time_s:1},{time_s:1}]},label:{successfulEffectiveMotionTime_s:1}}];
    const row=measureArm({candidates:[{key:'a',bodies:9,jobId:0},{key:'b',bodies:13,jobId:1}]},jobs);
    assert.equal(row.bestBodies,9);assert.equal(row.maximumQualifiedBodies,13);assert.equal(row.qualifiedLongCandidates,1);
    assert.equal(comparePair({interval:null},row).outcome,'new-only-qualified');
});
