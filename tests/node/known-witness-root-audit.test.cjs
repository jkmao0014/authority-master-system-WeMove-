const test=require('node:test'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),path=require('node:path');
const load=()=>import(pathToFileURL(path.resolve(__dirname,'../../scripts/lib/known-witness-root-audit.mjs')));
function input(){return {task:{releasePosition_mm:[0,0,48],releaseNormal:[0,-1,0]},
    entities:[{id:'source',model:'12',center_mm:[0,12.8,24],rotation:[[1,0,0],[0,1,0],[0,0,1]]}],
    visits:[{entityId:'source',input:{portId:'y-',position_mm:[0,-11.2,48],normal:[0,-1,0]},
        output:{portId:'y+',position_mm:[0,36.8,48],normal:[0,1,0]}}]};}
test('native IDs and a global yaw do not create a false omitted-root diagnosis',async()=>{
    const {rootFingerprint}=await load(),a=input(),b=structuredClone(a),rot=p=>[-p[1],p[0],p[2]];
    b.task.releasePosition_mm=rot(b.task.releasePosition_mm);b.task.releaseNormal=rot(b.task.releaseNormal);
    b.entities[0].id='different-id';b.entities[0].center_mm=rot(b.entities[0].center_mm);
    b.entities[0].rotation=[[0,-1,0],[1,0,0],[0,0,1]];b.visits[0].entityId='different-id';
    for(const port of [b.visits[0].input,b.visits[0].output]){port.position_mm=rot(port.position_mm);port.normal=rot(port.normal);}
    assert.equal(rootFingerprint(a),rootFingerprint(b));
});
test('two channels in the same block are distinguished with the body pose fixed',async()=>{
    const {rootFingerprint,auditRootCoverage}=await load(),a=input(),b=input();
    b.visits[0].output={portId:'x+',position_mm:[24,12.8,48],normal:[1,0,0]};
    assert.notEqual(rootFingerprint(a),rootFingerprint(b));
    assert.deepEqual(auditRootCoverage([{input:a}],[b])[0].matchingRootIndices,[]);
});
test('suffix bodies and outcomes are not part of the initial-root comparison',async()=>{
    const {rootFingerprint,prefixInput}=await load(),a=input(),b=input();
    b.entities.push({id:'later',model:'7',center_mm:[48,12.8,24],rotation:[[1,0,0],[0,1,0],[0,0,1]]});
    b.visits.push({entityId:'later',input:{position_mm:[24,12.8,48],normal:[-1,0,0]},output:null});
    b.futureTime_s=999;const before=JSON.stringify(b);
    assert.equal(rootFingerprint(a),rootFingerprint(b));assert.equal(prefixInput(b,1).entities.length,1);
    assert.equal(JSON.stringify(b),before);
});
