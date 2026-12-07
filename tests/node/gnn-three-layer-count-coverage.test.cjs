const test=require('node:test');
const assert=require('node:assert/strict');

test('high-GNN-score short tracks cannot consume positions reserved for other physical counts',async()=>{
    const {retainByBlockCount}=await import('../../algorithms/track_gnn/scripts/lib/rendered-physical-count-portfolio-v1.mjs');
    const short=Array.from({length:12},(_,i)=>({id:'short-'+i,blocks:10}));
    const long=[13,14,15,16].map(n=>({id:'long-'+n,blocks:n}));
    const chosen=retainByBlockCount([...short,...long],6,row=>row.blocks,
        {baseline:short.slice(0,2),preferred:[13,14,15,16]});
    assert.deepEqual(chosen.map(row=>row.blocks),[10,10,13,14,15,16]);
});

test('a missing block count yields its space to another candidate within the same budget',async()=>{
    const {retainByBlockCount}=await import('../../algorithms/track_gnn/scripts/lib/rendered-physical-count-portfolio-v1.mjs');
    const ranked=[{id:'A',blocks:12},{id:'B',blocks:12},{id:'C',blocks:14},{id:'D',blocks:15}];
    const chosen=retainByBlockCount(ranked,3,row=>row.blocks,
        {baseline:ranked.slice(0,1),preferred:[13,14,15,16]});
    assert.deepEqual(chosen.map(row=>row.id),['A','C','D']);
    assert.deepEqual(retainByBlockCount(ranked,0,row=>row.blocks),[]);
});