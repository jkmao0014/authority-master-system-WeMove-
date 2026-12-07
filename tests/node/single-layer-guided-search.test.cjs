const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');const root=path.resolve(__dirname,'../..'),load=file=>import(pathToFileURL(path.join(root,file)));
test('ground specialization agrees with the original bearing routine on all aligned options at several real prefixes',async()=>{
    const {appendGround}=await load('scripts/lib/single-layer-guided-search.mjs');
    const {surfaceModes,surfaceProposals}=await load('scripts/lib/single-layer-long-sampler.mjs');
    const {appendForwardVariants}=await load('algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs');
    const {createGravityPolicy}=await load('algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs');
    const {installExactQueryCache}=await load('algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs');installExactQueryCache();
    const bank=JSON.parse(fs.readFileSync(path.join(root,'output/single-layer-actions/v1/state-bank.json'))),modes=surfaceModes(),area={cols:12,rows:12},policy=createGravityPolicy();
    let checked=0;
    for(const sample of [bank.states[0],bank.states[2],bank.states[7]])for(const proposal of surfaceProposals(sample.raw,area,modes)){
        const original=appendForwardVariants(sample.raw,proposal,modes,{maximumVariants:1,maximumSupportPops:1})
            .filter(child=>policy.joint(child.state.entities,sample.raw.visits.at(-1),proposal.visit).passed)[0]??null;
        const fast=appendGround(sample.raw,proposal,area,policy);assert.equal(!!fast,!!original);
        if(fast){assert.equal(JSON.stringify(fast.state),JSON.stringify(original.state));assert.equal(JSON.stringify(fast.action),JSON.stringify(original.action));}checked++;
    }
    assert(checked>=30);
});
