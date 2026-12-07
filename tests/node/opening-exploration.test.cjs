const test=require('node:test'),assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs');
const {pathToFileURL}=require('node:url'),root=path.resolve(__dirname,'../..'),load=p=>import(pathToFileURL(path.join(root,p)));
const node=(key,count,priority)=>({key,priority,openingGroup:key.split('-')[0],state:{visits:Array.from({length:count},(_,i)=>({id:String(i)}))}});
test('all first-action alternatives survive irrespective of their GNN rank',async()=>{
    const {openingExplorationFrontier}=await load('scripts/lib/opening-exploration-frontier.mjs');
    const policy=openingExplorationFrontier(4,123),nodes=Array.from({length:54},(_,i)=>node('g-'+i,2,54-i));
    const kept=policy.retain(nodes);assert.equal(kept.length,54);assert(kept.some(row=>row.key==='g-10'));
    assert.equal(policy.retain(Array.from({length:54},(_,i)=>node('g-'+i,3,54-i))).length,4);
});
test('seeded opening probes preserve pending work and use later GNN priorities',async()=>{
    const {openingExplorationFrontier}=await load('scripts/lib/opening-exploration-frontier.mjs');
    const a=openingExplorationFrontier(4,123),b=openingExplorationFrontier(4,123);
    const nodes=[node('A-1',2,.1),node('B-1',2,99),node('later',6,9)];a.beginOpeningProbe();b.beginOpeningProbe();
    const aa=structuredClone(nodes),bb=structuredClone(nodes);assert.equal(a.take(aa).key,b.take(bb).key);
    assert.equal(aa.length,2);assert.equal(a.take(aa).key,'later');
});
test('untrained opening scores cannot change the seeded opening selection',async()=>{
    const {openingExplorationFrontier}=await load('scripts/lib/opening-exploration-frontier.mjs');
    const rows=[node('A-1',2,.01),node('A-2',2,.02),node('B-1',2,.99),node('B-2',2,.98)];
    for(const seed of [1,2,3,20261110]){
        const a=openingExplorationFrontier(4,seed),b=openingExplorationFrontier(4,seed);
        const reversed=rows.map(row=>({...row,priority:1-row.priority}));
        assert.equal(a.take(a.retain(rows)).key,b.take(b.retain(reversed)).key);
    }
});
test('native root enumeration retains the two missed valid body/channel configurations',async()=>{
    const {installBoundedPlanningCache}=await load('scripts/lib/bounded-planning-cache.mjs');installBoundedPlanningCache();
    const {openingRootContext}=await load('scripts/lib/single-layer-opening-search-v2.mjs');
    const report=JSON.parse(fs.readFileSync(path.join(root,'output/known-long-route-trace/v1/report.json')));
    const context=openingRootContext(report.input),ids=new Set(context.roots.map(row=>row.modeId));
    assert(context.roots.length>4);for(const target of report.targets)assert(ids.has(target.originalModeIds[0]));
    assert.equal(context.rootAudit.usesTrainingLayouts,false);assert.equal(context.rootAudit.usesPhysicalLabels,false);
    assert(context.roots.every(row=>row.state.entities.length===1));
});
