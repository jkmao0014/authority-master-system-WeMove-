const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');const root=path.resolve(__dirname,'../..');
const load=()=>import(pathToFileURL(path.join(root,'scripts/lib/single-layer-action-rollouts.mjs')));
test('new completions preserve the entire chosen prefix/action and canonical state-action encoding',async()=>{
    const {prefixState,canonicalState,actionRecord,createActionRollouts,fixedPrefix}=await load();
    const {installExactQueryCache}=await import(pathToFileURL(path.join(root,'algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs')));installExactQueryCache();
    const baseline=JSON.parse(fs.readFileSync(path.join(root,'output/gnn-all-actions/v1/report.json')));
    const report=JSON.parse(fs.readFileSync(path.join(root,'output/single-layer-long/v3-batch/report.json')));
    const row=report.rows.find(row=>row.qualification?.passed),plan=row.entry.static.plan;
    const sampler=createActionRollouts(baseline.kits[row.kit-1].input),state=prefixState(plan,4,sampler.inventory);
    const witness=plan.visits[4],body=plan.entities.find(e=>e.id===witness.id);
    const proposal=sampler.proposals(state).find(p=>p.entity.model===body.model&&JSON.stringify(p.entity.r)===JSON.stringify(body.r)
        &&JSON.stringify(p.entity.center_mm)===JSON.stringify(body.center_mm)&&p.visit.input===witness.input&&p.visit.output===witness.output);
    assert(proposal);const child=sampler.append(state,proposal);assert(child);
    const decision=actionRecord(state,child.state);assert.equal(decision.state.visits.length,4);assert.equal(decision.action.visit.entityId,decision.action.newEntities[0].id);
    const frozen=JSON.stringify(canonicalState(child.state));
    const result=sampler.longCompletion(child.state,{seed:20261119,desiredBodies:10,maximumAttempts:64});
    assert(result.candidate);fixedPrefix(result.candidate.plan,child.state);
    assert.equal(JSON.stringify(canonicalState(child.state)),frozen);
    const repeat=sampler.longCompletion(child.state,{seed:20261119,desiredBodies:10,maximumAttempts:64});assert.equal(repeat.physicalKey,result.physicalKey);
});
test('a zero search budget returns unknown rather than an infeasible action label',async()=>{
    const {prefixState,createActionRollouts}=await load();
    const baseline=JSON.parse(fs.readFileSync(path.join(root,'output/gnn-all-actions/v1/report.json')));
    const report=JSON.parse(fs.readFileSync(path.join(root,'output/single-layer-long/v3-batch/report.json'))),row=report.rows.find(row=>row.qualification?.passed);
    const sampler=createActionRollouts(baseline.kits[row.kit-1].input),state=prefixState(row.entry.static.plan,4,sampler.inventory);
    const result=sampler.longCompletion(state,{seed:7,maximumAttempts:0});
    assert.equal(result.candidate,null);assert.equal(result.reason,'bounded-search-no-completion-witness');assert.equal(result.captureLabel,undefined);
});
