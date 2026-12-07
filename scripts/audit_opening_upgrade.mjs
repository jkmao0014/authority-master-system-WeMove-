import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync,gzipSync} from 'node:zlib';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {fixedPrefix,canonicalState,actionRecord} from './lib/single-layer-action-rollouts.mjs';
import {actionTargets,comparisonPairs,completionOutcome} from './lib/action-comparison-labels.mjs';
import {qualifyClocks} from './lib/single-layer-clock-check.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {staticRoute,curriculum} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
const read=file=>JSON.parse(readFileSync(file)),unpack=file=>JSON.parse(gunzipSync(readFileSync(file)));
const rows=file=>gunzipSync(readFileSync(file)).toString('utf8').trim().split('\n').filter(Boolean).map(JSON.parse);
const searchFile=resolve('output/opening-search-v2/v1/report.json'),dataFile=resolve('output/opening-actions/v1/report.json');
const search=read(searchFile),data=read(dataFile),diagnosis=read('output/known-long-route-trace/v1/report.json');
assert(search.completed&&data.completed);
function pins(entries){for(const [file,expected] of Object.entries(entries))assert.equal(sha(readFileSync(file)),expected,'Changed source: '+file);}
pins({...search.protocol.sourcePins,...search.protocol.physicsPins,...data.config.sourcePins,...data.config.physicsPins});
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),search.protocol.runtimePin);
assert.equal(search.protocol.runtimePin,data.config.runtimePin);assert.equal(search.protocol.model,data.config.model);
assert.equal(sha(readFileSync(resolve(search.protocol.model,'review-manifest.json'))),search.protocol.modelManifestPin);
const manifest=read(resolve(search.protocol.model,'review-manifest.json'));
pins(Object.fromEntries(Object.entries(manifest.files).map(([file,pin])=>[resolve(search.protocol.model,file),pin])));
const regressions=[];
for(const test of search.cases){
    assert(test.diagnostics.fromEmptyScene&&!test.diagnostics.teacherSeedsUsed&&!test.diagnostics.trainingExamplesUsedForPlanning);
    assert.equal(test.diagnostics.expanded,256);assert.equal(test.candidates.length,6);
    const evidence=unpack(resolve('output/opening-search-v2/v1','evidence-'+test.seed+'.json.gz'));
    assert.equal(evidence.length,test.diagnostics.rootCount);
    assert.equal(evidence.reduce((sum,root)=>sum+root.counts.expanded,0),256);
    for(const target of diagnosis.targets){
        const root=evidence.find(row=>row.rootModeId===target.originalModeIds[0]);assert(root);
        const event=root.events[0],key=target.steps[0].targetKey;
        assert(event.children.some(child=>child.key===key),'Known valid opening not enumerated');
        assert(event.keptKeys.includes(key),'Known valid opening was still immediately pruned');
        const later=root.events.findIndex(row=>row.stateKey===key);
        const until=later>=0?later:root.events.length;
        for(let i=0;i<until;i++)assert(root.events[i].keptKeys.includes(key),'Opening was later pruned before expansion');
        regressions.push({seed:test.seed,witness:target.physicalKey,rootPresent:true,secondPlacementEnumerated:true,
            notBeamPruned:true,openingStatus:later>=0?'expanded':'pending-at-budget',expandedAt:later>=0?root.events[later].expansion:null});
    }
}
function verifyJob(job,pins){
    const raw=unpack(job.file);assert.equal(job.status,'checked');assert.deepEqual(raw.entry.static,job.entry.static);
    assert.deepEqual(raw.label,job.label);assert(raw.productionParity.passed&&raw.productionParity.exactTraceAndSimulation);
    assert.equal(raw.productionParity.originalSHA256,pins['packages/marble-physics/simulate.mjs']);
    assert.deepEqual(raw.record.parameters.gravity,[0,0,-9.81]);assert.equal(raw.record.parameters.dt,Math.fround(1/3840));
    assert.deepEqual(raw.record.scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
    if(job.label.status==='success'){
        const probes=[1920,7680].map(hz=>unpack(job.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
        for(const probe of probes){assert(probe.productionParity.passed&&probe.productionParity.exactTraceAndSimulation);
            assert.equal(probe.productionParity.originalSHA256,pins['packages/marble-physics/simulate.mjs']);}
        assert.deepEqual(qualifyClocks(raw,probes),job.qualification);
    }
    if(job.failureQualification){
        const probes=[1920,7680].map(hz=>unpack(job.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
        for(const probe of probes){assert(probe.productionParity.passed&&probe.productionParity.exactTraceAndSimulation);
            assert.equal(probe.productionParity.originalSHA256,pins['packages/marble-physics/simulate.mjs']);}
        const runs=[{frequency:3840,status:raw.record.observation.status,qualityPassed:goodQuality(raw.quality)},
            ...probes.map(p=>({frequency:p.frequency,status:p.record.observation.status,qualityPassed:goodQuality(p.quality)}))].sort((a,b)=>a.frequency-b.frequency);
        assert.deepEqual(runs,job.failureQualification.runs);
        assert.equal(job.failureQualification.passed,runs.every(run=>run.status==='failure'&&run.qualityPassed));
    }
}
for(const job of search.jobs)verifyJob(job,search.protocol.physicsPins);
for(const job of data.jobs)verifyJob(job,data.config.physicsPins);
const examples=rows('output/opening-actions/v1/state-action-examples.jsonl.gz');
assert.equal(examples.length,96);assert.equal(data.contexts.length,24);
const protectedBank=read('output/single-layer-actions/v1/state-bank.json');
const forbidden=new Set(protectedBank.protectedPrefixes),forbiddenFamilies=new Set(protectedBank.protectedFamilies);
const allPairs=[];
for(const context of data.contexts){
    assert.equal(context.rawPrefix.entities.length,1);assert.equal(context.rawPrefix.visits.length,1);
    assert(!forbidden.has(context.geometryStateKey));assert.deepEqual(context.state,canonicalState(context.rawPrefix));
    for(const action of context.actions){
        const decision=actionRecord(context.rawPrefix,action.fixedChild);
        assert.deepEqual(decision,action.decision);assert.deepEqual(actionTargets(action,data.jobs),action.targets);
        const example=examples.find(row=>row.contextId===context.id&&row.id==='opening:'+context.id+':'+action.id);assert(example);
        assert.deepEqual(Object.keys(example.features).sort(),['action','state']);
        assert.deepEqual(example.features,{state:decision.state,action:decision.action});assert.equal(example.features.state.visits.length,1);
        assert.equal(example.split,'unassigned');assert.equal(example.targets.actionInfeasibleMask,false);
        for(const probe of action.rollouts){
            if(probe.jobId==null)continue;const job=data.jobs[probe.jobId];
            fixedPrefix(job.entry.static.plan,action.fixedChild);assert(!forbiddenFamilies.has(job.familyKey));
            assert(job.counts.totalEntities<=16);assert(job.entry.static.plan.entities.every(body=>body.center_mm[2]===24));
            if(probe.kind==='bounded-long'){assert.equal(probe.maximumAttempts,128);assert(probe.attempts<=128);}
        }
    }
    allPairs.push(...comparisonPairs(context,context.actions.map(action=>action.targets),.02).ranked);
}
assert.equal(allPairs.length,data.summary.reliablePairs);
const complete=rows('output/opening-actions/v1/complete-plan-outcomes.jsonl.gz');
assert.equal(complete.length,data.jobs.length);
for(const row of complete)assert.deepEqual(row.label,completionOutcome(data.jobs[row.id]));
const oldLong=new Set(rows('output/single-layer-retrain/v1/data/long-route-catalog.jsonl.gz').map(row=>row.physical));
const long=new Map(data.jobs.filter(job=>job.qualification?.passed&&job.counts.functionalEntities>=10).map(job=>[job.physicalKey,job]));
const manual=read('output/single-layer-long/v3-coverage/reference-physics/report.json');assert(manual.qualification.passed);
assert.equal(manual.productionParity.originalSHA256,search.protocol.physicsPins['packages/marble-physics/simulate.mjs']);
const manualInterval={lower_s:Math.min(...manual.qualification.runs.map(run=>run.time_s)),
    upper_s:Math.max(...manual.qualification.runs.map(run=>run.time_s))};
const measuredSearch=search.results.map(row=>{const job=row.bestJobId==null?null:search.jobs[row.bestJobId];
    const interval=job?{lower_s:Math.min(...job.qualification.runs.map(run=>run.time_s)),
        upper_s:Math.max(...job.qualification.runs.map(run=>run.time_s))}:null;
    return {...row,threeClockTimeInterval:interval,exceedsManualWithRobustMargin:!!interval&&interval.lower_s>manualInterval.upper_s+.02};});
const directory=resolve('output/opening-upgrade/v1');mkdirSync(resolve(directory,'verified-schemes'),{recursive:true});
const freshLong=new Map();
function catalogLong(job,inventory,source){
    if(!job.qualification?.passed||job.entry.static.plan.entities.length<10)return;
    const input=staticRoute(job.entry.static,inventory);input.task.maxLayers=1;
    const key=physicalKey(input);if(freshLong.has(key))return;
    const family=pathFamily(job.entry.static.plan,inventory),referenceRelated=forbiddenFamilies.has(family)
        ||curriculum(input).steps.some(step=>forbidden.has(physicalKey(step.state)));
    freshLong.set(key,{physical:key,family,input,time_s:job.label.successfulEffectiveMotionTime_s,
        totalBodies:input.entities.length,source,recordFile:job.file,qualification:job.qualification,
        referenceRelated,alreadyInOldLongCatalog:oldLong.has(key),split:'unassigned'});
}
for(const job of data.jobs){const owner=data.contexts.find(c=>c.actions.some(a=>a.rollouts.some(r=>r.jobId===job.id)));
    catalogLong(job,owner.rawPrefix.inventory,'opening-controlled-probe');}
for(const job of search.jobs)catalogLong(job,data.contexts.find(c=>c.kit===1).rawPrefix.inventory,'from-empty-opening-search');
writeFileSync(resolve(directory,'qualified-long-catalog.jsonl.gz'),gzipSync([...freshLong.values()].map(row=>JSON.stringify(row)).join('\n')+'\n'));
const exported=[];
for(const test of search.results){
    if(test.bestJobId==null)continue;const job=search.jobs[test.bestJobId];assert(job.qualification.passed);
    const file=resolve(directory,'verified-schemes',test.seed+'-'+test.bestBodies+'块-'+test.bestTime_s.toFixed(4)+'秒.json');
    const scheme=structuredClone(job.entry.static.scheme);
    scheme.name='随机01 · 单层'+test.bestBodies+'块 · 已复核'+test.bestTime_s.toFixed(4)+'秒';
    scheme.description='从空白场景以开局探索和GNN搜索生成；1920/3840/7680Hz三种仿真步长通过，时间相对极差不超过5%。本轮候选中的实测结果，不代表全局最优或实物验证。';
    assert.deepEqual({...scheme,name:job.entry.static.scheme.name,description:job.entry.static.scheme.description},job.entry.static.scheme);
    writeFileSync(file,JSON.stringify(scheme,null,2)+'\n');exported.push({seed:test.seed,file,sourceJobId:job.id,metadataOnlyChanges:true});
}
const summary={completed:true,auditPassed:true,searchRulesImplemented:true,modelRetrained:false,platformDefaultChanged:false,
    physicsUnchanged:true,modelWeightsUnchanged:true,
    change:{roots:'All legal native body/channel configurations in a canonical release direction; no world-port-only pose collapse or fixed-four cap.',
        opening:'All legal second-placement options retained; seeded model/turn-group exploration, later GNN beam4.',
        allocation:'All roots receive one opening expansion when budget permits, then16-expansion depth probes; total256 unchanged.'},
    openingRegressions:regressions,searchResults:measuredSearch,
    baselineSameSeed:{seed:search.protocol.baselineSameSeed,previousBest_s:search.protocol.baselineBest_s,
        updatedBest_s:search.results.find(row=>row.seed===search.protocol.baselineSameSeed).bestTime_s},
    manualReference_s:search.protocol.manualReference_s,manualThreeClockTimeInterval:manualInterval,
    seedsExceedingManual:measuredSearch.filter(row=>row.exceedsManualWithRobustMargin).length,
    openingData:{...data.summary,uniqueQualifiedLongLayouts:long.size,newUniqueLongLayouts:[...long.keys()].filter(key=>!oldLong.has(key)).length,
        depth:1,requiresGroupedMergeAndNewSplit:true,alreadyUsedForTraining:false,
        probabilityPolicyStandardizationRequired:true,
        probabilityPolicyNote:'New raw success frequency uses short/long12/long13 probes. Earlier data used short plus one long probe. Align or explicitly condition probe policies before merging probability targets.'},
    longCatalog:{qualifiedUniqueLayoutsFromThisStep:freshLong.size,
        newUniqueLayoutsComparedWithOld273:[...freshLong.keys()].filter(key=>!oldLong.has(key)).length,
        combinedUniqueKnownLongLayouts:new Set([...oldLong,...freshLong.keys()]).size,
        allNewRowsRequireGroupedMerge:true,referenceRelatedRows:[...freshLong.values()].filter(row=>row.referenceRelated).length},
    exportedSchemes:exported,sourceReports:{search:searchFile,data:dataFile},
    qualifications:['Three preset seeds on known kit01; no independent test or generalization claim.',
        'Same frozen model. This measures search changes, not improvement from training on the new opening data.',
        'Preserved actions can remain unexpanded when the finite budget ends; retention does not imply exhaustive exploration.',
        'New data stays unassigned. Recompute associations with existing physical layouts, path families, prefix and feature aliases before fitting.',
        'The number/length of continuation probes differs from the previous action data; standardize probability targets before combining policies.',
        'Observed completion failures do not label the selected action globally infeasible.']};
writeFileSync(resolve(directory,'summary.json'),JSON.stringify(summary,null,2)+'\n');
writeFileSync('output/opening-actions/v1/audit.json',JSON.stringify({passed:true,contexts:24,actions:96,
    allPhysicalRecordsChecked:true,clockQualificationsRechecked:true,placedPrefixesAndSecondActionsUnchanged:true,
    futureLabelsExcludedFromFeatures:true,manualReferenceIsolationChecked:true,groupedMergeRequiredBeforeTraining:true},null,2)+'\n');
console.log(JSON.stringify(summary));
