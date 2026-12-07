import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {summarizePaired,ARMS} from './lib/paired-search-metrics.mjs';
import {qualifyClocks} from './lib/single-layer-clock-check.mjs';
import {validatePose3dInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory=resolve('output/search-rule-comparison/v1'),read=file=>JSON.parse(readFileSync(file));
const protocol=read(resolve(directory,'protocol.json')),report=read(resolve(directory,'report.json'));
assert(report.completed);assert.equal(report.protocolKey,sha(stable(protocol)));
assert.equal(report.cases.length,36);assert(report.sharedScorerVerification.passed);
let pinCount=0;
function pins(entries){for(const [file,expected] of Object.entries(entries)){
    assert.equal(sha(readFileSync(file)),expected,'Changed source/input: '+file);pinCount++;}}
pins({...protocol.sourcePins,...protocol.physicsPins,...protocol.reusedSources});
pins(Object.fromEntries(Object.entries(protocol.modelFiles).map(([file,pin])=>[resolve(protocol.model,file),pin])));
assert.equal(sha(readFileSync(resolve(protocol.model,'review-manifest.json'))),protocol.modelManifestPin);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),protocol.runtimePin);
const modelProtocol=read(resolve(protocol.model,'protocol.json'));pins({...modelProtocol.sourcePins,...modelProtocol.dataPins});
const trainingSamples=gunzipSync(readFileSync('output/single-layer-retrain/v1/data/samples.jsonl.gz')).toString('utf8').trim().split('\n').map(JSON.parse);
const trainingReleaseDirections={};for(const row of trainingSamples){const task=row.kind==='route'?row.input.task:row.input.state.task;
    const key=JSON.stringify(task.releaseNormal);trainingReleaseDirections[key]=(trainingReleaseDirections[key]??0)+1;}
const expected=new Set(protocol.cases.map(row=>row.kit+':'+row.seed)),found=new Set(),usedJobs=new Set();
let reused=0,fresh=0;
for(const row of report.cases){
    const key=row.kit+':'+row.seed;assert(expected.has(key)&&!found.has(key));found.add(key);
    const spec=protocol.cases.find(s=>s.kit===row.kit&&s.seed===row.seed);assert.deepEqual(row.input,spec.input);
    const inventory=validatePose3dInput(row.input).nativeInventory;
    for(const arm of ARMS){const value=row.arms[arm];assert(value);assert.deepEqual(value.input,row.input);
        assert.equal(value.diagnostics.expanded,256);assert.equal(value.candidates.length,6);
        assert(value.diagnostics.fromEmptyScene&&!value.diagnostics.teacherSeedsUsed&&!value.diagnostics.trainingExamplesUsedForPlanning);
        if(arm==='oldRules'){assert.equal(value.diagnostics.rootCount,4);assert.equal(value.diagnostics.candidateCap,6);}
        else{assert.equal(value.diagnostics.rootCount,46);assert.equal(value.diagnostics.rootAllocation.reduce((n,r)=>n+r.expanded,0),256);}
        if(value.reused){reused++;assert(protocol.reusedSources[value.cacheOrigin.sourceFile]);}else fresh++;
        for(const candidate of value.candidates){
            assert.equal(candidate.key,nativeKey(candidate.static.plan));const entities=candidate.static.plan.entities;
            assert(entities.length<=16&&entities.every(e=>e.center_mm[2]===24));
            const used={};for(const entity of entities)used[entity.model]=(used[entity.model]??0)+1;
            for(const [model,n] of Object.entries(used))assert(n<=inventory[model],'Inventory exceeded');
            assert.equal(candidate.bodies,new Set(candidate.static.plan.visits.map(v=>v.id)).size);
            const job=report.jobs[candidate.jobId];assert(job);usedJobs.add(job.id);
            assert.equal(job.simulationKey,sha(stable(candidate.static)));assert.deepEqual(job.entry.static,candidate.static);
        }
    }
}
assert.equal(usedJobs.size,report.jobs.length);assert.equal(reused,15);assert.equal(fresh,57);
const physicalPins={};
for(const job of report.jobs){
    assert.equal(job.status,'checked');assert.equal(job.id,report.jobs.indexOf(job));
    const raw=JSON.parse(gunzipSync(readFileSync(job.file)));physicalPins[job.file]=sha(readFileSync(job.file));
    assert.deepEqual(raw.entry.static,job.entry.static);assert.deepEqual(raw.label,job.label);
    assert(raw.productionParity.passed&&raw.productionParity.exactTraceAndSimulation);
    assert.equal(raw.productionParity.originalSHA256,protocol.physicsPins['packages/marble-physics/simulate.mjs']);
    assert.deepEqual(raw.record.parameters.gravity,[0,0,-9.81]);assert.equal(raw.record.parameters.dt,Math.fround(1/3840));
    assert.deepEqual(raw.record.scheme.ball,{radius_m:.008,initial_speed_mps:.85,friction:.2,restitution:.05});
    if(job.label.status==='success'){
        const probes=[1920,7680].map(hz=>{const file=job.file.replace('.json.gz','-clock-'+hz+'.json.gz');
            physicalPins[file]=sha(readFileSync(file));const probe=JSON.parse(gunzipSync(readFileSync(file)));
            assert(probe.productionParity.passed&&probe.productionParity.exactTraceAndSimulation);
            assert.equal(probe.productionParity.originalSHA256,raw.productionParity.originalSHA256);
            assert.equal(probe.record.parameters.dt,Math.fround(1/hz));return probe;});
        assert.deepEqual(qualifyClocks(raw,probes),job.qualification);
    }else assert(!job.qualification?.passed);
}
const summary=summarizePaired(report.cases,report.jobs);assert.equal(summary.pairedRuns,36);assert.deepEqual(summary,report.summary);
const inventoryStability={};for(const arm of ARMS)inventoryStability[arm]={
    kitsWithAnySuccess:summary.kits.filter(row=>row[arm].successfulSeeds>0).length,
    kitsWithAllThreeSuccessful:summary.kits.filter(row=>row[arm].successfulSeeds===3).length,
    kitsWithAnyLongSuccess:summary.kits.filter(row=>row[arm].longSuccessfulSeeds>0).length,
    kitsWithAllThreeLongSuccessful:summary.kits.filter(row=>row[arm].longSuccessfulSeeds===3).length};
const manual=read('output/single-layer-long/v3-coverage/reference-physics/report.json');assert(manual.qualification.passed);
assert.equal(manual.productionParity.originalSHA256,protocol.physicsPins['packages/marble-physics/simulate.mjs']);
const manualInterval={lower_s:Math.min(...manual.qualification.runs.map(r=>r.time_s)),upper_s:Math.max(...manual.qualification.runs.map(r=>r.time_s))};
const manualComparison=summary.paired.filter(row=>row.kit===1).map(row=>({seed:row.seed,
    oldRules:{time_s:row.oldRules.bestTime_s,robustlyExceedsManual:!!row.oldRules.interval&&row.oldRules.interval.lower_s>manualInterval.upper_s+.02},
    newRules:{time_s:row.newRules.bestTime_s,robustlyExceedsManual:!!row.newRules.interval&&row.newRules.interval.lower_s>manualInterval.upper_s+.02}}));
mkdirSync(resolve(directory,'verified-schemes'),{recursive:true});const exports=[];
for(const kit of summary.kits)for(const arm of ARMS){
    const choices=summary.paired.filter(row=>row.kit===kit.kit&&row[arm].interval).sort((a,b)=>b[arm].bestTime_s-a[arm].bestTime_s);
    if(!choices.length)continue;const row=choices[0],best=row[arm],job=report.jobs[best.bestJobId];
    const scheme=structuredClone(job.entry.static.scheme);scheme.name='随机'+String(kit.kit).padStart(2,'0')+' · '+(arm==='newRules'?'新':'旧')+'搜索 · '+best.bestTime_s.toFixed(4)+'秒';
    scheme.description='同一GNN、物理参数与搜索预算的配对对照；本方案通过三种仿真步长复核。为本次有限候选中的实测结果。';
    assert.deepEqual({...scheme,name:job.entry.static.scheme.name,description:job.entry.static.scheme.description},job.entry.static.scheme);
    const file=resolve(directory,'verified-schemes','随机'+String(kit.kit).padStart(2,'0')+'-'+arm+'-'+row.seed+'.json');
    writeFileSync(file,JSON.stringify(scheme,null,2)+'\n');exports.push({kit:kit.kit,arm,seed:row.seed,time_s:best.bestTime_s,bodies:best.bestBodies,file});
}
const audit={passed:true,completed:true,sourceAndModelPinsChecked:pinCount,physicalRecordFilesChecked:Object.keys(physicalPins).length,
    reusedArms:reused,freshArms:fresh,matchedPairs:36,sameGNN:true,sameInputsPerPair:true,samePhysics:true,
    sameExpansionBudget:true,sameCandidateCap:true,clockQualificationsRecomputed:true,
    modelRetrained:false,platformChanged:false,independentTest:false};
const executionSetup=read(resolve(directory,'execution-setup.json'));assert.equal(executionSetup.directoriesChecked,36);
const result={audit,summary,inventoryStability,trainingReleaseDirections,
    metricDefinitions:{longTrack:'At least10 distinct visited physical entities, including start and native MK finish.',
        inventory:'At most the16 supplied bodies. Unused stock is allowed; revisits do not consume another copy.'},
    manualReference:{defaultTime_s:manual.label.successfulEffectiveMotionTime_s,interval:manualInterval},manualComparison,exports,
    executionSetup:{...executionSetup,launcherSHA256:sha(readFileSync(executionSetup.launcher)),
        recovery:'Output directories were prepared externally after a filesystem setup interruption; the frozen protocol and search implementations were retained.'},
    caveats:['12 known inventories, three predeclared development seeds; not an independent generalization test.',
        'Means including unsuccessful runs assign zero to no-qualified-candidate cases; this is an operational score, not a physical duration.',
        'Robust time wins require nonoverlapping three-clock intervals plus0.02s; raw default-clock differences alone are not robust wins.',
        'Search-rule packages differ in root coverage, opening retention and scheduling. Component-specific causal effects are not isolated.',
        'The new package uses one canonical release direction matching all746 training inputs. The old package samples varying world orientations. This is part of the package comparison, not an isolated root-count ablation.',
        'Search time is not a latency benchmark because model service, cache and process scheduling are shared.',
        'No-qualified-candidate does not establish inventory infeasibility or a global optimum.']};
writeFileSync(resolve(directory,'final-summary.json'),JSON.stringify(result,null,2)+'\n');
writeFileSync(resolve(directory,'physical-record-manifest.json'),JSON.stringify(physicalPins,null,2)+'\n');
const text=[];text.push('12套库存：新旧搜索规则配对对照','',
    '条件：同一个GNN，单层，256次展开，后续束宽4；各保留最多6条完整候选进行物理复核。每套使用3个相同种子。',
    '重力9.81、初速度0.85、摩擦0.2、恢复系数0.05均保持不变。',
    '通过方案须在1920/3840/7680Hz均通过，时间相对极差不超过5%。','',
    '块数按经过的不同积木实体计，含起点和MK终点；复用同一块不重复计数。允许库存剩余，不额外增加积木。','',
    '指标\t旧规则\t新规则');
const a=summary.arms.oldRules,b=summary.arms.newRules;
text.push('找到合格路线的次数\t'+a.successfulRuns+'/36\t'+b.successfulRuns+'/36',
    '找到至少10块长轨道的次数\t'+a.longSuccessfulRuns+'/36\t'+b.longSuccessfulRuns+'/36',
    '模型首选通过次数\t'+a.firstPredictedSuccessfulRuns+'/36\t'+b.firstPredictedSuccessfulRuns+'/36',
    '三个种子均找到合格路线的套装数\t'+inventoryStability.oldRules.kitsWithAllThreeSuccessful+'/12\t'+inventoryStability.newRules.kitsWithAllThreeSuccessful+'/12',
    '三个种子均找到长轨道的套装数\t'+inventoryStability.oldRules.kitsWithAllThreeLongSuccessful+'/12\t'+inventoryStability.newRules.kitsWithAllThreeLongSuccessful+'/12',
    '每次最佳时间均值（无合格方案记0）\t'+a.meanBestTimeIncludingNoSuccessAsZero_s.toFixed(4)+'\t'+b.meanBestTimeIncludingNoSuccessAsZero_s.toFixed(4),'',
    '套装\t旧规则通过种子数\t新规则通过种子数\t旧规则长轨种子数\t新规则长轨种子数\t旧规则平均时间\t新规则平均时间');
for(const row of summary.kits)text.push(['随机'+String(row.kit).padStart(2,'0'),row.oldRules.successfulSeeds+'/3',row.newRules.successfulSeeds+'/3',
    row.oldRules.longSuccessfulSeeds+'/3',row.newRules.longSuccessfulSeeds+'/3',
    row.oldRules.meanBestTimeIncludingNoSuccessAsZero_s.toFixed(4),row.newRules.meanBestTimeIncludingNoSuccessAsZero_s.toFixed(4)].join('\t'));
text.push('','每组配对明细（时间单位：秒；无合格方案不代表库存无解）',
    '套装\t种子\t旧规则最佳时间\t新规则最佳时间\t旧规则最佳块数\t新规则最佳块数\t配对结果');
for(const row of [...summary.paired].sort((a,b)=>a.kit-b.kit||a.seed-b.seed))text.push([
    '随机'+String(row.kit).padStart(2,'0'),row.seed,
    row.oldRules.bestTime_s?.toFixed(4)??'无合格方案',row.newRules.bestTime_s?.toFixed(4)??'无合格方案',
    row.oldRules.bestBodies??'-',row.newRules.bestBodies??'-',row.comparison.outcome].join('\t'));
text.push('','配对结果：'+JSON.stringify(summary.outcomes),'',
    'new-only-qualified：只有新规则本轮找到合格方案；old-only-qualified：只有旧规则找到。',
    'new/old-robustly-longer：对应规则的时间区间超过另一方至少0.02秒。',
    'intervals-not-separated：两方都有合格方案，但时间差不足以排除步长影响。',
    'neither-qualified：两方本轮都未找到合格方案。','',
    '本结果为已知库存上的有限搜索对照；不代表全局最优、新库存泛化或真实硬件验证。',
    '只比较冻结的两套搜索规则，没有重训模型或替换平台默认流程。','',
    '复现入口：node scripts/run_search_rule_comparison.mjs（先准备目录，再运行冻结的测试程序）。');
writeFileSync(resolve(directory,'对照结果.txt'),text.join('\r\n')+'\r\n');
console.log(JSON.stringify({audit,arms:summary.arms,outcomes:summary.outcomes,kits:summary.kits,manualComparison}));
