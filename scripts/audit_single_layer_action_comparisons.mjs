import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {actionTargets,comparisonPairs,completionOutcome} from './lib/action-comparison-labels.mjs';
import {canonicalState,actionRecord,fixedPrefix} from './lib/single-layer-action-rollouts.mjs';
import {staticRoute,curriculum} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {qualifyClocks} from './lib/single-layer-clock-check.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory=resolve('output/single-layer-actions/v1'),read=file=>JSON.parse(readFileSync(file));
const unpack=file=>JSON.parse(gunzipSync(readFileSync(file)));
const report=read(resolve(directory,'report.json')),bank=read(resolve(directory,'state-bank.json')),failureReport=read(resolve(directory,'failure-clock-report.json'));
assert(report.completed&&failureReport.completed);assert.equal(report.configKey,failureReport.configKey);
assert.equal(sha(stable(report.config)),report.configKey);assert.equal(report.bankSHA256,sha(stable(bank.states)));
for(const [file,hash] of Object.entries(report.config.physicsPins))assert.equal(sha(readFileSync(file)),hash);
for(const [file,hash] of Object.entries(report.config.sourcePins))assert.equal(sha(readFileSync(file)),hash);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),report.config.runtimePin);
assert.equal(sha(readFileSync('scripts/lib/single-layer-action-rollouts.mjs')),report.config.generatorSHA256);
const protectedPrefixes=new Set(bank.protectedPrefixes),protectedFamilies=new Set(bank.protectedFamilies);
const failureById=new Map(failureReport.jobs.map(job=>[job.id,job.failureQualification]));
const diagnostics=[],fullCompletionExamples=[],actionExamples=[],probeOutcomeExamples=[],ranked=[],unresolved=[],groups=[];
const prefixEvidence=new Map(),jobs=report.jobs,usedJobs=new Set(),parent=new Map(),tokens=new Map();
for(const context of report.contexts)parent.set(context.id,context.id);
function find(id){let current=id;while(parent.get(current)!==current)current=parent.get(current);return current;}
function join(a,b){a=find(a);b=find(b);if(a!==b)parent.set(Math.max(a,b),Math.min(a,b));}
function link(id,token){if(tokens.has(token))join(id,tokens.get(token));else tokens.set(token,id);}
let stableFailures=0,unreliableJobs=0,failuresBeforeAction=0,sourcePositiveWithNoNewSuccess=0;
const references=new Map();
for(const context of report.contexts)for(const action of context.actions)for(const rollout of action.rollouts)if(rollout.jobId!=null){
    if(!references.has(rollout.jobId))references.set(rollout.jobId,[]);
    references.get(rollout.jobId).push({contextId:context.id,actionId:action.id,slot:rollout.slot});
}
function entrySpeed(record,time_s){
    if(time_s==null)return null;const frames=record.solverTrace;let low=0,high=frames.length-1;
    while(low<high){const mid=(low+high)>>1;if(frames[mid].t<time_s)low=mid+1;else high=mid;}
    return Math.hypot(...frames[low].v);
}
for(const job of jobs){
    assert.equal(job.status,'checked');assert(references.has(job.id));assert.equal(job.id,jobs.indexOf(job));
    const value=unpack(job.file);assert.equal(stable(value.entry),stable(job.entry));
    assert.equal(sha(stable(job.entry.static)),job.simulationKey);assert.deepEqual(value.label,job.label);
    assert(value.productionParity.passed&&value.productionParity.exactTraceAndSimulation);
    assert.equal(value.productionParity.originalSHA256,report.config.physicsPins['packages/marble-physics/simulate.mjs']);
    const firstRef=references.get(job.id)[0],firstContext=report.contexts[firstRef.contextId];
    assert.equal(physicalKey(staticRoute(job.entry.static,firstContext.rawPrefix.inventory)),job.physicalKey);
    assert(!protectedFamilies.has(job.familyKey));
    if(job.label.status==='success'){
        const probes=[1920,7680].map(hz=>unpack(job.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
        assert.deepEqual(qualifyClocks(value,probes),job.qualification);
        assert(goodQuality(value.quality));
    }else if(job.label.status==='failure'){
        const probes=[1920,7680].map(hz=>unpack(job.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
        const runs=[{frequency:3840,status:value.record.observation.status,qualityPassed:goodQuality(value.quality)},
            ...probes.map(probe=>({frequency:probe.frequency,status:probe.record.observation.status,qualityPassed:goodQuality(probe.quality)}))].sort((a,b)=>a.frequency-b.frequency);
        const qualification=failureById.get(job.id);assert(qualification);assert.deepEqual(qualification.runs,runs);
        assert.equal(qualification.passed,runs.every(run=>run.status==='failure'&&run.qualityPassed));job.failureQualification=qualification;
    }
    if(job.failureQualification?.passed)stableFailures++;
    if(!job.qualification?.passed&&!job.failureQualification?.passed)unreliableJobs++;
    const outcomeLabel=completionOutcome(job),outcome=outcomeLabel.status;
    const input=staticRoute(job.entry.static,firstContext.rawPrefix.inventory);input.task.maxLayers=1;
    fullCompletionExamples.push({id:job.id,physicalKey:job.physicalKey,simulationKey:job.simulationKey,familyKey:job.familyKey,
        features:{completeLayout:input},label:{...outcomeLabel,
            actionInfeasibleLabel:null,meaning:'Outcome of this fully specified plan; not an infeasibility label for its first decision.'},
        referencedDecisions:references.get(job.id),rawRecord:job.file});
    const lesson=curriculum(input),geometryPrefixes=[];
    for(const step of lesson.steps)geometryPrefixes.push(physicalKey(step.state));
    for(const reference of references.get(job.id)){
        const context=report.contexts[reference.contextId],action=context.actions[reference.actionId],k=context.prefixDepth;
        fixedPrefix(value.record.plan,action.fixedChild);
        for(const model of Object.keys(context.rawPrefix.inventory))assert(value.record.plan.entities.filter(e=>e.model===model).length<=context.rawPrefix.inventory[model]);
        assert(value.record.plan.entities.every(e=>e.center_mm[2]===24));
        assert.equal(new Set(value.record.plan.entities.map(e=>e.center_mm.join(','))).size,value.record.plan.entities.length);
        const prefix=value.record.observation.visits.slice(0,k),prefixPassed=prefix.length===k&&prefix.every(v=>v.passed);
        const visit=value.record.observation.visits[k],entered=prefixPassed&&(action.terminal?value.record.observation.captureObserved:!!visit?.entry);
        const passed=prefixPassed&&(action.terminal?value.record.observation.orderedComplete:!!visit?.passed);
        const evidence={jobId:job.id,...reference,prefixPassed,chosenActionEntered:!!entered,chosenActionPassed:!!passed,
            chosenActionEntryTime_s:action.terminal?value.record.observation.captureTime_s:visit?.entry?.time_s??null,
            entrySpeed_mps:entered?entrySpeed(value.record,action.terminal?value.record.observation.captureTime_s:visit.entry.time_s):null,
            fullOutcome:outcome,wholePlanFailureBeforeAction:outcome==='qualified-complete-plan-failure'&&!entered,
            actionLocalOutcomeMask:!!entered,globalActionInfeasibleMask:false,
            use:'Diagnostics only; measured future/ball-state evidence is excluded from state-action model features.'};
        if(evidence.wholePlanFailureBeforeAction)failuresBeforeAction++;
        prefixEvidence.set(context.id+':'+action.id+':'+reference.slot,evidence);diagnostics.push(evidence);
        link(context.id,'completion:'+job.physicalKey);link(context.id,'family:'+job.familyKey);
        for(const key of geometryPrefixes){assert(!protectedPrefixes.has(key),'A protected reference prefix entered the new decision data');link(context.id,'prefix:'+key);}
    }
}
assert.equal(report.contexts.length,48);
for(const context of report.contexts){
    assert.equal(context.stateKey,sha(stable(canonicalState(context.rawPrefix))));assert.equal(stable(context.state),stable(canonicalState(context.rawPrefix)));
    assert.equal(context.geometryStateKey,physicalKey(context.state));assert(!protectedPrefixes.has(context.geometryStateKey));
    assert.equal(context.rawPrefix.visits.length,context.prefixDepth);assert(context.actions.length>=3);
    link(context.id,'state:'+context.geometryStateKey);link(context.id,'source:'+context.source.physicalKey);link(context.id,'source-family:'+context.source.familyKey);
    const targets=context.actions.map(action=>actionTargets(action,jobs));
    const source=unpack(context.source.recordFile);assert.equal(source.label.status,'success');assert(source.productionParity.passed);
    const sourceInput=staticRoute({plan:source.record.plan},context.rawPrefix.inventory);sourceInput.task.maxLayers=1;
    const sourceStep=curriculum(sourceInput).steps.find(step=>step.index===context.prefixDepth);assert(sourceStep);
    const seenActions=new Set();
    for(const [index,action] of context.actions.entries()){
        assert.equal(action.id,index);fixedPrefix({entities:action.fixedChild.entities,visits:action.fixedChild.visits},context.rawPrefix);
        assert.equal(action.fixedChild.visits.length,context.prefixDepth+1);
        const regenerated=actionRecord(context.rawPrefix,action.fixedChild);assert.equal(stable(regenerated),stable(action.decision));
        assert(!seenActions.has(action.decision.geometryActionKey));seenActions.add(action.decision.geometryActionKey);
        assert.equal(action.decision.stateKey,context.stateKey);
        if(action.knownSourceWitness){
            assert.equal(action.decision.inputKey,sourceStep.inputKey);assert.equal(targets[index].actionFeasibilityKnownPositive,true);
            if(!targets[index].observedTimeRegressionMask)sourcePositiveWithNoNewSuccess++;
        }
        for(const rollout of action.rollouts){if(rollout.jobId!=null)usedJobs.add(rollout.jobId);else assert(rollout.actionFeasibility===null);}
        actionExamples.push({id:action.decision.inputKey,contextId:context.id,kit:context.kit,prefixDepth:context.prefixDepth,
            features:{state:context.state,action:action.decision.action},
            stateKey:context.stateKey,geometryStateKey:context.geometryStateKey,geometryActionKey:action.decision.geometryActionKey,
            targets:targets[index],observations:action.rollouts.map(rollout=>({...rollout,evidence:prefixEvidence.get(context.id+':'+action.id+':'+rollout.slot)??null})),
            knownSourceWitness:action.knownSourceWitness,sourceLayoutKey:context.source.physicalKey,sourceFamilyKey:context.source.familyKey,
            split:'unassigned',trainingEligible:false});
        const emittedJobs=new Set();
        for(const rollout of action.rollouts){
            if(rollout.jobId==null||emittedJobs.has(rollout.jobId))continue;emittedJobs.add(rollout.jobId);
            const job=jobs[rollout.jobId],evidence=prefixEvidence.get(context.id+':'+action.id+':'+rollout.slot);
            const probeLabel=completionOutcome(job),success=probeLabel.captureLabel===1;
            probeOutcomeExamples.push({contextId:context.id,inputKey:action.decision.inputKey,jobId:job.id,
                features:{state:context.state,action:action.decision.action},
                samplingProtocol:{kind:rollout.kind,desiredBodies:rollout.desiredBodies??null,maximumAttempts:rollout.maximumAttempts??0},
                label:{sampledCompletionCapture:probeLabel.captureLabel,outcomeMask:probeLabel.classificationMask,
                    prefixConditionedOutcomeMask:probeLabel.classificationMask&&evidence.prefixPassed,
                    successfulTime_s:success?job.label.successfulEffectiveMotionTime_s:null,
                    globalActionInfeasibleLabel:null,
                    meaning:'One observed completion outcome under the fixed probe policy. It estimates rollout-policy performance, not global action feasibility.'},
                geometryStateKey:context.geometryStateKey,completionPhysicalKey:job.physicalKey,rawRecord:job.file,
                split:'unassigned',trainingEligible:false});
        }
    }
    const pairs=comparisonPairs(context,targets,report.config.robustPairMargin_s);ranked.push(...pairs.ranked);unresolved.push(...pairs.unresolved);
    groups.push({contextId:context.id,kit:context.kit,prefixDepth:context.prefixDepth,stateKey:context.stateKey,
        geometryStateKey:context.geometryStateKey,coverage:context.coverage,rolloutProtocol:context.rolloutProtocol,
        actions:context.actions.map((a,i)=>({actionId:a.id,inputKey:a.decision.inputKey,role:a.role,terminal:a.terminal,targets:targets[i]})),
        reliableTimePairs:pairs.ranked.length,unresolvedPairs:pairs.unresolved.length,split:'unassigned'});
}
assert.equal(usedJobs.size,jobs.length);
const components=new Map();for(const context of report.contexts){const component=find(context.id);if(!components.has(component))components.set(component,[]);components.get(component).push(context.id);}
for(const example of actionExamples){
    assert.equal(sha(stable(example.features)),example.id,'Features contain information beyond the canonical current state and action');
    assert.deepEqual(Object.keys(example.features).sort(),['action','state']);
    assert.equal(example.features.state.visits.length,example.prefixDepth);
    example.leakageComponentId=find(example.contextId);
}
for(const example of probeOutcomeExamples)example.leakageComponentId=find(example.contextId);
for(const pair of ranked){pair.leakageComponentId=find(pair.contextId);const context=report.contexts[pair.contextId];
    pair.winnerInputKey=context.actions[pair.winnerActionId].decision.inputKey;pair.loserInputKey=context.actions[pair.loserActionId].decision.inputKey;
    assert(pair.conservativeMargin_s>report.config.robustPairMargin_s);}
const writeGzip=(name,rows)=>writeFileSync(resolve(directory,name),gzipSync(rows.map(row=>JSON.stringify(row)).join('\n')+'\n'));
writeGzip('state-action-examples.jsonl.gz',actionExamples);writeGzip('reliable-time-ranking-pairs.jsonl.gz',ranked);
writeGzip('observed-probe-outcomes.jsonl.gz',probeOutcomeExamples);
writeGzip('unresolved-pairs.jsonl.gz',unresolved);writeGzip('complete-plan-outcomes.jsonl.gz',fullCompletionExamples);writeGzip('rollout-diagnostics.jsonl.gz',diagnostics);
writeFileSync(resolve(directory,'decision-groups.json'),JSON.stringify(groups,null,2)+'\n');
writeFileSync(resolve(directory,'leakage-components.json'),JSON.stringify({split:'unassigned',protectedPrefixes:[...protectedPrefixes],
    components:[...components].map(([id,contextIds])=>({id,contextIds})),
    rule:'Keep shared physical prefixes, source layout/family and sampled completion layout/family in one partition. No train/test assignment was made.'},null,2)+'\n');
const exampleDirectory=resolve(directory,'对照方案示例');mkdirSync(exampleDirectory,{recursive:true});
const selected=[];
for(const depth of report.config.prefixDepths){const candidates=groups.filter(g=>g.prefixDepth===depth&&g.reliableTimePairs>0).sort((a,b)=>b.reliableTimePairs-a.reliableTimePairs||a.contextId-b.contextId);if(candidates[0])selected.push(candidates[0]);}
for(const group of selected){
    const context=report.contexts[group.contextId],folder=resolve(exampleDirectory,'局面'+String(context.id+1).padStart(2,'0')+'-随机'+String(context.kit).padStart(2,'0')+'-已搭'+context.prefixDepth+'块');mkdirSync(folder,{recursive:true});
    const lines=['同一库存、同一已搭前缀；各文件是该候选下一步的一次实际完整补全。原始源路线的已知成功不参与主要排序标签。',''];
    for(const action of group.actions){
        const original=context.actions[action.actionId],bestId=action.targets.bestNewJobId;
        const fallback=original.rollouts.map(r=>r.jobId).find(id=>id!=null&&jobs[id].failureQualification?.passed);
        const id=bestId??fallback;if(id==null){lines.push('放法'+(action.actionId+1)+'：证据未确定，未导出可靠结果。');continue;}
        const success=bestId!=null,scheme=structuredClone(jobs[id].entry.static.scheme),tag=success?'成功-'+jobs[id].label.successfulEffectiveMotionTime_s.toFixed(3)+'秒':'本次补全失败';
        scheme.name='同局面对照 '+(context.id+1)+' · 放法'+(action.actionId+1)+' · '+tag;
        scheme.description+=' 此文件仅代表这一次完整补全的实测结果；失败不代表该动作不存在其他成功补全。';
        writeFileSync(resolve(folder,'放法'+(action.actionId+1)+'-'+tag+'.json'),JSON.stringify(scheme,null,2)+'\n');lines.push('放法'+(action.actionId+1)+'（'+action.role+'）：'+tag+'，共'+jobs[id].counts.totalEntities+'块。');
    }
    writeFileSync(resolve(folder,'说明.txt'),lines.join('\n')+'\n');
}
const summary={passed:true,states:report.contexts.length,actions:actionExamples.length,uniqueSimulations:jobs.length,
    actionsWithReliableNewTimeTargets:actionExamples.filter(row=>row.targets.observedTimeRegressionMask).length,
    uniquePhysicalLayouts:new Set(jobs.map(job=>job.physicalKey)).size,threeClockSuccesses:jobs.filter(job=>job.qualification?.passed).length,
    probeOutcomeExamples:probeOutcomeExamples.length,
    threeClockFailures:stableFailures,unresolvedCompletions:unreliableJobs,reliableTimeRankingPairs:ranked.length,
    statesWithReliablePairs:groups.filter(g=>g.reliableTimePairs>0).length,unresolvedPairs:unresolved.length,
    knownPositiveActionsWithoutQualifiedNewProbe:sourcePositiveWithNoNewSuccess,failuresBeforeChosenActionReferences:failuresBeforeAction,
    kits:[...new Set(groups.map(g=>g.kit))].sort((a,b)=>a-b),prefixDepths:report.config.prefixDepths,
    leakageComponents:components.size,componentSizes:[...components.values()].map(ids=>ids.length).sort((a,b)=>b-a),
    physicsPinsUnchanged:true,modelUnchanged:true,sourceSuffixUsed:false,protectedReferencePrefixesExcluded:true,
    allContextsHaveSameCanonicalStateAcrossTheirActions:true,allSelectedFirstActionsPreserved:true,
    noGlobalActionInfeasibleLabels:true,sourceWitnessesExcludedFromStandardizedTimeTargets:true,
    regressionTarget:'Best observed successful new standardized probe, a lower bound on achievable time, not an optimal future value.',
    split:'unassigned',formalTrainingDataWritten:false};
assert.equal(summary.threeClockSuccesses+summary.threeClockFailures+summary.unresolvedCompletions,summary.uniqueSimulations);
assert.equal(ranked.length+unresolved.length,report.contexts.reduce((sum,c)=>sum+c.actions.length*(c.actions.length-1)/2,0));
writeFileSync(resolve(directory,'audit.json'),JSON.stringify(summary,null,2)+'\n');
const markdown=`# 单层同局面动作对照数据\n\n本轮完成第一步的数据准备，没有重训或替换GNN，没有划分训练/测试集。\n\n- 从原224条成功长轨道池中选取${summary.states}个中间局面，覆盖12套库存，每套各取已搭2、4、6、8块四个阶段。\n- 共${summary.actions}种下一步放法，包含可行的直接接MK终点、源路线下一步和不同方向/型号姿态的合法备选。未选中的合法动作不是负例。\n- 共实际执行${summary.uniqueSimulations}个不同完整仿真输入，对应${summary.uniquePhysicalLayouts}种物理布局。终点动作的重复槽位或相同补全输入复用同一物理记录，不重复算独立证据。\n- 三步长合格成功${summary.threeClockSuccesses}条；三步长一致且数值质量合格的完整方案失败${summary.threeClockFailures}条；其余${summary.unresolvedCompletions}条保留为未确定。\n- 得到${summary.reliableTimeRankingPairs}组可靠运动时间排序对，来自${summary.statesWithReliablePairs}个局面；另有${summary.unresolvedPairs}组证据不足或时间差不明确的配对未强行贴排序标签。\n\n## 对照规则\n\n同一局面固定已搭积木、姿态、访问历史、库存和第一步动作。每种继续放法执行一次直接闭合到MK的短探测，以及一次相同目标长度、相同节点预算和配对种子的长补全。长补全只读取当前前缀、候选动作和库存，不读取原轨道剩余后缀。先完成搭建，再从相同释放规则运行整条物理仿真；未强行指定中途滚珠状态。\n\n原路线下一步有一条已知成功的源路线参考，单独保留以证明它至少有过成功补全；这条参考不参与标准化新探测的主要时间标签，避免它因自带答案占优势。${summary.knownPositiveActionsWithoutQualifiedNewProbe}个这种已知可行的动作在本次有限探测中未取得合格成功，仍然不会被标成不可行。\n\n成功/失败补全均核查1920、3840、7680Hz。成功需要全部按顺序通过原通道并进入MK、保持原生飞行/落地与能量/穿透检查、时间相对极差不超过5%；可靠失败需要三个步长都观察到整条方案失败且数值质量合格。其余结果不产生硬成功/失败标签。生产重力、摩擦、初速度及引擎文件未修改。\n\n排序只比较同一局面中两种动作各自的新探测成功结果；胜者三种步长时间下界必须超过败者时间上界至少20毫秒。没有可靠新成功的动作、搜索无补全或时间区间重叠的配对不强行排序。目标是有限预算下已观察到的最好成功补全时间，不是该动作的全局最优未来价值。\n\n## 防止错误标签与泄漏\n\n失败只表示一次完整补全失败，不证明某个动作所有后续搭法都失败。所有动作的不可行标签都留空。另记录失败是否发生在选定动作之前、动作是否被实际进入/通过；这些仿真诊断不进入模型输入。\n\n模型输入明确限定为features.state和features.action，不包含完整后续方案、源路线未来信息或实测滚珠状态。完整方案分类样本单独提供，不能混同为下一步动作的不可行样本。\n\n手搭基准与自主同结构基准的原始方案及共享物理前缀被排除。按共享物理前缀、源布局/家族及补全布局/家族建立了${summary.leakageComponents}个关联分组，尚未指定训练、验证或测试角色；后续须整组划分，不能随机拆分状态或跨套装副本。\n\n## 文件\n\n- state-action-examples.jsonl.gz：${summary.actions}条当前状态＋候选动作输入，以及观测目标、掩码和证据引用。\n- reliable-time-ranking-pairs.jsonl.gz：${summary.reliableTimeRankingPairs}组可用于后续局部排序训练的配对。\n- complete-plan-outcomes.jsonl.gz：完整指定方案的成功/失败/未确定标签，不能作为全局动作不可行标签。\n- decision-groups.json：同一局面的动作、覆盖范围和探测预算。\n- rollout-diagnostics.jsonl.gz：滚珠是否到达选定动作、输入速度等诊断，仅作分析。\n- unresolved-pairs.jsonl.gz：被保留的不确定配对。\n- leakage-components.json：后续数据划分的关联分组。\n- records/：默认仿真及步长复核的原始真实轨迹。\n- 对照方案示例/：各阶段的少量平台JSON示例，选择文件夹所示套装后可导入重新仿真。\n\n复现：先运行node scripts/collect_single_layer_action_comparisons.mjs；失败的跨步长复核由node scripts/check_action_failure_clocks.mjs完成；最后运行node scripts/audit_single_layer_action_comparisons.mjs生成数据与报告。源数据与实际仿真保存在当前机器，压缩数据中的绝对引用路径用于定位原记录。\n`;
writeFileSync(resolve(directory,'结果说明.md'),markdown+
    '\nobserved-probe-outcomes.jsonl.gz另外提供当前状态＋动作在固定探测策略下的一次成功/失败观测，标注了探测类型、前缀是否通过和完整方案引用。它可以用于研究该补全策略下的成功概率；0只表示这次补全失败，不是动作全局不可行。源路线已知成功参考不混入这些新探测。\n');console.log(JSON.stringify(summary));
