// Independent post-run checks and compact diagnostic findings. No search changes.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {resolve} from 'node:path';
import {surfaceModes} from './lib/single-layer-long-sampler.mjs';
import {bearing} from '../algorithms/track_gnn/scripts/lib/rendered-reverse-descent-v3.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read=file=>JSON.parse(readFileSync(file)),directory=resolve('output/known-long-route-trace/v1');
const file=resolve(directory,'report.json'),report=read(file);assert(report.completed&&report.audit.passed);
for(const [source,expected] of Object.entries({...report.sourcePins,...report.physicsPins}))assert.equal(sha(readFileSync(source)),expected);
const training=read('output/single-layer-retrain/v1/model/protocol.json');
for(const [source,expected] of Object.entries({...training.sourcePins,...training.dataPins}))assert.equal(sha(readFileSync(source)),expected);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),training.spec.runtimePin);
const manifest=read(resolve(report.modelDirectory,'review-manifest.json'));
for(const [source,expected] of Object.entries(manifest.files))assert.equal(sha(readFileSync(resolve(report.modelDirectory,source))),expected);
const modes=surfaceModes(),worldGroup=mode=>stable([mode.model,mode.ip,mode.op,mode.inormal,mode.onormal]);
const rank=mode=>(bearing({model:mode.model,r:mode.r},'bottom').passed?0:2)
    +(bearing({model:mode.model,r:mode.r},'top').passed?0:1);
const targets=[];
for(const row of report.targets){
    const originalRecord=JSON.parse(gunzipSync(readFileSync(row.recordFile)));
    assert.equal(sha(readFileSync(row.recordFile)),row.recordSHA256);
    assert.deepEqual(originalRecord.label.successfulEffectiveMotionTime_s,row.time_s);
    assert(originalRecord.productionParity.passed&&row.qualification.passed);
    assert.deepEqual(row.qualification.runs.map(run=>run.frequency),[1920,3840,7680]);
    assert(row.qualification.runs.every(run=>run.passed));assert(row.qualification.relativeSpread<=.05);
    assert(row.initialRootLegal&&row.fullSequenceReplayPassed&&row.terminalMKClosurePassed);
    assert(row.steps.every(step=>step.generated&&step.staticLegal&&step.targetRank>=1&&step.targetRank<=step.legalActions));
    const evidence=JSON.parse(gunzipSync(readFileSync(row.rootOnlyProbe.evidenceFile)));
    assert.equal(sha(readFileSync(row.rootOnlyProbe.evidenceFile)),row.rootOnlyProbe.evidenceSHA256);
    assert(evidence.suppliedRoot&&!evidence.suppliedSuffix&&!evidence.teacherGuidanceInScoring);
    const first=evidence.result.events[0],target=first.children.find(child=>child.key===row.steps[0].targetKey);
    assert(target);assert.equal(first.stateKey,evidence.prefixKeys[0]);
    assert.deepEqual(target.score,row.steps[0].targetScore);
    const sorted=[...first.children].sort((a,b)=>b.score.score-a.score.score||a.key.localeCompare(b.key));
    assert.equal(sorted.findIndex(child=>child.key===target.key)+1,row.steps[0].targetRank);
    assert(!first.keptKeys.includes(target.key));assert.equal(first.keptKeys.length,4);
    assert.equal(row.rootOnlyProbe.firstLoss.prefixVisits,2);assert.equal(row.rootOnlyProbe.expanded,1);
    const mode=modes.find(mode=>mode.id===row.originalModeIds[0]);assert(mode);
    const equivalents=modes.filter(other=>worldGroup(other)===worldGroup(mode)).sort((a,b)=>rank(a)-rank(b)||a.id.localeCompare(b.id));
    const winner=equivalents[0];assert(report.unlimitedRootEnumeration.attempts.some(attempt=>attempt.modeId===winner.id));
    const targetAttempt=report.unlimitedRootEnumeration.attempts.find(attempt=>attempt.modeId===mode.id);
    const deduplication={targetModeId:mode.id,targetInput:mode.input,targetOutput:mode.output,
        groupSize:equivalents.length,representativeModeId:winner.id,representativeInput:winner.input,representativeOutput:winner.output,
        representativeRotation:winner.r,targetRotation:mode.r,
        targetExactModeAttemptedEvenWithoutRootCaps:!!targetAttempt,
        yawEquivalentRootAvailableWithoutCaps:row.matchingUnlimitedRootIndices.length>0,
        unconditionalRootRank:row.matchingUnlimitedRootIndices.map(index=>index+1),
        cause:row.matchingUnlimitedRootIndices.length?'root-cap-excludes-equivalent-channel':'world-port-deduplication-collapses-distinct-body-channel-poses'};
    if(!row.matchingUnlimitedRootIndices.length){assert.notEqual(winner.id,mode.id);assert(!targetAttempt);}
    targets.push({physicalKey:row.physicalKey,time_s:row.time_s,bodies:row.bodies,modelSequence:row.originalModels,
        firstActualLoss:row.firstActualLoss,rootDeduplication:deduplication,
        fullReplayPassed:true,firstActionRank:row.steps[0].targetRank,firstActionChoices:row.steps[0].legalActions,beam:4,
        suppliedRootOnlySearchLoss:{prefixVisits:2,expansion:1,targetKey:target.key},
        conditionalRanks:row.steps.map(step=>({prefix:step.prefixVisits,nextModel:step.nextModel,rank:step.targetRank,total:step.legalActions})),
        completedRoutePrediction:row.fullWitnessPrediction,knownRouteTrainingRole:row.trainingRole,
        actualFinalCandidateFilteringReached:false});
}
const ledger=read('output/single-layer-retrain/v1/model/sample-ledger.json'),actionRows=ledger.filter(row=>row.kind==='action');
const depths=rows=>Object.fromEntries([...new Set(rows.map(row=>row.depth))].sort((a,b)=>a-b).map(depth=>[depth,rows.filter(row=>row.depth===depth).length]));
const earlierFinal=read('output/single-layer-retrain/v1/final-summary.json');
const summary={completed:true,diagnosticOnly:true,reportFile:file,reportSHA256:sha(readFileSync(file)),
    sourceSHA256:sha(readFileSync('scripts/audit_known_witness_trace.mjs')),
    actualSearch:{kit:1,selectedRoots:4,availableWorldPortGroups:report.baselineSearch.availableWorldPortRootGroups,
        expanded:256,staticCompleteCandidates:report.baselineSearch.completedCandidates,physicsCandidates:6,
        knownQualifiedRoutes:report.rootCoverage.length,
        knownRoutesExceedingManual:report.rootCoverage.filter(row=>row.time_s>report.manualReferenceTime_s).length,
        exceedingManualWithSelectedEquivalentRoot:report.rootCoverage.filter(row=>row.time_s>report.manualReferenceTime_s&&row.matchingRootIndices.length).length},
    manualTime_s:report.manualReferenceTime_s,actualNewModelBest_s:earlierFinal.manualReference.newModelTime_s,
    allLegalRootCountAfterRemovingCaps:report.unlimitedRootEnumeration.legalRoots,
    targets,actionTrainingCoverage:{allRowsByPrefixDepth:depths(actionRows),fitRowsByPrefixDepth:depths(actionRows.filter(row=>row.role==='fit')),
        fitRowsWithOnlyOnePlacedBlock:actionRows.filter(row=>row.role==='fit'&&row.depth===1).length,
        interpretation:'Absence of opening-depth examples is a coverage gap, not proof that it alone caused all ranking errors.'},
    conclusionsZh:[
        '两条13块1.8417秒方案均能由当前合法动作逐步重放并闭合到MK。',
        '原搜索最早在起点选择阶段排除了这两条完整姿态与通道一致的路线；这一阶段尚未调用GNN动作评分。',
        '12号起点存在于放开数量限制后的候选中；11号对应通道还会被按世界洞口位置的起点去重合并掉。',
        '只补上各自第一块后，未提供后续放法的原GNN搜索均在第一轮剪掉通向该长路线的第二块放法：分别排11/54、8/42，保留名额为4。',
        '已有动作训练样本从2、4、6、8块前缀取样，缺少只有第一块时的动作对照。',
        '对这两条确切路线，最后6条名单不是最早丢失位置；本诊断没有证明最后筛选对其他路线不存在问题。'],
    proposedNextStepZh:'改进起点的姿态与通道覆盖和去重，再保留首步探索机会并补齐开局动作对照；另开从零搜索验证，诊断重放不计为自主超过手搭。',
    limits:['Matching allows rigid yaw and native-ID changes, not arbitrary substitute blocks/channels with untested dynamics.',
        'Supplying a known route prefix or initial root is a diagnostic intervention. It does not constitute autonomous success.',
        'The two full routes are known fit examples. Their completed-route predictions are not an independent generalization result.',
        'Only this kit and these exact successful witnesses were traced. No claim of exhaustive routes, global optimum or sole cause.'],
    audit:{passed:true,allSourceAndInputPinsMatch:true,allOriginalPhysicsAndWeightsUnchanged:true,
        actualSearchEventsIndependentlyChecked:true,fullWitnessReplayAndClosureChecked:true,
        productionRuntimeChanged:false,trainingDataWritten:false,modelPromotionPerformed:false}};
writeFileSync(resolve(directory,'summary.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify({passed:true,actualSearch:summary.actualSearch,actionTrainingCoverage:summary.actionTrainingCoverage,
    targets:targets.map(row=>({physical:row.physicalKey,rank:row.firstActionRank,total:row.firstActionChoices,
        rootCause:row.rootDeduplication.cause,uncappedRootRanks:row.rootDeduplication.unconditionalRootRank}))}));
