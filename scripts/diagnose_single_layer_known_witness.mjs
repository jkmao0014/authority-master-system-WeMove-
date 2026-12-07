// Diagnostic replay only: a known route never seeds an autonomous benchmark.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync,gzipSync} from 'node:zlib';
import {groundSearchContext} from './lib/single-layer-guided-search.mjs';
import {surfaceProposals} from './lib/single-layer-long-sampler.mjs';
import {installBoundedPlanningCache} from './lib/bounded-planning-cache.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {auditRootCoverage,rootFingerprint} from './lib/known-witness-root-audit.mjs';
import {seedPortfolio,LIMITS} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v1.mjs';
import {appendForwardVariants} from '../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {stateKey,decisionInput,nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {createSearchSession} from '../algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs';
import {createFunctionalFrontier} from '../algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read=file=>JSON.parse(readFileSync(file)),base=resolve('output/single-layer-retrain/v1');
const directory=resolve('output/known-long-route-trace/v1');mkdirSync(directory,{recursive:true});
const planningFile=resolve(base,'planning-v2/report.json'),planning=read(planningFile),training=read(resolve(base,'model/protocol.json'));
assert(planning.completed);const raw=planning.protocol.perKitInputs[0];
assert.equal(raw.maxLayers,1);assert.equal(raw.budget,256);assert.equal(raw.beamWidth,4);
const sourceFile=resolve('output/single-layer-long/v3-batch/report.json'),source=read(sourceFile);
const manual=read('output/single-layer-long/v3-coverage/reference-physics/report.json');
const ledger=read(resolve(base,'model/sample-ledger.json'));
const catalog=gunzipSync(readFileSync(resolve(base,'data/long-route-catalog.jsonl.gz'))).toString('utf8').trim().split('\n').map(JSON.parse);
const inventoryKey=o=>stable(Object.fromEntries(Object.entries(o).map(([name,n])=>[name.replace(/\.glb$/,''),n]).filter(([,n])=>n>0)));
const kitCatalog=catalog.filter(row=>inventoryKey(row.input.task.inventory)===inventoryKey(raw.inventory));
const targets=source.rows.filter(row=>row.kit===1&&row.qualification?.passed)
    .sort((a,b)=>b.label.successfulEffectiveMotionTime_s-a.label.successfulEffectiveMotionTime_s||a.physicalKey.localeCompare(b.physicalKey)).slice(0,2);
assert.equal(targets.length,2);assert(targets.every(row=>row.label.successfulEffectiveMotionTime_s>manual.label.successfulEffectiveMotionTime_s));
const sourceFiles=['scripts/diagnose_single_layer_known_witness.mjs','scripts/lib/known-witness-root-audit.mjs',
    'scripts/lib/single-layer-guided-search.mjs','scripts/lib/single-layer-long-sampler.mjs','scripts/lib/bounded-planning-cache.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v1.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs',
    'algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs'];
const pins=Object.fromEntries([...sourceFiles,planningFile,sourceFile,resolve(base,'data/long-route-catalog.jsonl.gz'),
    resolve(base,'model/review-manifest.json')].map(file=>[file,sha(readFileSync(file))]));
for(const [file,hash] of Object.entries({...training.spec.physicsPins,...planning.protocol.sourcePins, ...training.sourcePins, ...training.dataPins}))assert.equal(sha(readFileSync(file)),hash);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),training.spec.runtimePin);
installBoundedPlanningCache();const context=groundSearchContext(raw);
assert.deepEqual(context.portfolio.roots.map(row=>row.modeId),planning.cases[0].arms.new.diagnostics.rootModes);
const rootInputs=context.portfolio.roots.map(row=>staticRoute({plan:row.state},context.input.nativeInventory));
const coverage=auditRootCoverage(kitCatalog,rootInputs).map(row=>({physicalKey:row.physical,time_s:row.time_s,
    bodies:row.totalBodies,firstModel:row.input.entities.find(e=>e.id===row.input.visits[0].entityId).model,
    firstInput:row.input.visits[0].input.portId,firstOutput:row.input.visits[0].output.portId,
    rootFingerprint:row.rootFingerprint,matchingRootIndices:row.matchingRootIndices}));
const report={completed:false,kit:1,input:raw,sourcePins:pins,physicsPins:training.spec.physicsPins,
    modelDirectory:resolve(base,'model'),manualReferenceTime_s:manual.label.successfulEffectiveMotionTime_s,
    baselineSearch:{expanded:256,rootCount:4,candidateCap:6,completedCandidates:planning.cases[0].arms.new.diagnostics.completedCandidates,
        selectedRoots:context.portfolio.roots.map(row=>({modeId:row.modeId,model:row.state.entities[0].model,
            input:row.state.visits[0].input,output:row.state.visits[0].output,kind:row.state.visits[0].kind})),
        availableWorldPortRootGroups:context.portfolio.availableRootModes,attempts:context.portfolio.attempts},
    rootCoverage:coverage,targets:[],
    autonomousBenchmark:false,suppliedWitnessesForDiagnosis:true,trainingDataWritten:false,modelWeightsChanged:false,
    runtimeChanged:false,physicsChanged:false,
    qualifications:['Root matching allows global yaw and native-ID changes while retaining complete body pose and input/output geometry.',
        'Conditional prefix ranks supply a known prefix. They are not autonomous search accuracy or proof of alternative-action failure.',
        'Single-root probes supply ONLY the missing first block/channel, then use the unchanged GNN, original legal actions, frontier and completion rules.',
        'Known suffix keys are observer-only and choose when to stop diagnosis; they never alter action scores, frontier retention or placement rules.',
        'Final six-candidate filtering is downstream of the missing root. An omitted exact witness is not proof that no related variant can be found.']};
const save=()=>writeFileSync(resolve(directory,'report.json'),JSON.stringify(report,null,2)+'\n');save();
console.log(JSON.stringify({stage:'root-coverage',knownKitRoutes:coverage.length,
    exceedingManual:coverage.filter(row=>row.time_s>report.manualReferenceTime_s).length,
    coveredRoots:coverage.filter(row=>row.matchingRootIndices.length).length}));

// Remove the two numerical root caps only in this diagnostic enumeration.
// Geometry deduplication, static legality and ordering remain original.
const expandedPortfolio=seedPortfolio(raw,1,context.modes,{...LIMITS,
    rootModeAttemptsPerLayer:context.modes.length,rootsPerLayer:context.modes.length});
const expandedInputs=expandedPortfolio.roots.map(row=>staticRoute({plan:row.state},context.input.nativeInventory));
report.unlimitedRootEnumeration={autonomousRun:false,attempted:expandedPortfolio.attempts.length,
    legalRoots:expandedPortfolio.roots.length,attempts:expandedPortfolio.attempts,
    roots:expandedPortfolio.roots.map((row,index)=>({index,modeId:row.modeId,rootFingerprint:rootFingerprint(expandedInputs[index])}))};save();
const scorerErrors=[];const scorer=await offlineScorer(resolve(base,'model'),undefined,text=>scorerErrors.push(text));
try{
    for(const target of targets){
        const plan=target.entry.static.plan,inventory=context.input.nativeInventory;
        const observedInput=staticRoute(target.entry.static,inventory);const targetPhysical=physicalKey(observedInput);
        assert.equal(targetPhysical,target.physicalKey);assert.equal(target.modeIds.length,plan.visits.length-1);
        const row={physicalKey:targetPhysical,time_s:target.label.successfulEffectiveMotionTime_s,bodies:plan.entities.length,
            sourceFile,recordFile:target.file,recordSHA256:sha(readFileSync(target.file)),qualification:target.qualification,
            sourceRecordParity:target.productionParity,trainingRole:ledger.find(row=>row.physical===targetPhysical)?.role??null,
            rootFingerprint:rootFingerprint(observedInput),originalModeIds:target.modeIds,
            originalModels:plan.visits.map(visit=>plan.entities.find(entity=>entity.id===visit.id).model),steps:[]};
        const coverageRow=coverage.find(item=>item.physicalKey===targetPhysical);assert(coverageRow);
        row.matchingActualRootIndices=coverageRow.matchingRootIndices;
        row.matchingUnlimitedRootIndices=expandedInputs.flatMap((input,index)=>rootFingerprint(input)===row.rootFingerprint?[index]:[]);
        row.firstActualLoss={stage:row.matchingActualRootIndices.length?'root-covered':'root-not-selected',prefixVisits:1,
            beforeAnyGNNActionScore:!row.matchingActualRootIndices.length,finalCandidateFilteringReached:!!row.matchingActualRootIndices.length};
        const firstVisit=plan.visits[0],firstEntity=plan.entities.find(entity=>entity.id===firstVisit.id);
        const empty={inventory,entities:[],visits:[]},mode=context.modes.find(mode=>mode.id===target.modeIds[0]);assert(mode);
        const proposal={modeId:mode.id,entity:firstEntity,visit:firstVisit,alreadyPlaced:false};
        const rootVariants=appendForwardVariants(empty,proposal,context.modes,{maximumVariants:1,maximumSupportPops:1});assert(rootVariants.length);
        let current=rootVariants[0].state;row.initialRootLegal=true;
        assert.equal(rootFingerprint(staticRoute({plan:current},inventory)),row.rootFingerprint);
        const prefixStates=[current],prefixKeys=[stateKey(current)];
        for(let index=1;index<target.modeIds.length;index++){
            const targetVisit=plan.visits[index],ids=new Set(plan.visits.slice(0,index+1).map(visit=>visit.id));
            const expected={inventory,entities:plan.entities.filter(entity=>ids.has(entity.id)),visits:plan.visits.slice(0,index+1)};
            const expectedKey=stateKey(expected),proposals=surfaceProposals(current,context.area,context.modes),legal=new Map();
            for(const p of proposals){const child=context.append(current,p);if(child){const key=stateKey(child.state);if(!legal.has(key))legal.set(key,{...child,key});}}
            const next=legal.get(expectedKey);assert(next,'Known valid next placement must remain generated and statically legal');
            assert.equal(next.modeId,target.modeIds[index]);
            const children=[...legal.values()],scores=await scorer.score(children.map(child=>({kind:'action',input:decisionInput(current,child.action)})));
            const ranked=children.map((child,i)=>({key:child.key,modeId:child.modeId,nextModel:child.state.entities.find(e=>e.id===child.action.visit.id).model,
                score:scores[i]})).sort((a,b)=>b.score.score-a.score.score||a.key.localeCompare(b.key));
            row.steps.push({prefixVisits:index,nextModel:plan.entities.find(entity=>entity.id===targetVisit.id).model,
                targetKey:expectedKey,generated:true,staticLegal:true,legalActions:ranked.length,
                targetRank:ranked.findIndex(item=>item.key===expectedKey)+1,beam:raw.beamWidth,
                localTopFour:ranked.slice(0,raw.beamWidth),targetScore:ranked.find(item=>item.key===expectedKey).score,ranked});
            current=next.state;prefixStates.push(current);prefixKeys.push(expectedKey);
            console.log(JSON.stringify({stage:'conditional-prefix',target:targetPhysical.slice(0,8),prefix:index,
                rank:row.steps.at(-1).targetRank,total:ranked.length}));
        }
        const completion=context.finish(current);assert(completion);
        assert.equal(physicalKey(staticRoute(completion,inventory)),targetPhysical);
        assert.equal(nativeKey(completion.plan),nativeKey(plan));row.fullSequenceReplayPassed=true;row.terminalMKClosurePassed=true;
        row.fullWitnessPrediction=(await scorer.score([{kind:'route',input:staticRoute(completion,inventory)}]))[0];
        row.lastSixCandidateStage={reachedInActualSearch:row.matchingActualRootIndices.length>0,
            reason:row.matchingActualRootIndices.length?'further-autonomous-trace-required':'Exact witness cannot be archived from the original selected roots; final-six retention cannot be its first loss.'};
        // Conditional root-only intervention: no later prefix or action is supplied.
        const originalFrontier=createFunctionalFrontier(raw.beamWidth),watched=new Map(prefixKeys.map((key,index)=>[key,index])),taken=[],retentions=[];
        let firstLoss=null,completeArchived=false;
        const policy={summary:originalFrontier.summary,take(nodes){const value=originalFrontier.take(nodes);taken.push(value.key);return value;},
            retain(nodes){const retained=originalFrontier.retain(nodes),retainedKeys=new Set(retained.map(node=>node.key));
                const dropped=nodes.filter(node=>watched.has(node.key)&&watched.get(node.key)>0&&watched.get(node.key)<prefixKeys.length-1&&!retainedKeys.has(node.key));
                for(const node of dropped)if(!firstLoss)firstLoss={stage:'beam-pruned',expansion:taken.length,
                    prefixVisits:watched.get(node.key)+1,key:node.key,score:node.priority,
                    competingSameCount:nodes.filter(other=>other.state.entities.length===node.state.entities.length)
                        .map(other=>({key:other.key,score:other.priority,kept:retainedKeys.has(other.key)})).sort((a,b)=>b.score-a.score||a.key.localeCompare(b.key))};
                retentions.push({expansion:taken.length,keptKeys:[...retainedKeys]});return retained;}};
        const dependencies={frontierPolicy:policy,selectModes:proposals=>proposals,
            align:state=>surfaceProposals(state,context.area,context.modes),
            append:(state,proposal)=>{const child=context.append(state,proposal);return child?[child]:[];},
            finish:state=>{const value=context.finish(state);if(value&&nativeKey(value.plan)===nativeKey(plan))completeArchived=true;return value;}};
        const session=createSearchSession(prefixStates[0],context.kit,context.modes,{arm:'gnn',score:scorer.score,
            budget:{...LIMITS,expansions:64,beam:raw.beamWidth,candidateLimit:6},dependencies});
        while(session.hasFrontier()&&session.expanded()<64&&!firstLoss&&!completeArchived)await session.advance(1);
        const result=await session.result(),file=resolve(directory,'root-only-probe-'+targetPhysical+'.json.gz');
        writeFileSync(file,gzipSync(JSON.stringify({scope:'Diagnostic supplied-root search, NOT autonomous benchmark',
            suppliedRoot:true,suppliedSuffix:false,teacherGuidanceInScoring:false,stopAfterObservedLoss:true,
            prefixKeys,firstLoss,completeArchived,retentions,result})));
        row.rootOnlyProbe={suppliedRoot:true,suppliedSuffix:false,autonomousBenchmark:false,
            expanded:session.expanded(),firstLoss,completeArchived,evidenceFile:file,evidenceSHA256:sha(readFileSync(file))};
        report.targets.push(row);save();console.log(JSON.stringify({stage:'target-complete',key:targetPhysical,
            firstActualLoss:row.firstActualLoss,rootOnlyLoss:firstLoss&&{prefixVisits:firstLoss.prefixVisits,expansion:firstLoss.expansion}}));
    }
}finally{scorer.close();writeFileSync(resolve(directory,'scorer-stderr.log'),scorerErrors.join(''));}
for(const [file,hash] of Object.entries({...pins,...training.spec.physicsPins,...training.sourcePins,...training.dataPins}))assert.equal(sha(readFileSync(file)),hash);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),training.spec.runtimePin);
const manifest=read(resolve(base,'model/review-manifest.json'));for(const [file,hash] of Object.entries(manifest.files))assert.equal(sha(readFileSync(resolve(base,'model',file))),hash);
report.completed=true;report.audit={passed:true,physicsUnchanged:true,runtimeUnchanged:true,weightsUnchanged:true,
    sourceAndInputPinsUnchanged:true,allSelectedWitnessPrefixesGeneratedAndLegal:report.targets.every(row=>row.fullSequenceReplayPassed),
    allTerminalClosuresMatchOriginal:true,noFutureSuffixInputsToGNN:true};save();
console.log(JSON.stringify({completed:true,directory,coverage:{known:coverage.length,
    exceedingManual:coverage.filter(row=>row.time_s>report.manualReferenceTime_s).length,
    exceedingManualWithActualRoot:coverage.filter(row=>row.time_s>report.manualReferenceTime_s&&row.matchingRootIndices.length).length},
    targets:report.targets.map(row=>({physical:row.physicalKey,initialLoss:row.firstActualLoss,
        fullReplay:row.fullSequenceReplayPassed,rootOnlyProbe:row.rootOnlyProbe,conditionalRanks:row.steps.map(step=>step.targetRank)}))}));
