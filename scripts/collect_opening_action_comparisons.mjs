import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {Worker} from 'node:worker_threads';
import {openingRootContext} from './lib/single-layer-opening-search-v2.mjs';
import {createActionRollouts,canonicalState,actionRecord,fixedPrefix} from './lib/single-layer-action-rollouts.mjs';
import {actionTargets,comparisonPairs,completionOutcome} from './lib/action-comparison-labels.mjs';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {installBoundedPlanningCache} from './lib/bounded-planning-cache.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {decisionInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file)),directory=resolve('output/opening-actions/v1');
mkdirSync(resolve(directory,'records'),{recursive:true});
const base=resolve('output/single-layer-retrain/v1'),training=read(resolve(base,'model/protocol.json'));
const baseline=read(resolve(base,'planning-v2/report.json')),oldBank=read('output/single-layer-actions/v1/state-bank.json');
const protectedPrefixes=new Set(oldBank.protectedPrefixes),protectedFamilies=new Set(oldBank.protectedFamilies);
const sources=['scripts/collect_opening_action_comparisons.mjs','scripts/lib/single-layer-opening-search-v2.mjs',
    'scripts/lib/opening-exploration-frontier.mjs','scripts/lib/single-layer-action-rollouts.mjs',
    'scripts/lib/action-comparison-labels.mjs','scripts/lib/single-layer-physics-worker.mjs','scripts/lib/single-layer-action-failure-clock-worker.mjs'];
const config={version:'native-opening-fixed-action-probes-v1',statesPerKit:2,kits:12,prefixDepth:1,actionsPerState:4,
    continuationSlots:['immediate-MK','long12','long13'],longTargets:[12,13],longAttemptsPerSlot:128,
    seed:'20261120:opening-actions-v1',physicsPins:training.spec.physicsPins,runtimePin:training.spec.runtimePin,
    model:resolve(base,'model'),modelManifestPin:sha(readFileSync(resolve(base,'model/review-manifest.json'))),
    sourcePins:Object.fromEntries(sources.map(file=>[file,sha(readFileSync(file))])),
    supervisedDataSplit:'unassigned-must-recompute-grouped-split-with-existing-data',modelRetrained:false,
    sourceWitnessesUsed:false,manualReferencesExcluded:true,
    semantics:'Fixed first block and chosen second action, same short/long12/long13 policies for all nonterminal actions. Physical labels describe sampled complete plans and best observed successful continuation, never optimal Q or global action infeasibility.'};
const configKey=sha(stable(config)),file=resolve(directory,'report.json');
for(const [path,hash] of Object.entries(config.physicsPins))assert.equal(sha(readFileSync(path)),hash);
installBoundedPlanningCache();
const bank=[],uses=new Map(),usedStates=new Set(),samplers=[];
for(let kit=1;kit<=12;kit++){
    const input=baseline.protocol.perKitInputs[kit-1],ctx=openingRootContext(input);
    const sampler=createActionRollouts(input);samplers.push({ctx,sampler});
    const chosenModels=new Set();
    for(let slot=0;slot<2;slot++){
        const choices=ctx.roots.filter(root=>!chosenModels.has(root.state.entities[0].model))
            .map(root=>{const state=canonicalState(root.state),geometry=physicalKey(state),model=root.state.entities[0].model;
                return {root,state,geometry,model,channel:model+':'+root.state.visits[0].input+':'+root.state.visits[0].output};})
            .filter(row=>!protectedPrefixes.has(row.geometry)&&!usedStates.has(sha(stable(row.state))))
            .sort((a,b)=>(uses.get(a.model)??0)-(uses.get(b.model)??0)
                ||(uses.get(a.channel)??0)-(uses.get(b.channel)??0)
                ||sha(config.seed+':'+kit+':'+slot+':'+a.root.modeId).localeCompare(sha(config.seed+':'+kit+':'+slot+':'+b.root.modeId)));
        const chosen=choices[0];assert(chosen);uses.set(chosen.model,(uses.get(chosen.model)??0)+1);uses.set(chosen.channel,(uses.get(chosen.channel)??0)+1);
        chosenModels.add(chosen.model);const stateKey=sha(stable(chosen.state));usedStates.add(stateKey);
        bank.push({id:bank.length,kit,slot,prefixDepth:1,rawPrefix:chosen.root.state,state:chosen.state,stateKey,
            geometryStateKey:chosen.geometry,rootModeId:chosen.root.modeId});
    }
}
assert.equal(bank.length,24);writeFileSync(resolve(directory,'state-bank.json'),JSON.stringify({configKey,states:bank},null,2)+'\n');
const report=existsSync(file)?read(file):{config,configKey,completed:false,nextContext:0,contexts:[],jobs:[]};
assert.equal(report.configKey,configKey);
const save=()=>writeFileSync(file,JSON.stringify(report,null,2)+'\n');save();
const byKey=new Map(report.jobs.map(job=>[job.simulationKey,job.id])),queue=report.jobs.filter(job=>job.status==='pending');
const errors=[],scorer=await offlineScorer(config.model,undefined,text=>errors.push(text));
function enqueue(completion,fixed){
    if(!completion?.candidate)return {jobId:null,reason:completion?.reason??'bounded-search-no-witness'};
    if(protectedFamilies.has(completion.familyKey))return {jobId:null,reason:'protected-reference-family'};
    fixedPrefix(completion.candidate.plan,fixed);
    const entry={static:{geometryFamily:'rendered-pose3d',plan:completion.candidate.plan,scheme:completion.candidate.scheme}};
    const key=sha(stable(entry.static));let id=byKey.get(key);
    if(id==null){id=report.jobs.length;byKey.set(key,id);entry.candidateId='opening-action-'+key.slice(0,24);
        const job={id,simulationKey:key,physicalKey:completion.physicalKey,familyKey:completion.familyKey,counts:completion.counts,
            entry,status:'pending',file:resolve(directory,'records',key+'.json.gz')};report.jobs.push(job);queue.push(job);}
    return {jobId:id,attempts:completion.attempts??0,targetReached:completion.targetReached??null};
}
async function prepare(item){
    const {ctx,sampler}=samplers[item.kit-1],state=item.rawPrefix;
    const legal=new Map();for(const p of sampler.proposals(state)){const child=ctx.append(state,p);if(!child)continue;
        const decision=actionRecord(state,child.state);if(!legal.has(decision.geometryActionKey))legal.set(decision.geometryActionKey,{...child,decision,proposal:p});}
    const children=[...legal.values()],scores=await scorer.score(children.map(child=>({kind:'action',input:decisionInput(state,child.action)})));
    const ranked=children.map((child,i)=>({...child,gnnScore:scores[i]})).sort((a,b)=>b.gnnScore.score-a.gnnScore.score||a.decision.geometryActionKey.localeCompare(b.decision.geometryActionKey));
    const actions=[],chosen=new Set();
    function add(child,role,terminal=null){const features=child.decision??actionRecord(state,child.state);
        if(chosen.has(features.geometryActionKey))return false;chosen.add(features.geometryActionKey);
        actions.push({id:actions.length,role,terminal:!!terminal,fixedChild:child.state,decision:features,terminalCompletion:terminal,
            gnnScoreForSamplingOnly:child.gnnScore??null});return true;}
    const terminal=sampler.finish(state);if(terminal)add({state:{inventory:state.inventory,entities:terminal.candidate.plan.entities,visits:terminal.candidate.plan.visits}},'finish-now',terminal);
    assert(ranked.length);add(ranked[0],'frozen-model-top-action');
    const alternatives=ranked.slice(1).sort((a,b)=>sha(config.seed+':'+item.stateKey+':'+a.decision.geometryActionKey)
        .localeCompare(sha(config.seed+':'+item.stateKey+':'+b.decision.geometryActionKey)));
    while(actions.length<4){
        const usedModels=new Set(actions.filter(a=>!a.terminal).map(a=>a.fixedChild.entities.find(e=>e.id===a.fixedChild.visits.at(-1).id).model));
        alternatives.sort((a,b)=>Number(usedModels.has(a.proposal.entity.model))-Number(usedModels.has(b.proposal.entity.model)));
        const next=alternatives.shift();assert(next);add(next,'seeded-model-diverse-alternative');
    }
    for(const action of actions){
        if(action.terminal)action.rollouts=[{slot:0,kind:'terminal',...enqueue(action.terminalCompletion,action.fixedChild)}];
        else{
            action.rollouts=[{slot:0,kind:'immediate-MK',...enqueue(sampler.finish(action.fixedChild),action.fixedChild)}];
            for(const [index,target] of config.longTargets.entries()){
                const seed=Number.parseInt(sha(config.seed+':long:'+item.stateKey+':'+index).slice(0,8),16);
                const completed=sampler.longCompletion(action.fixedChild,{seed,desiredBodies:target,maximumAttempts:128});
                action.rollouts.push({slot:index+1,kind:'bounded-long',seed,desiredBodies:target,maximumAttempts:128,...enqueue(completed,action.fixedChild)});
            }
        }
        delete action.terminalCompletion;
    }
    report.contexts.push({...item,actions,coverage:{allLegalActions:ranked.length,selectedActions:actions.length,exhaustive:false},
        suppliedFutureWitness:false});save();console.log(JSON.stringify({phase:'prepared',contexts:report.contexts.length,jobs:report.jobs.length}));
}
let preparing=null;
async function nextJob(){
    while(!queue.length){
        if(preparing){await preparing;continue;}
        if(report.nextContext>=bank.length)return null;
        const item=bank[report.nextContext++];preparing=prepare(item);
        try{await preparing;}finally{preparing=null;}
    }return queue.shift();
}
const workers=Array.from({length:2},()=>new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)));
try{
    await Promise.all(workers.map(worker=>new Promise((done,fail)=>{
        async function dispatch(){try{const job=await nextJob();if(!job){done();return;}
            worker.postMessage({...job,physicsPins:config.physicsPins,existingFile:existsSync(job.file)?job.file:undefined});}catch(error){fail(error);}}
        worker.on('error',fail);worker.on('message',value=>{if(value.error){fail(Error(value.error));return;}
            Object.assign(report.jobs[value.id],value,{status:'checked'});save();dispatch();});dispatch();
    })));
}finally{for(const worker of workers)await worker.terminate();scorer.close();writeFileSync(resolve(directory,'scorer.log'),errors.join(''));}
assert.equal(report.contexts.length,24);assert(report.jobs.every(job=>job.status==='checked'));
const failures=report.jobs.filter(job=>job.label.status==='failure'&&!job.failureQualification);
const failureWorkers=Array.from({length:2},()=>new Worker(new URL('./lib/single-layer-action-failure-clock-worker.mjs',import.meta.url)));
try{await Promise.all(failureWorkers.map(worker=>new Promise((done,fail)=>{
    const dispatch=()=>{const job=failures.shift();if(!job){done();return;}worker.postMessage({id:job.id,file:job.file});};
    worker.on('error',fail);worker.on('message',value=>{if(value.error){fail(Error(value.error));return;}
        report.jobs[value.id].failureQualification=value.failureQualification;save();dispatch();});dispatch();
})));}finally{for(const worker of failureWorkers)await worker.terminate();}
const actionExamples=[],rankedPairs=[],unresolvedPairs=[];
for(const context of report.contexts){
    context.actions.forEach(action=>{action.targets=actionTargets(action,report.jobs);
        const eligible=action.rollouts.map(row=>row.jobId).filter(id=>id!=null),unique=[...new Set(eligible)];
        const outcomes=unique.map(id=>completionOutcome(report.jobs[id])).filter(outcome=>outcome.classificationMask);
        actionExamples.push({id:'opening:'+context.id+':'+action.id,contextId:context.id,kit:context.kit,prefixDepth:1,
            stateKey:context.stateKey,geometryStateKey:context.geometryStateKey,geometryActionKey:action.decision.geometryActionKey,
            features:{state:action.decision.state,action:action.decision.action},targets:action.targets,
            sampledSuccessFrequency:outcomes.length?outcomes.reduce((sum,row)=>sum+row.captureLabel,0)/outcomes.length:null,
            classificationMask:outcomes.length>0,physicalCompletionKeys:unique.map(id=>report.jobs[id].physicalKey),
            completionFamilyKeys:unique.map(id=>report.jobs[id].familyKey),split:'unassigned',requiresGroupedMerge:true,
            targetMeaning:config.semantics});});
    const pairs=comparisonPairs(context,context.actions.map(action=>action.targets),.02);
    for(const row of pairs.ranked)rankedPairs.push({...row,winnerInputKey:'opening:'+context.id+':'+row.winnerActionId,
        loserInputKey:'opening:'+context.id+':'+row.loserActionId,split:'unassigned'});
    unresolvedPairs.push(...pairs.unresolved);
}
const complete=[];
for(const job of report.jobs){
    const owner=report.contexts.find(context=>context.actions.some(action=>action.rollouts.some(row=>row.jobId===job.id)));assert(owner);
    const input=staticRoute(job.entry.static,owner.rawPrefix.inventory);input.task.maxLayers=1;
    complete.push({id:job.id,physicalKey:job.physicalKey,familyKey:job.familyKey,features:{completeLayout:input},label:completionOutcome(job),split:'unassigned'});
}
const writeRows=(name,rows)=>writeFileSync(resolve(directory,name),gzipSync(rows.map(row=>JSON.stringify(row)).join('\n')+'\n'));
writeRows('state-action-examples.jsonl.gz',actionExamples);writeRows('complete-plan-outcomes.jsonl.gz',complete);
writeRows('reliable-time-ranking-pairs.jsonl.gz',rankedPairs);writeRows('unresolved-pairs.jsonl.gz',unresolvedPairs);
report.completed=true;report.summary={contexts:24,actions:actionExamples.length,uniquePhysicsJobs:report.jobs.length,
    qualifiedSuccesses:report.jobs.filter(job=>job.qualification?.passed).length,
    stableCompletePlanFailures:report.jobs.filter(job=>job.failureQualification?.passed).length,
    unresolved:report.jobs.filter(job=>!job.qualification?.passed&&!job.failureQualification?.passed).length,
    actionsWithObservedSuccessfulTime:actionExamples.filter(row=>row.targets.observedTimeRegressionMask).length,
    reliablePairs:rankedPairs.length,qualifiedLongPlans:report.jobs.filter(job=>job.qualification?.passed&&job.counts.functionalEntities>=10).length,
    modelRetrained:false,split:'unassigned'};
for(const [path,hash] of Object.entries({...config.physicsPins,...config.sourcePins}))assert.equal(sha(readFileSync(path)),hash);
assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),config.runtimePin);
save();console.log(JSON.stringify({completed:true,summary:report.summary}));
