import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,existsSync,copyFileSync} from 'node:fs';
import {resolve,basename} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {Worker} from 'node:worker_threads';
import {prefixState,canonicalState,actionRecord,createActionRollouts,fixedPrefix,VERSION} from './lib/single-layer-action-rollouts.mjs';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file)),directory=resolve('output/single-layer-actions/v1');
mkdirSync(resolve(directory,'records'),{recursive:true});mkdirSync(resolve(directory,'source'),{recursive:true});
const baseline=read('output/gnn-all-actions/v1/report.json');
const priorFiles=['output/single-layer-long/v2-batch/report.json','output/single-layer-long/v3-batch/report.json'];
const priors=priorFiles.map(read),physicsPins=priors[0].config.physicsPins,samplingWeights=priors[0].config.samplingWeights;
for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
const config={version:VERSION,prefixDepths:[2,4,6,8],maximumActionsPerState:4,continuationProbeSlots:2,
    longDesiredBodiesByStage:[12,13,12,13],maximumLongSearchAttempts:128,workers:6,
    seedPrefix:'20261119:single-layer-action-contrast-v1',clockFrequencies:[1920,3840,7680],maximumRelativeTimeSpread:.05,
    robustPairMargin_s:.02,samplingWeights,physicsPins,runtimePin:sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),
    sourcePins:Object.fromEntries(priorFiles.map(file=>[file,sha(readFileSync(file))])),
    generatorSHA256:sha(readFileSync('scripts/lib/single-layer-action-rollouts.mjs')),
    protocol:'Same placed prefix, real inventory and selected first action. Every nonterminal action gets one immediate MK closure probe and one independently seeded bounded long completion under the same per-state target and node budget. A terminal action has one unique deterministic completion. Source witness is retained separately, excluded from standardized ranking targets. No generated failure is a proof that the first action is infeasible.',
    gnnCalls:0,modelRetrained:false,formalTrainingDataWritten:false,split:'unassigned'};
const configKey=sha(stable(config));
for(const file of ['scripts/collect_single_layer_action_comparisons.mjs','scripts/lib/single-layer-action-rollouts.mjs',
    'scripts/lib/single-layer-long-sampler.mjs','scripts/lib/single-layer-clock-check.mjs','scripts/lib/single-layer-physics-worker.mjs'])
    copyFileSync(file,resolve(directory,'source',basename(file)));
installExactQueryCache();const samplers=baseline.kits.map(kit=>createActionRollouts(kit.input,{samplingWeights}));
const sourceRows=priors.flatMap(report=>report.rows.filter(row=>row.qualification?.passed));
const referencePlans=[JSON.parse(gunzipSync(readFileSync('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz'))).entry.static.plan,
    JSON.parse(gunzipSync(readFileSync('output/single-layer-long/v3-coverage/blind-search/autonomous-candidate.json.gz'))).entry.static.plan];
const protectedPrefixes=new Set(),protectedFamilies=new Set();
for(const plan of referencePlans){
    protectedFamilies.add(pathFamily(plan,samplers[0].inventory));
    for(let depth=1;depth<plan.visits.length;depth++)protectedPrefixes.add(physicalKey(canonicalState(prefixState(plan,depth,samplers[0].inventory))));
}
const admissibleSources=sourceRows.filter(row=>{
    const plan=row.entry.static.plan,inventory=samplers[row.kit-1].inventory;
    if(protectedFamilies.has(row.familyKey))return false;
    for(let depth=1;depth<plan.visits.length;depth++)if(protectedPrefixes.has(physicalKey(canonicalState(prefixState(plan,depth,inventory)))))return false;
    return true;
});
const bank=[],usedSources=new Set(),stateKeys=new Set();
for(let kit=1;kit<=12;kit++)for(const [stage,depth] of config.prefixDepths.entries()){
    const choices=admissibleSources.filter(row=>row.compatibleKits.includes(kit)&&row.entry.static.plan.visits.length>depth+1)
        .sort((a,b)=>Number(usedSources.has(a.physicalKey))-Number(usedSources.has(b.physicalKey))
            ||Number(b.kit===kit)-Number(a.kit===kit)
            ||sha(config.seedPrefix+':source:'+kit+':'+depth+':'+a.physicalKey).localeCompare(sha(config.seedPrefix+':source:'+kit+':'+depth+':'+b.physicalKey)));
    assert(choices.length,'No reference-isolated successful source for kit '+kit);
    let selected;
    for(const source of choices){
        const raw=prefixState(source.entry.static.plan,depth,samplers[kit-1].inventory),state=canonicalState(raw),stateKey=sha(stable(state));
        if(stateKeys.has(stateKey))continue;
        const visit=source.entry.static.plan.visits[depth],body=source.entry.static.plan.entities.find(e=>e.id===visit.id);
        selected={id:bank.length,kit,stage,depth,raw,state,stateKey,geometryStateKey:physicalKey(state),
            anchor:{body,visit},source:{physicalKey:source.physicalKey,familyKey:source.familyKey,recordFile:source.file,
                successfulTime_s:source.label.successfulEffectiveMotionTime_s,role:'known successful witness only; excluded from standardized ranking targets'}};
        stateKeys.add(stateKey);usedSources.add(source.physicalKey);break;
    }
    assert(selected,'Repeated state exhausted kit '+kit);bank.push(selected);
}
assert.equal(bank.length,48);assert(bank.every(item=>!protectedPrefixes.has(item.geometryStateKey)));
writeFileSync(resolve(directory,'state-bank.json'),JSON.stringify({configKey,states:bank,sourceLayoutsAvailable:sourceRows.length,
    referenceIsolatedSourceLayouts:admissibleSources.length,protectedPrefixes:[...protectedPrefixes],protectedFamilies:[...protectedFamilies]},null,2)+'\n');
let report=existsSync(resolve(directory,'report.json'))?read(resolve(directory,'report.json')):
    {config,configKey,bankSHA256:sha(stable(bank)),started:new Date().toISOString(),completed:false,nextContext:0,contexts:[],jobs:[]};
assert.equal(report.configKey,configKey);assert.equal(report.bankSHA256,sha(stable(bank)));
const bySimulation=new Map(report.jobs.map(job=>[job.simulationKey,job.id]));
const queue=report.jobs.filter(job=>job.status==='pending').map(job=>job.id);
function snapshot(){
    report.preparedStates=report.contexts.length;report.checkedJobs=report.jobs.filter(job=>job.status==='checked').length;
    report.defaultSuccesses=report.jobs.filter(job=>job.label?.status==='success').length;
    report.threeClockSuccesses=report.jobs.filter(job=>job.qualification?.passed).length;
    report.updated=new Date().toISOString();writeFileSync(resolve(directory,'report.json'),JSON.stringify(report,null,2)+'\n');
}
function enqueue(completed,fixedChild){
    if(!completed?.candidate)return {jobId:null,reason:completed?.reason??'no-static-closure-witness',actionFeasibility:null};
    fixedPrefix(completed.candidate.plan,fixedChild);
    if(protectedFamilies.has(completed.familyKey))return {jobId:null,reason:'protected-reference-family-held-out',actionFeasibility:null};
    const entry={static:{geometryFamily:'rendered-pose3d',plan:completed.candidate.plan,scheme:completed.candidate.scheme}};
    const simulationKey=sha(stable(entry.static));
    let id=bySimulation.get(simulationKey);
    if(id==null){
        id=report.jobs.length;bySimulation.set(simulationKey,id);entry.candidateId='action-probe-'+simulationKey.slice(0,24);
        report.jobs.push({id,simulationKey,physicalKey:completed.physicalKey,familyKey:completed.familyKey,counts:completed.counts,
            entry,status:'pending',file:resolve(directory,'records',simulationKey+'.json.gz')});queue.push(id);
    }
    return {jobId:id,reason:null,targetReached:completed.targetReached??null,attempts:completed.attempts??0};
}
function prepare(item){
    const sampler=samplers[item.kit-1],state=item.raw,raw=sampler.proposals(state),actions=[],seenActions=new Set();let staticChecked=0,staticAccepted=0;
    function add(child,role,terminalCandidate=null){
        const decision=actionRecord(state,child),geometryKey=decision.geometryActionKey;
        if(seenActions.has(geometryKey))return false;seenActions.add(geometryKey);
        actions.push({id:actions.length,role,terminal:!!terminalCandidate,decision,fixedChild:child,terminalCandidate});return true;
    }
    const terminal=sampler.finish(state);
    if(terminal)add({inventory:state.inventory,entities:terminal.candidate.plan.entities,visits:terminal.candidate.plan.visits},'finish-now',terminal);
    const anchor=raw.find(p=>p.entity.model===item.anchor.body.model&&stable(p.entity.r)===stable(item.anchor.body.r)
        &&stable(p.entity.center_mm)===stable(item.anchor.body.center_mm)&&p.visit.input===item.anchor.visit.input&&p.visit.output===item.anchor.visit.output);
    assert(anchor,'Known source action missing from original channel proposals');staticChecked++;
    const anchored=sampler.append(state,anchor);assert(anchored,'Known successful source action rejected statically');staticAccepted++;
    assert(add(anchored.state,'source-next-action'));
    const anchorMode=sampler.modes.find(mode=>mode.id===anchor.modeId);
    const alternatives=raw.filter(p=>p!==anchor).map(p=>({p,mode:sampler.modes.find(mode=>mode.id===p.modeId),
        tie:sha(config.seedPrefix+':alternative:'+item.stateKey+':'+p.modeId)}));
    while(actions.length<config.maximumActionsPerState){
        const chosenDirections=new Set(actions.filter(a=>!a.terminal).map(a=>{
            const visit=a.fixedChild.visits.at(-1);return sampler.modes.find(m=>m.model===a.fixedChild.entities.find(e=>e.id===visit.id).model
                &&m.input===visit.input&&m.output===visit.output&&stable(m.r)===stable(a.fixedChild.entities.find(e=>e.id===visit.id).r))?.onormal.join(',');
        }));
        alternatives.sort((a,b)=>Number(chosenDirections.has(a.mode.onormal.join(',')))-Number(chosenDirections.has(b.mode.onormal.join(',')))
            ||Number(a.p.entity.model===anchor.entity.model)-Number(b.p.entity.model===anchor.entity.model)||a.tie.localeCompare(b.tie));
        let added=false;
        while(alternatives.length){
            const {p}=alternatives.shift();staticChecked++;const appended=sampler.append(state,p);
            if(!appended)continue;staticAccepted++;if(add(appended.state,'alternative-current-legal-action')){added=true;break;}
        }
        if(!added)break;
    }
    assert(actions.length>=3,'Insufficient distinct statically legal actions');
    const desiredBodies=config.longDesiredBodiesByStage[item.stage],seed=Number.parseInt(sha(config.seedPrefix+':long:'+item.stateKey).slice(0,8),16);
    for(const action of actions){
        if(action.terminal){
            const probe=enqueue(action.terminalCandidate,action.fixedChild);
            action.rollouts=[{slot:0,kind:'terminal-deterministic',...probe},{slot:1,kind:'terminal-deterministic-alias',...probe,notIndependent:true}];
        }else{
            const short=sampler.finish(action.fixedChild);
            const long=sampler.longCompletion(action.fixedChild,{seed,desiredBodies,maximumAttempts:config.maximumLongSearchAttempts});
            action.rollouts=[{slot:0,kind:'immediate-MK-probe',...enqueue(short,action.fixedChild)},
                {slot:1,kind:'bounded-long-completion',seed,desiredBodies,maximumAttempts:config.maximumLongSearchAttempts,...enqueue(long,action.fixedChild)}];
        }
        action.knownSourceWitness=action.role==='source-next-action'?item.source:null;
        delete action.terminalCandidate;
    }
    const context={id:item.id,kit:item.kit,stage:item.stage,prefixDepth:item.depth,state:item.state,stateKey:item.stateKey,
        geometryStateKey:item.geometryStateKey,source:item.source,rawPrefix:item.raw,actions,
        coverage:{rawAlignedProposals:raw.length,staticallyChecked:staticChecked,staticallyAccepted:staticAccepted,
            selectedActions:actions.length,exhaustive:false,uncheckedProposalsAreNotNegativeExamples:true},
        rolloutProtocol:{desiredBodies,longSearchAttempts:config.maximumLongSearchAttempts,seed,gnnCalls:0,sourceSuffixUsed:false}};
    report.contexts.push(context);snapshot();
    console.log(JSON.stringify({phase:'prepared-state',states:report.contexts.length,kit:item.kit,depth:item.depth,actions:actions.length,uniqueJobs:report.jobs.length}));
}
function nextJob(){
    while(!queue.length&&report.nextContext<bank.length)prepare(bank[report.nextContext++]);
    return queue.length?report.jobs[queue.shift()]:null;
}
const workers=Array.from({length:config.workers},()=>new Worker(new URL('./lib/single-layer-physics-worker.mjs',import.meta.url)));
try{
    await Promise.all(workers.map(worker=>new Promise((done,reject)=>{
        function dispatch(){let job;try{job=nextJob();}catch(error){reject(error);return;}if(!job){done();return;}
            worker.postMessage({id:job.id,entry:job.entry,file:job.file,physicsPins,existingFile:existsSync(job.file)?job.file:undefined});}
        worker.on('error',reject);worker.on('message',response=>{
            if(response.error){reject(Error(response.error));return;}const job=report.jobs[response.id];assert.equal(job.status,'pending');
            Object.assign(job,response,{status:'checked'});snapshot();
            console.log(JSON.stringify({phase:'physics',checked:report.checkedJobs,totalJobs:report.jobs.length,
                stableSuccess:report.threeClockSuccesses,status:job.label.status,bodyCount:job.counts.totalEntities,time_s:job.label.successfulEffectiveMotionTime_s}));dispatch();
        });dispatch();
    })));
    assert.equal(report.contexts.length,48);assert(report.jobs.every(job=>job.status==='checked'));
    report.completed=true;report.finished=new Date().toISOString();snapshot();
    for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
    assert.equal(sha(readFileSync('algorithms/track_gnn/runtime-manifest.json')),config.runtimePin);
    console.log(JSON.stringify({completed:true,states:report.contexts.length,actions:report.contexts.reduce((n,c)=>n+c.actions.length,0),
        uniqueSimulations:report.jobs.length,threeClockSuccesses:report.threeClockSuccesses}));
}finally{for(const worker of workers)await worker.terminate();}
