import {readFileSync,existsSync,mkdirSync} from 'node:fs';import {resolve,relative} from 'node:path';import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as previous} from './run-expanded-pair-development.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';import {loadLongInputs} from './prepare-long-matched-geometry.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';
import {componentsFor,factAliases,stable,fingerprint,finite} from './lib/extended-scope-data-protocol.mjs';
import {physicalLayoutSignature} from './lib/multilayer-batch-candidates.mjs';
import {VERSION,SEED,LIMITS,need,entryFor,generateTrainSlot,generateFreshSlot,enumerateFresh,auditPool,auditClosure} from './lib/hard-ranking-geometry.mjs';
import {DIAGNOSTIC_PHYSICS} from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const EXPERIMENT='ml/experiments/observed-validation-development/p54ae-v1/3cc7d5258d238fc2',
    QA='output/expanded-pair-development-qa/p54ae-v1/2026-10-24T03-21-48-430Z',
    PLAN='output/hard-ranking-coverage-plan/p54ac-v1/6c95f353c362bb8d',
    GRAPH='ml/data/observed-validation-graph/p54u-v1/9c65047325a2f4d3';
export const STATIC=[['output/long-matched-geometry/p52-v1/2d6379478a10934e','generated-geometries.json'],
    ['output/descent-controlled-geometry/p54i-v1/00ae71b54cb50200','generated-pairs.json'],
    ['output/receiver-tail-controls/p54l-v1/75ea99c06f0cb366','generated-controls.json'],
    ['output/short-prefix-reuse-geometry/p54o-v1/51a1af8c780ef1d9','generated-controls.json']];
export const snapshot=()=>({history:previous(),experiment:treeHashes(resolve(root,EXPERIMENT)),qa:treeHashes(resolve(root,QA))});
export function pin(directory,name='output-manifest.json'){
    const path=resolve(root,directory),m=read(resolve(path,name));
    for(const[f,h]of Object.entries(m.files)){const target=resolve(path,f);need(target.startsWith(path+'/')||target.startsWith(path+'\\'),'manifest-scope');need(digest(readFileSync(target))===h,'manifest-drift:'+f);}
    return m;
}
export function loadInputs(){
    pin(QA);const q=read(resolve(root,QA,'verification-report.json'));need(q.allEngineeringChecksPassed&&q.freshChecks===939&&!q.testOpened,'AE-prerequisite');
    for(const[f,h]of Object.entries(q.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'AE-source-drift');
    const em=pin(EXPERIMENT,'result-manifest.json');for(const[rid,h]of Object.entries(em.runs)){
        need(digest(readFileSync(resolve(root,EXPERIMENT,'runs',rid,'run-manifest.json')))===h,'AE-run-manifest');pin(EXPERIMENT+'/runs/'+rid,'run-manifest.json');}
    pin(PLAN);pin(GRAPH,'data-manifest.json');const graphContext=read(resolve(root,GRAPH,'context.json'));
    for(const[f,h]of Object.entries({...graphContext.codeHashes,...graphContext.upstreamHashes}))need(digest(readFileSync(resolve(root,f)))===h,'graph-source-drift');
    const slots=read(resolve(root,PLAN,'future-geometry-slots.json'));need(slots.length===18&&slots.every(s=>s.candidateIds.length===0),'fixed18slots');
    const entries=[];for(const[d,f]of STATIC){pin(d);const value=read(resolve(root,d,f));entries.push(...value.entries,...(value.unpooledEntries??[]));}
    const facts=entries.map(e=>e.facts),components=componentsFor(facts),oldAudit=read(resolve(root,GRAPH,'component-audit.json'));
    need(entries.length===1689&&new Set(facts.map(f=>f.candidateId)).size===1689&&stable(components)===stable(oldAudit.allComponents),'full1689facts105closure');
    const byId=new Map(entries.map(e=>[e.row.candidateId,e])),train=readFileSync(resolve(root,GRAPH,'train-new.jsonl'),'utf8').trim().split('\n').map(JSON.parse),
        trainIds=new Set(train.map(g=>g.candidateId)),globalByAnchor=new Map(train.map(g=>[g.candidateId,g.globalRaw]));
    need(train.length===120&&train.every(g=>g.reservedRole==='train-new'),'TRAIN-only-anchors');
    for(const s of slots.filter(s=>s.proposedRole==='train-extension'))need(s.anchorCandidateIds.every(id=>trainIds.has(id)&&byId.has(id)),'anchor-correspondence');
    const {args,history}=loadLongInputs(),oldAliases=new Set([...components.flatMap(c=>c.aliases),...history.aliases]),
        oldLayouts=new Set(facts.map(f=>f.layoutHash)),oldSignatures=new Set([...history.canonicalLayoutSignatures,...entries.map(e=>e.legacyRotationTranslationSignature??physicalLayoutSignature(e.candidate))]);
    return{slots,entries,facts,components,byId,args,history,trainIds,globalByAnchor,oldAliases,oldLayouts,oldSignatures};
}
export function generate(inputs,log=()=>{}){
    const all=[],selected=[],outcomes=[],pools=[],rejections=[],allocatedAliases=new Set(),claimedLayouts=new Set();
    const train=inputs.slots.filter(s=>s.proposedRole==='train-extension'),validation=inputs.slots.filter(s=>s.proposedRole==='fresh-independent-development-validation');
    for(const s of train){const parents=s.anchorCandidateIds.map(id=>inputs.byId.get(id)),r=generateTrainSlot(s,parents,inputs.args,inputs);
        all.push(...r.valid);selected.push(...r.selected);rejections.push(...r.rejections.map(e=>({...e,slotId:s.slotId})));
        outcomes.push({slotId:s.slotId,mechanism:s.mechanism,proposedRole:s.proposedRole,target:4,actualSelected:r.selected.length,validGeometries:r.valid.length,
            attempts:r.attempts,deficit:4-r.selected.length,reason:r.selected.length?null:r.searchExhausted,inheritedTrainComponentId:s.inheritedTrainComponentId});
        if(r.selected.length)pools.push(auditPool(r.selected,s));log('TRAIN槽位 '+outcomes.length+'/12：'+r.selected.length+'/4，尝试'+r.attempts);}
    const enumeration=enumerateFresh();
    for(const s of validation){const r=generateFreshSlot(s,inputs.args,inputs,enumeration,allocatedAliases);
        for(const e of r.valid)for(const alias of factAliases(e.facts))allocatedAliases.add(alias);
        all.push(...r.valid);selected.push(...r.selected);rejections.push(...r.rejections.map(e=>({...e,slotId:s.slotId})));
        outcomes.push({slotId:s.slotId,mechanism:s.mechanism,proposedRole:s.proposedRole,target:4,actualSelected:r.selected.length,validGeometries:r.valid.length,
            attempts:r.attempts,deficit:4-r.selected.length,reason:r.selected.length?null:r.searchExhausted});
        if(r.selected.length)pools.push(auditPool(r.selected,s));log('新验证槽位 '+(outcomes.length-12)+'/6：'+r.selected.length+'/4，尝试'+r.attempts);}
    need(new Set(all.map(e=>e.row.candidateId)).size===all.length,'new-candidate-duplicate');
    const closure=auditClosure(inputs.facts,all,selected,inputs.components,new Set(inputs.history.aliases));
    const selectedIds=new Set(selected.map(e=>e.row.candidateId)),unpooled=all.filter(e=>!selectedIds.has(e.row.candidateId));
    for(const e of selected){need(!claimedLayouts.has(e.facts.layoutHash),'cross-slot-layout-duplicate');claimedLayouts.add(e.facts.layoutHash);}
    const count=role=>selected.filter(e=>e.row.reservedRole===role).length;
    const quality={version:VERSION,selectedCandidates:selected.length,trainCandidates:count('train-new'),freshValidationCandidates:count('validation-new'),
        targetTrainCandidates:48,targetFreshValidationCandidates:24,geometryCapacityComplete:count('train-new')===48&&count('validation-new')===24,
        validGeneratedCandidates:all.length,unpooledValidCandidates:unpooled.length,completePools:pools.length,
        attempts:outcomes.reduce((n,o)=>n+o.attempts,0),slotDeficits:outcomes.filter(o=>o.deficit>0),
        allLabelsNotRun:true,notRun:all.length,newPhysicalResults:0,optimizerSteps:0,gnnInvocations:0,testOpened:false,
        originalTRAIN120Unchanged:true,sourceStaticFacts:1689,sourceStaticComponents:105,ancestorResourceShapeClosureApplied:true,
        freshValidationHasNoOldAliasOverlap:true,geometryDoesNotProveCapture:true,physicalRunsAuthorized:0,trainingAuthorized:false,
        readyForPhysics:false,formalTrainingEligible:false};
    return{selected,unpooled,pools,outcomes,rejections,closure,quality,
        enumeration:{returns:{expanded:enumeration.returns.expanded,paths:enumeration.returns.paths,shapes:enumeration.returns.groups.length},drops:{attempted:enumeration.drops.attempted,shapes:enumeration.drops.groups.length}}};
}
export function prepare({verifyOnly=false,log=()=>{}}={}){
    const before=snapshot(),inputs=loadInputs(),sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url)),
        sourceManifests=Object.fromEntries([PLAN+'/output-manifest.json',QA+'/output-manifest.json',EXPERIMENT+'/result-manifest.json',GRAPH+'/data-manifest.json',...STATIC.map(([d])=>d+'/output-manifest.json')].map(f=>[f,digest(readFileSync(resolve(root,f)))])),
        protocol={version:VERSION,seed:SEED,limits:LIMITS,slots:inputs.slots,sourceHashes,sourceManifests,
            sourceSelection:'fixed AC12 TRAIN anchor slots and6 fresh validation slots; no observed outcome or model ranking used in generation',
            newCandidateGenerationAuthorized:true,physicalTrialsAuthorized:0,trainingRunsAuthorized:0,testOpeningAuthorized:false,
            scope:{layers:2,functionalEntitiesIncludingMK:[6,24],maximumVisits:32},physics:DIAGNOSTIC_PHYSICS,
            strictGlobals:'exact full raw-global vector within each pool; TRAIN children also match original anchor input',
            deficitPolicy:'complete pools of4 only; retain unpooled valid geometries separately; no old IDs, physics adjustments or label-based replacement',
            formalTrainingEligible:false},h=digest(json(protocol)),output=resolve(root,'output/hard-ranking-geometry/p54af-v1',h.slice(0,16)),freeze=resolve(output,'freeze-record.json');
    if(verifyOnly)need(existsSync(freeze),'missing-frozen-geometry');else mkdirSync(output,{recursive:true});
    immutable(resolve(output,'protocol.json'),json(protocol),verifyOnly);
    immutable(freeze,json({protocolSHA256:h,frozenAtUtc:existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),beforeGenerationAndAnyPhysicalTrial:true,
        physicalTrialsAuthorized:0,formalTrainingEligible:false}),verifyOnly);
    const result=generate(inputs,log),runtime=read(resolve(root,'output/horizon120-supplement-geometry/p54g-v1/81b0da5adc56c041/runtime-inputs.json')),
        files={'selected-entries.json':json(result.selected),'unpooled-valid-entries.json':json(result.unpooled),'pool-audit.json':json(result.pools),
            'slot-outcomes.json':json(result.outcomes),'rejections.jsonl':result.rejections.map(json).join(''),'component-audit.json':json(result.closure),
            'geometry-quality-report.json':json(result.quality),'enumeration-report.json':json(result.enumeration),
            'graph-inputs.jsonl':result.selected.map(e=>json({...e.row,componentId:e.componentId,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
            'runtime-inputs.json':json(runtime),'protected-before.json':json(before)};
    finite(result.quality);for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    need(stable(snapshot())===stable(before),'protected-history-mutated');need(stable(sourceTreeHashes(fileURLToPath(import.meta.url)))===stable(sourceHashes),'source-during-generation-changed');
    const allFiles=['protocol.json','freeze-record.json',...Object.keys(files)],manifest={version:VERSION,protocolSHA256:h,files:Object.fromEntries(allFiles.map(f=>[f,digest(readFileSync(resolve(output,f)))]))};
    immutable(resolve(output,'output-manifest.json'),json(manifest),verifyOnly);
    return{output:relative(root,output).replaceAll('\\','/'),protocolSHA256:h,...result.quality,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));}catch(e){console.error(e.stack);process.exitCode=1;}}
