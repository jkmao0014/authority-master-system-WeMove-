import {readFileSync,existsSync,mkdirSync} from 'node:fs';import {resolve,relative} from 'node:path';import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';import {snapshot as previous,loadInputs as oldInputs,pin} from './prepare-hard-ranking-geometry.mjs';import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';import {componentsFor,factAliases,stable,finite} from './lib/extended-scope-data-protocol.mjs';
import {auditPool} from './lib/hard-ranking-geometry.mjs';import {VERSION,SEED,LIMITS,need,fillSlot,enumerateDrops} from './lib/hard-ranking-gap-fill.mjs';
import {DIAGNOSTIC_PHYSICS} from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const SOURCE='output/hard-ranking-geometry/p54af-v1/0ecd042f4fd1e5d7',QA='output/hard-ranking-geometry-qa/p54af-v1/2026-10-24T04-26-26-510Z';
export const snapshot=()=>({history:previous(),afGeometry:treeHashes(resolve(root,SOURCE)),afQA:treeHashes(resolve(root,QA))});
export function loadInputs(){
    pin(SOURCE);pin(QA);const q=read(resolve(root,QA,'verification-report.json'));need(q.allEngineeringChecksPassed&&q.freshChecks===1078&&!q.testOpened,'AF-QA');
    for(const[f,h]of Object.entries(q.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'AF-source-drift');
    const p=read(resolve(root,SOURCE,'protocol.json'));for(const[f,h]of Object.entries({...p.sourceHashes,...p.sourceManifests}))need(digest(readFileSync(resolve(root,f)))===h,'AF-input-drift');
    const original=oldInputs(),selected=read(resolve(root,SOURCE,'selected-entries.json')),unpooled=read(resolve(root,SOURCE,'unpooled-valid-entries.json')),afAll=[...selected,...unpooled],
        allFacts=[...original.facts,...afAll.map(e=>e.facts)],components=componentsFor(allFacts),outcomes=read(resolve(root,SOURCE,'slot-outcomes.json')),
        oldAliases=new Set([...original.oldAliases,...components.flatMap(c=>c.aliases)]),oldLayouts=new Set([...original.oldLayouts,...afAll.map(e=>e.facts.layoutHash)]),
        oldSignatures=new Set([...original.oldSignatures,...afAll.map(e=>e.legacyRotationTranslationSignature)]);
    need(selected.length===40&&afAll.length===62&&allFacts.length===1751&&outcomes.filter(o=>o.deficit).length===8,'fixed-AF-deficits');
    return{...original,original,selected,unpooled,afAll,allFacts,components,oldAliases,oldLayouts,oldSignatures,outcomes};
}
export function combinedClosure(inputs,newEntries,selected){
    const facts=[...inputs.allFacts,...newEntries.map(e=>e.facts)],components=componentsFor(facts),byId=new Map(components.flatMap(c=>c.candidateIds.map(id=>[id,c]))),
        roleById=new Map([...inputs.afAll,...newEntries].map(e=>[e.row.candidateId,e.row.reservedRole])),
        oldRoles=new Map(inputs.original.components.flatMap(c=>{const role=c.candidateIds.some(id=>inputs.original.trainIds.has(id))?'train-new':'nontrain-history';return c.candidateIds.map(id=>[id,role]);})),
        assignments={};
    for(const e of selected){const id=e.row.candidateId,c=byId.get(id),roles=new Set(c.candidateIds.map(cid=>roleById.get(cid)).filter(Boolean));
        need(roles.size===1&&roles.has(e.row.reservedRole),'combined-new-role-leakage');
        if(e.row.reservedRole==='validation-new')need(!c.candidateIds.some(cid=>oldRoles.has(cid))&&!c.aliases.some(a=>inputs.original.history.aliases.includes(a)),'validation-historical-overlap');
        else{const parent=e.candidate.ancestry?.candidateId;need(parent&&byId.get(parent)?.componentId===c.componentId,'TRAIN-parent-owner');
            need(!c.candidateIds.some(cid=>oldRoles.get(cid)==='nontrain-history'),'TRAIN-nontrain-overlap');}
        assignments[id]={candidateId:id,slotId:e.slotId,reservedRole:e.row.reservedRole,componentId:c.componentId,formalTrainingEligible:false};}
    return{allPreexistingFacts:1751,newValidFacts:newEntries.length,assignments,
        components:components.filter(c=>c.candidateIds.some(id=>roleById.has(id))),ancestorResourceShapeClosureApplied:true,
        noCrossRoleLeakage:true,statisticalIndependenceProven:false,physicalOutcomesUsed:false};
}
export function generate(inputs,log=()=>{}){
    const newEntries=[],selected=[...inputs.selected],outcomes=[],rejections=[],ctx={...inputs,oldAliases:new Set(inputs.oldAliases),oldLayouts:new Set(inputs.oldLayouts),oldSignatures:new Set(inputs.oldSignatures)},dropEnumeration=enumerateDrops();
    const deficits=inputs.outcomes.filter(o=>o.deficit);
    for(const outcome of deficits){const slot=inputs.slots.find(s=>s.slotId===outcome.slotId),retained=inputs.unpooled.filter(e=>e.slotId===slot.slotId),
            seeds=slot.proposedRole==='train-extension'?[...slot.anchorCandidateIds.map(id=>inputs.byId.get(id)),...retained]:retained,
            owner=seeds.length?inputs.components.find(c=>c.candidateIds.includes(seeds[0].row.candidateId)):null,
            r=fillSlot(slot,seeds,ctx,{retained,allowedAliases:owner?.aliases??[],dropEnumeration});
        newEntries.push(...r.newEntries);selected.push(...r.selected);rejections.push(...r.rejections.map(e=>({...e,slotId:slot.slotId})));
        for(const e of r.newEntries){factAliases(e.facts).forEach(a=>ctx.oldAliases.add(a));ctx.oldLayouts.add(e.facts.layoutHash);ctx.oldSignatures.add(e.legacyRotationTranslationSignature);}
        outcomes.push({slotId:slot.slotId,mechanism:slot.mechanism,proposedRole:slot.proposedRole,target:4,retainedUnpooled:retained.length,
            selectedCandidateIds:r.selected.map(e=>e.row.candidateId),actualSelected:r.selected.length,newValid:r.newEntries.length,
            attempts:r.attempts,symbolicExpansions:r.symbolicExpansions,sourcesInspected:r.sourcesInspected,programsInspected:r.programsInspected,deficit:r.deficit,reason:r.reason});
        log('缺口槽位 '+outcomes.length+'/8：'+r.selected.length+'/4；新增有效'+r.newEntries.length+'，图构建'+r.attempts);}
    need(new Set(newEntries.map(e=>e.row.candidateId)).size===newEntries.length,'new-ID-duplicate');need(!newEntries.some(e=>inputs.byId.has(e.row.candidateId)||inputs.afAll.some(a=>a.row.candidateId===e.row.candidateId)),'new-ID-historical-duplicate');
    const closure=combinedClosure(inputs,newEntries,selected),pools=inputs.slots.map(s=>{const group=selected.filter(e=>e.slotId===s.slotId);return group.length?auditPool(group,s):null;}).filter(Boolean),
        roles=role=>selected.filter(e=>e.row.reservedRole===role).length,oldSelected=new Set(inputs.selected.map(e=>e.row.candidateId)),
        report={version:VERSION,retainedAFGeometries:62,retainedAFSelected:40,newValidGeometries:newEntries.length,
            newlySelected: selected.length-40,newlySelectedFromAFUnpooled:selected.filter(e=>!oldSelected.has(e.row.candidateId)&&inputs.unpooled.some(a=>a.row.candidateId===e.row.candidateId)).length,
            combinedSelected:selected.length,trainCandidates:roles('train-new'),freshValidationCandidates:roles('validation-new'),completePools:pools.length,
            geometryCapacityComplete:roles('train-new')===48&&roles('validation-new')===24,remainingDeficit:72-selected.length,
            newGraphAttempts:outcomes.reduce((n,o)=>n+o.attempts,0),sourceFactsBeforeThisStage:1751,deficits:outcomes.filter(o=>o.deficit),
            allLabelsNotRun:true,newPhysicalResults:0,optimizerSteps:0,modelForwards:0,testOpened:false,trainingAuthorized:false,readyForPhysics:false,formalTrainingEligible:false};
    return{newEntries,selected,pools,outcomes,rejections,closure,report};
}
export function prepare({verifyOnly=false,log=()=>{}}={}){
    const before=snapshot(),inputs=loadInputs(),sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url)),protocol={version:VERSION,seed:SEED,limits:LIMITS,
        sourceManifestSHA256:digest(readFileSync(resolve(root,SOURCE,'output-manifest.json'))),sourceQaManifestSHA256:digest(readFileSync(resolve(root,QA,'output-manifest.json'))),sourceHashes,
        immutableAFSource:SOURCE,deficitSlotIds:inputs.outcomes.filter(o=>o.deficit).map(o=>o.slotId),
        retention:'keep all62 AF IDs and bytes, retain40 complete-pool candidates; only fill the8 unmet frozen slots; no outcome or model-score selection',
        roles:'inherit TRAIN anchors or prior unlabelled AF validation reservation; genuinely new validation seeds require full historical exclusion',
        sourceMetadata:'new AG static rows bind current120s observer metadata; old AF prelabel metadata and all old labels unchanged',
        scope:{layers:2,functionalEntitiesIncludingMK:[6,24],maximumVisits:32},physics:DIAGNOSTIC_PHYSICS,
        physicalRunsAuthorized:0,trainingRunsAuthorized:0,testOpeningAuthorized:false,formalTrainingEligible:false},h=digest(json(protocol)),
        output=resolve(root,'output/hard-ranking-gap-fill/p54ag-v1',h.slice(0,16)),freeze=resolve(output,'freeze-record.json');
    if(verifyOnly)need(existsSync(freeze),'missing-freeze');else mkdirSync(output,{recursive:true});
    immutable(resolve(output,'protocol.json'),json(protocol),verifyOnly);immutable(freeze,json({protocolSHA256:h,frozenAtUtc:existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),beforeGenerationAndAnyPhysicalTrial:true,physicalRunsAuthorized:0}),verifyOnly);
    const r=generate(inputs,log),selectedIds=new Set(r.selected.map(e=>e.row.candidateId)),files={
        'new-entries.json':json(r.newEntries),'combined-selected-entries.json':json(r.selected),'pool-audit.json':json(r.pools),'slot-outcomes.json':json(r.outcomes),
        'rejections.jsonl':r.rejections.map(json).join(''),'component-audit.json':json(r.closure),'geometry-quality-report.json':json(r.report),
        'retained-AF-bindings.json':json(inputs.afAll.map(e=>({candidateId:e.row.candidateId,entrySHA256:digest(json(e)),sourceFile:inputs.selected.some(s=>s.row.candidateId===e.row.candidateId)?'selected-entries.json':'unpooled-valid-entries.json',
            sourceDirectory:SOURCE,oldReservedRole:e.row.reservedRole,selectedNow:selectedIds.has(e.row.candidateId),formalTrainingEligible:false}))),
        'graph-inputs.jsonl':r.selected.map(e=>json({...e.row,componentId:r.closure.assignments[e.row.candidateId].componentId,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
        'runtime-inputs.json':readFileSync(resolve(root,SOURCE,'runtime-inputs.json'),'utf8'),'protected-before.json':json(before)};
    finite(r.report);for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    need(stable(snapshot())===stable(before),'protected-history-changed');need(stable(sourceTreeHashes(fileURLToPath(import.meta.url)))===stable(sourceHashes),'source-during-generation-changed');
    immutable(resolve(output,'output-manifest.json'),json({protocolSHA256:h,files:Object.fromEntries(['protocol.json','freeze-record.json',...Object.keys(files)].map(f=>[f,digest(readFileSync(resolve(output,f)))]))}),verifyOnly);
    return{output:relative(root,output).replaceAll('\\','/'),protocolSHA256:h,...r.report,preservationPassed:true};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));}catch(e){console.error(e.stack);process.exitCode=1;}}
