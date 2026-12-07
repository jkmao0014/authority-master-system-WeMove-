import { readFileSync,realpathSync,existsSync,mkdirSync } from 'node:fs';
import { resolve,relative,dirname } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { observedSourceProtectedSnapshot } from './prepare-horizon120-observed-source.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,componentsFor } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,describeStatic,classifyComponent,proposeSupplement } from './lib/horizon120-coverage.mjs';

export const P52='output/long-matched-geometry/p52-v1/2d6379478a10934e';
export const P54E='ml/experiments/horizon120-pair-development/p54e-v1/027af8a459ddf61a';
export const P54E_QA='output/horizon120-pair-training-qa/p54e-v1/2026-10-23T01-08-56-474Z';
export const coverageSnapshot=()=>({old:observedSourceProtectedSnapshot(),
    source:treeHashes(resolve(root,'output/horizon120-observed-source/p54c-v1/949872d1c33dcf10')),
    graphs:treeHashes(resolve(root,'ml/data/horizon120-observed-graph/p54c-v1/6c508967c02659ba')),
    baseline:treeHashes(resolve(root,'ml/experiments/horizon120-development/p54d-v1/e87280997cad40e2')),
    experiment:treeHashes(resolve(root,P54E)),qa:treeHashes(resolve(root,P54E_QA)),
    analysis:treeHashes(resolve(root,'output/horizon120-pair-analysis/p54e-v1/1ee13f752496465c'))});
const need=(ok,why)=>{if(!ok)throw Error('P54F-source-'+why);};
function pin(directory){const m=read(resolve(root,directory,'output-manifest.json'));
    for(const[f,h]of Object.entries(m.files))need(digest(readFileSync(resolve(root,directory,f)))===h,'input-manifest:'+f);return m;}

export function prepareCoverage({verifyOnly=false}={}){
    const before=coverageSnapshot();pin(P54E_QA);pin(P54E);const manifest=pin(P52),qa=read(resolve(root,P54E_QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.totalChecks===1973&&qa.currentTests===32&&qa.testOpened===false,'engineering-prerequisite');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'old-code:'+f);
    need(manifest.contextHash==='2d6379478a10934e76ea61ce8496759e7a801d5711b1ab3733db697089cd0cab','source-version');
    const generation=read(resolve(root,P52,'generated-geometries.json')),reservation=read(resolve(root,P52,'capacity-reservation.json')),
        history=read(resolve(root,P52,'historical-static-exclusion-index.json')),entries=[...generation.entries,...generation.unpooledEntries],
        closure=componentsFor(entries.map(e=>e.facts));
    need(entries.length===1653&&closure.length===106,'full-working-set');
    need(stable(closure)===stable(reservation.components.map(({historicallyExposed,pools,...c})=>c)),'full-component-closure');
    need(generation.physicalTrials===0&&generation.trainingRuns===0&&generation.selectionUsesLabels===false,'prelabel-source');
    need(history.physicalOutcomeFieldsUsed===false&&history.oldTestLabelsUsed===false,'history-must-be-static-only');
    const byId=new Map(),historyAliases=new Set(history.aliases),componentClasses={};
    for(const component of reservation.components){
        const classification=classifyComponent(component,reservation.candidateAssignments,historyAliases);
        componentClasses[classification.reserveClass]=(componentClasses[classification.reserveClass]??0)+1;
        for(const id of component.candidateIds){need(!byId.has(id),'duplicate-component-id');byId.set(id,{componentId:component.componentId,...classification});}
    }
    const index=entries.map(entry=>{
        const f=entry.facts;need(entry.row.label.runStatus==='not-run'&&entry.row.label.evaluation===null,'source-not-prelabel');
        return{candidateId:f.candidateId,...byId.get(f.candidateId),facts:f,descriptor:describeStatic(entry),
            alreadySelectedInP54A:Object.hasOwn(reservation.candidateAssignments,f.candidateId),
            originalCandidateRole:reservation.candidateAssignments[f.candidateId]??null,
            spatialWalkFingerprint:entry.spatialWalkFingerprint,globalRawSHA256:digest(json(entry.expectedGlobalRaw)),
            originalStaticRowSHA256:digest(json(entry.row)),formalTrainingEligible:false};
    }).sort((a,b)=>a.candidateId.localeCompare(b.candidateId));
    need(index.length===new Set(index.map(r=>r.candidateId)).size&&index.every(r=>r.componentId),'candidate-correspondence');
    const proposal=proposeSupplement(index),context={version:VERSION,sourceContextHash:manifest.contextHash,
        p52ManifestSHA256:digest(readFileSync(resolve(root,P52,'output-manifest.json'))),
        p54eManifestSHA256:digest(readFileSync(resolve(root,P54E,'output-manifest.json'))),
        prerequisiteQaManifestSHA256:digest(readFileSync(resolve(root,P54E_QA,'output-manifest.json'))),
        sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),indexSHA256:digest(index.map(json).join('')),
        proposalSHA256:digest(json(proposal)),fullClosureSHA256:digest(json(closure)),
        protectedSnapshotSHA256:digest(json(before)),candidateGeneration:0,physicalRuns:0,trainingRuns:0,testOpened:false,formalTrainingEligible:false};
    const contextHash=digest(json(context)),output=resolve(root,'output/horizon120-coverage-source/p54f-v1',contextHash.slice(0,16)),
        freeze=resolve(output,'freeze-record.json'),frozenAt=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString();
    const files={'context.json':json(context),'static-index.jsonl':index.map(json).join(''),
        'component-capacity.json':json({components:reservation.components,componentClasses,historyStaticRecords:history.totalStaticRecordsIndexed}),
        'supplement-proposal.json':json(proposal),'protected-before.json':json(before),
        'freeze-record.json':json({contextHash,frozenAtUtc:frozenAt,executionAuthorized:false,formalTrainingEligible:false})};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({version:VERSION,contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(coverageSnapshot())===stable(before),'historical-data-mutated');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,staticCandidates:index.length,components:closure.length,componentClasses,
        proposedTrainingRoutes:proposal.proposedRows.filter(r=>r.proposedRole==='proposed-train-extension').length,
        proposedIndependentValidationRoutes:proposal.proposedRows.filter(r=>r.proposedRole==='proposed-independent-validation').length,
        capacityComplete:proposal.capacityComplete,readyForPhysics:false,newTrials:0,newTrainingRuns:0,testOpened:false,formalTrainingEligible:false};
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(prepareCoverage({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(error){console.error(error.stack);process.exitCode=1;}}
