// P54-N: read-only source audit, new immutable reports only. No simulation / fitting / training.
import { readFileSync,mkdirSync } from 'node:fs';import { resolve,relative } from 'node:path';import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadTrainRows,loadRecord } from './analyze-horizon120-prefix-reachability.mjs';
import { physicalProtectedSnapshot } from './run-receiver-tail-physical.mjs';
import { exclusions } from './prepare-descent-controlled-pilot.mjs';
import { pin } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { stable,finite,componentsFor } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,POLICY,need,reviewObservation,auditPairs,coverageSummary } from './lib/physical-training-admission.mjs';
export const PATHS={coverage:'output/horizon120-coverage-source/p54f-v1/ac5784f6292890ac',
    oldDiagnostics:'output/horizon120-prefix-diagnosis/p54h-v1/0e0c41e94028386b',
    supplementGeometry:'output/horizon120-supplement-geometry/p54g-v1/81b0da5adc56c041',
    supplementPhysical:'output/horizon120-supplement-smoke/p54g-v1/a12e3122351457c1',
    descentGeometry:'output/descent-controlled-geometry/p54i-v1/00ae71b54cb50200',
    descentPhysical:'output/descent-controlled-physical/p54j-v1/204b54e11daae3e8',
    tailGeometry:'output/receiver-tail-controls/p54l-v1/75ea99c06f0cb366',
    tailPhysical:'output/receiver-tail-physical/p54m-v1/9cc8e9646d611b9e',
    tailQa:'output/receiver-tail-physical-qa/p54m-v1/2026-10-23T08-33-39-164Z'};
export const admissionProtectedSnapshot=()=>({old:physicalProtectedSnapshot(),physical:treeHashes(resolve(root,PATHS.tailPhysical)),qa:treeHashes(resolve(root,PATHS.tailQa))});
export function validateClosure(facts,observedIds,blockedAliases,reservedIds){
    const components=componentsFor(facts),byId=new Map(components.flatMap(c=>c.candidateIds.map(id=>[id,c.componentId]))),selected=new Set(observedIds);
    need(selected.size===observedIds.length&&observedIds.every(id=>byId.has(id)),'observed-component-correspondence');
    const touched=components.filter(c=>c.candidateIds.some(id=>selected.has(id))),reserved=new Set(reservedIds);
    need(touched.every(c=>!c.aliases.some(a=>blockedAliases.has(a))&&!c.candidateIds.some(id=>reserved.has(id))),'heldout-or-quarantine-component-overlap');
    return{components,byId,touched};
}
function finalReport(directory){
    pin(directory,'plan-manifest.json');const pointer=read(resolve(root,directory,'latest-report.json')),d=resolve(root,directory,pointer.reportDirectory);
    need(digest(readFileSync(resolve(d,'output-manifest.json')))===pointer.manifestSHA256,'physical-report-pointer');
    const manifest=pin(d);for(const[f,h]of Object.entries(manifest.resultEnvelopes))need(digest(readFileSync(resolve(root,directory,f)))===h,'physical-envelope-hash');
    const context=read(resolve(root,directory,'context-manifest.json'));need(digest(json(context))===pointer.physicalContextHash,'physical-context');
    return{context,contextHash:pointer.physicalContextHash,manifest,directory:d};
}
export function loadSources(){
    for(const key of ['coverage','oldDiagnostics','supplementGeometry','descentGeometry','tailGeometry','tailQa'])pin(PATHS[key]);
    const proof=read(resolve(root,PATHS.tailQa,'verification-report.json'));
    need(proof.allEngineeringChecksPassed&&proof.freshChecks===247&&proof.physicalComplete&&proof.newPhysicalRunsDuringQA===0&&!proof.testOpened,'P54M-prerequisite');
    for(const[f,h]of Object.entries(proof.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'P54M-source-drift');
    const exclude=exclusions(),descent=read(resolve(root,PATHS.descentGeometry,'generated-pairs.json')),
        tail=read(resolve(root,PATHS.tailGeometry,'generated-controls.json')),
        allFacts=[...exclude.rows.map(r=>r.facts),...descent.entries.map(e=>e.facts),...tail.entries.map(e=>e.facts)],
        factById=new Map(allFacts.map(f=>[f.candidateId,f])),observations=[],rawBindings=[],manifests={};
    for(const[key,path]of Object.entries(PATHS))if(!key.endsWith('Physical'))manifests[path+'/output-manifest.json']=digest(readFileSync(resolve(root,path,'output-manifest.json')));
    function add(row,provenance,cohort,candidate=null){
        need(row.reservedRole==='train-new','train-role-before-raw-file-open');
        const record=loadRecord(row,provenance),view=reviewObservation({row,facts:factById.get(row.candidateId),record,cohort,provenance,candidate});
        observations.push(view);rawBindings.push({candidateId:row.candidateId,cohort,...provenance});
    }
    const old=loadTrainRows();need(old.length===72,'old72');for(const input of old)add(input.geometry,input.observation,'old-train72');
    const groups=[['supplementPhysical','supplementGeometry','smoke12','rebuilt-entries.json'],
        ['descentPhysical','descentGeometry','descent12','generated-pairs.json'],['tailPhysical','tailGeometry','receiver-tail12','generated-controls.json']];
    for(const[physicalKey,geometryKey,cohort,file]of groups){
        const physical=finalReport(PATHS[physicalKey]),data=read(resolve(root,PATHS[geometryKey],file)),entries=Array.isArray(data)?data:data.entries,
            byId=new Map(entries.map(e=>[e.row.candidateId,e]));
        need(physical.context.authorizedIds.length===12,'fixed12-per-physical-cohort');
        for(const id of physical.context.authorizedIds){
            const e=byId.get(id);need(e?.row.reservedRole==='train-new','TRAIN-authorized-before-file-open');
            const envelope='ledger/results/'+id+'.json',sourceEnvelope=PATHS[physicalKey]+'/'+envelope,
                bytes=readFileSync(resolve(root,sourceEnvelope)),saved=JSON.parse(bytes);
            need(physical.manifest.resultEnvelopes[envelope]===digest(bytes),'frozen-result-envelope');
            add(e.row,{sourceEnvelope,sourceEnvelopeSHA256:digest(bytes),sourceRecordSHA256:saved.recordSHA256,sourcePhysicalContextHash:physical.contextHash},cohort,e.candidate);
        }
        manifests[PATHS[physicalKey]+'/plan-manifest.json']=digest(readFileSync(resolve(root,PATHS[physicalKey],'plan-manifest.json')));
        const manifestFile=relative(root,resolve(physical.directory,'output-manifest.json')).replaceAll('\\','/');manifests[manifestFile]=digest(readFileSync(resolve(root,manifestFile)));
    }
    need(observations.length===108&&new Set(observations.map(r=>r.candidateId)).size===108&&observations.every(r=>r.runStatus==='completed'),'unique-complete108');
    const proposal=read(resolve(root,PATHS.coverage,'supplement-proposal.json')),reserved=proposal.proposedRows.filter(r=>r.proposedRole==='proposed-independent-validation'),
        closure=validateClosure(allFacts,observations.map(r=>r.candidateId),exclude.blockedAliases,reserved.map(r=>r.candidateId)),
        frozenSupplement=read(resolve(root,PATHS.supplementGeometry,'candidate-bindings.json')),
        remaining=frozenSupplement.filter(r=>!observations.some(o=>o.candidateId===r.candidateId)),
        g=finalReport(PATHS.supplementPhysical),progress=readFileSync(resolve(g.directory,'progress-index.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
    need(remaining.length===96&&progress.length===108&&progress.filter(r=>r.runStatus==='not-run').length===96
        &&remaining.every(r=>progress.find(p=>p.candidateId===r.candidateId)?.runStatus==='not-run'),'old96-still-notrun');
    need(reserved.length===36&&new Set(reserved.map(r=>closure.byId.get(r.candidateId))).size===9
        &&reserved.every(r=>remaining.some(x=>x.candidateId===r.candidateId&&x.reservedRole==='validation-new')),'independent-validation-metadata36');
    return{observations,allFacts,closure,reserved,remaining,manifests,rawBindings,descent,tail,blockedComponentCount:exclude.blockedComponents.size};
}
export function buildReview(source){
    const {pairs,rejected}=auditPairs(source.observations,source.closure.byId),coverage=coverageSummary(source.observations,pairs,source.closure.byId),
        independentValidation={role:'reserved-new-independent-validation',reservedCandidates:source.reserved.length,
            reservedComponents:new Set(source.reserved.map(r=>source.closure.byId.get(r.candidateId))).size,
            actualPhysicalLabels:0,usableTimePairsKnown:0,outcomesUnknown:true,labelReads:0,
            reservations:source.reserved.map(r=>({candidateId:r.candidateId,componentId:source.closure.byId.get(r.candidateId),mechanism:r.mechanism,runStatus:'not-run',executionAuthorized:false})),
            oldValidationRecycled:false,oldTestOpened:false,readyForModelSelection:false},
        plannedComparisons=source.descent.pairs.map(p=>({pairId:p.pairId,candidateIds:[p.earlyCandidateId,p.lateCandidateId],
            comparisonKind:'descent-location-nonstrict-global-control',strictSpatialHardPair:false,
            residuals:'support count and MK/layout may differ; never silently merge into strict spatial-pair counts',formalTrainingEligible:false})),
        gaps=Object.entries(coverage.byMechanismAndFunctionalEntities).filter(([,c])=>c.routes>0).map(([stratum,c])=>({stratum,observedRoutes:c.routes,captured:c.captured,
            usefulStrictPairs:c.usableObservedTimePairs,usefulPairComponents:c.usefulPairComponents,
            noUsefulObservedPairs:c.usableObservedTimePairs===0,independentValidationObserved:false,
            status:c.usableObservedTimePairs===0?'successful-spatial-pair-coverage-missing':'some-observed-pairs-not-independent-validation'})),
        proposal={status:'planning-only-not-an-execution-or-training-authorization',basedOn:'TRAIN-side observations only; no heldout outcomes',
            priority:gaps.filter(g=>g.noUsefulObservedPairs).map(g=>g.stratum),
            nextStep:'pre-register bounded paired-geometry capacity pilot for mechanisms missing successful pairs, then separate physical authorization; do not rerun old96 or change physics',
            candidateDesign:['within each proposed pair match inventory, used model counts, entity/visit counts, initial state, MK and actual raw136 globals',
                'for reuse failures investigate a shorter upper prefix with registered cross-channel reuse and descent; length is an experimental factor, not a proven feasibility threshold',
                'all candidates must pass real ports, geometry, support and closure checks before any bounded real trial'],
            independentEvaluation:'reserve new components before labels; old36 validation remains historical diagnostic, old36 test remains sealed; existing new36 have no labels and are not a completed validation dataset',
            trainingPreconditions:['new dataset/version and provenance-preserving admission protocol',
                'all retained failures and masks; no failed-time success regression labels',
                'coverage of relevant mechanisms and enough independent components for the intended claim',
                'separately approved independent validation collection; train-only fitted transforms; frozen test policy'],
            newCandidatesAuthorized:0,newPhysicalRunsAuthorized:0,newTrainingRunsAuthorized:0,old96Authorized:false,formalTrainingEligible:false},
        quality={version:VERSION,reviewedRoutes:source.observations.length,all108RawHashesAndContextsVerified:true,
            trainOnly:true,allSourcePhysicsFrozen120s:true,sourceStaticCandidates:source.allFacts.length,sourceComponents:source.closure.components.length,
            observedTrainComponents:source.closure.touched.length,blockedComponents:source.blockedComponentCount,
            heldoutOrQuarantineOverlap:false,validationLabelReads:0,testLabelReads:0,
            strictSpatialPairs:pairs.length,usefulObservedTimePairs:coverage.overall.usableObservedTimePairs,
            newlyObservedReceiverTailUsefulPairs:pairs.filter(p=>p.usableObservedTimePair&&p.cohorts.every(c=>c==='receiver-tail12')).length,
            actualNewTrainingAdmissions:0,readyForTraining:false,readyForModelSelection:false,
            old96NotRun:96,newCandidateGeneration:0,newPhysicalRuns:0,optimizerSteps:0,newModelsTrained:0,
            sourceLabelsChanged:0,retainedAllObservedFailures:true,testOpened:false,formalTrainingEligible:false};
    const result={policy:POLICY,observations:source.observations,pairs,rejected,coverage,independentValidation,plannedComparisons,gaps,proposal,quality,
        componentAudit:{allComponents:source.closure.components,touchedTrainComponentIds:source.closure.touched.map(c=>c.componentId),
            observedCandidateIds:source.observations.map(r=>r.candidateId),ancestorAndResourceAndShapeClosureApplied:true,
            interpretation:'conservative metadata components, not proof of statistical independence'}};
    finite(result);return result;
}
export function audit({verifyOnly=false}={}){
    const before=admissionProtectedSnapshot(),source=loadSources(),result=buildReview(source),
        files={'policy.json':json(result.policy),'observation-index.jsonl':result.observations.map(json).join(''),
            'spatial-pair-audit.json':json(result.pairs),'rejected-static-pairs.json':json(result.rejected),
            'coverage-summary.json':json(result.coverage),'independent-validation-status.json':json(result.independentValidation),
            'nonstrict-descent-controls.json':json(result.plannedComparisons),'coverage-gaps.json':json(result.gaps),
            'next-bounded-pilot-proposal.json':json(result.proposal),'quality-report.json':json(result.quality),
            'component-audit.json':json(result.componentAudit),'source-bindings.json':json(source.rawBindings),'protected-before.json':json(before)},
        context={version:VERSION,paths:PATHS,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),sourceManifests:source.manifests,
            dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),protectedSnapshotSHA256:digest(json(before)),
            newPhysicalRuns:0,optimizerSteps:0,testOpened:false,formalTrainingEligible:false},contextHash=digest(json(context)),
        output=resolve(root,'output/physical-training-admission/p54n-v1',contextHash.slice(0,16));
    files['context.json']=json(context);if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(admissionProtectedSnapshot())===stable(before),'protected-data-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,...result.quality,coverage:result.coverage};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===0||a.length===1&&a[0]==='--verify-only','usage [--verify-only]');
    console.log(JSON.stringify(audit({verifyOnly:a.length===1}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
