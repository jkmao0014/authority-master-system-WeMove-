// P54-R: pin and re-audit fixed validation geometry; user authorized planning ONLY.
import {readFileSync,existsSync,mkdirSync} from 'node:fs';import {resolve,relative} from 'node:path';import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';
import {protectedSnapshot as qProtected} from './prepare-physical-graph120.mjs';
import {loadSupplement,pin,SOURCE as COVERAGE} from './prepare-horizon120-supplement.mjs';
import {loadLongInputs} from './prepare-long-matched-geometry.mjs';import {P52} from './prepare-horizon120-coverage.mjs';
import {exclusions} from './prepare-descent-controlled-pilot.mjs';
import {rebuildEntry} from './lib/horizon120-supplement-geometry.mjs';
import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';
import {stable,finite,componentsFor,hardPairs,MECHANISMS} from './lib/extended-scope-data-protocol.mjs';
import {VERSION,ORDER_SEED,need,authorization,deterministicOrder,validateNoLeakage,previewResume} from './lib/independent-validation36-plan.mjs';
import {DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION,createHorizonContract} from '../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const PATHS={source:'output/physical120-graph-source/p54q-v1/95ae6df5d10eb4a9',graphs:'ml/data/physical120-graph/p54q-v1/701dbb5e6a741209',
    qa:'output/physical120-graph-qa/p54q-v1/2026-10-23T14-15-11-022Z',geometry:'output/horizon120-supplement-geometry/p54g-v1/81b0da5adc56c041',
    descent:'output/descent-controlled-geometry/p54i-v1/00ae71b54cb50200',tail:'output/receiver-tail-controls/p54l-v1/75ea99c06f0cb366',
    shortPrefix:'output/short-prefix-reuse-geometry/p54o-v1/51a1af8c780ef1d9',oldPhysical:'output/horizon120-supplement-smoke/p54g-v1/a12e3122351457c1'};
export const protectedSnapshot=()=>({old:qProtected(),...Object.fromEntries(['source','graphs','qa'].map(k=>[k,treeHashes(resolve(root,PATHS[k]))]))});
export function selectedValidationInputs(){
    const directory=resolve(root,PATHS.source),manifest=pin(directory),index=read(resolve(directory,'input-index.json')),
        wanted=new Map(index.filter(r=>r.reservedRole==='validation-new').map(r=>[r.inputLineSHA256,r])),selected=[];
    need(wanted.size===36,'public-validation-index36');
    // Select by role/hash BEFORE JSON parsing; TRAIN outcomes are never opened by this planner.
    for(const line of readFileSync(resolve(directory,'graph-inputs.jsonl'),'utf8').trimEnd().split('\n')){
        const item=wanted.get(digest(line+'\n'));if(!item)continue;const v=JSON.parse(line);
        need(v.geometry.candidateId===item.candidateId&&v.geometry.reservedRole==='validation-new'&&v.componentId===item.componentId
            &&v.observation.runStatus==='not-run'&&v.observation.evaluation===null&&!v.observation.sourceEnvelope,'validation-prelabel-binding');selected.push(v);
    }
    need(selected.length===36,'all-validation-lines');return{values:selected,index,manifest};
}
export function prepare({verifyOnly=false,log=()=>{}}={}){
    const before=protectedSnapshot();for(const k of ['source','qa','descent','tail','shortPrefix'])pin(PATHS[k]);pin(P52);
    const source=selectedValidationInputs(),q=read(resolve(root,PATHS.qa,'verification-report.json')),
        graphManifest=pin(PATHS.graphs,'data-manifest.json'),graphContext=read(resolve(root,PATHS.graphs,'context.json')),
        sourceContext=read(resolve(root,PATHS.source,'context.json'));
    need(q.allEngineeringChecksPassed&&q.freshChecks===375&&q.sourceContextHash===source.manifest.contextHash&&q.graphContextHash===graphManifest.contextHash,'P54Q-verified-prerequisite');
    need(digest(json(sourceContext))===source.manifest.contextHash&&digest(readFileSync(resolve(root,PATHS.graphs,'context.json')))===graphManifest.contextHash,'upstream-context');
    for(const[f,h]of Object.entries({...q.sourceHashes,...sourceContext.sourceHashes,...graphContext.codeHashes}))need(digest(readFileSync(resolve(root,f)))===h,'prerequisite-code-drift');
    const geometry=loadSupplement(PATHS.geometry),proposal=read(resolve(root,COVERAGE,'supplement-proposal.json')),
        old=read(resolve(root,P52,'generated-geometries.json')),original=new Map([...old.entries,...old.unpooledEntries].map(e=>[e.candidate.candidateId,e])),
        exclude=exclusions(),index=new Map(exclude.rows.map(r=>[r.candidateId,r])),{args}=loadLongInputs(),
        chosen=new Set(source.values.map(v=>v.geometry.candidateId)),byId=new Map(geometry.entries.map(e=>[e.row.candidateId,e])),entries=[];
    for(const v of source.values){const id=v.geometry.candidateId,e=byId.get(id),r=proposal.proposedRows.find(r=>r.candidateId===id);
        need(e?.row.reservedRole==='validation-new'&&r?.proposedRole==='proposed-independent-validation','original-reservation');
        const rebuilt=rebuildEntry(original.get(id),r,index.get(id),args);
        need(stable(rebuilt)===stable(e)&&stable(e.row)===stable(v.geometry),'byte-equivalent-GLB-port-release-rebuild');
        need(stable(e.row.static.physics)===stable(DIAGNOSTIC_PHYSICS)&&e.row.label.runStatus==='not-run'&&e.row.label.evaluation===null,'frozen-prelabel-physics');
        entries.push(e);if(entries.length%12===0)log('验证候选GLB/端口/支撑/释放点复核 '+entries.length+'/36');
    }
    const extra=[...read(resolve(root,PATHS.descent,'generated-pairs.json')).entries,...read(resolve(root,PATHS.tail,'generated-controls.json')).entries,
        ...read(resolve(root,PATHS.shortPrefix,'generated-controls.json')).entries],allFacts=[...exclude.rows.map(r=>r.facts),...extra.map(e=>e.facts)],
        components=componentsFor(allFacts),qAudit=read(resolve(root,PATHS.source,'component-audit.json')),
        trainIds=source.index.filter(r=>r.reservedRole==='train-new').map(r=>r.candidateId),validationIds=source.values.map(v=>v.geometry.candidateId),
        blockedComponents=new Set(exclude.rows.filter(r=>!['unused-unexposed-component','same-train-component-reserve'].includes(r.reserveClass)).map(r=>r.componentId)),
        blockedAliases=new Set(exclude.capacity.components.filter(c=>blockedComponents.has(c.componentId)).flatMap(c=>c.aliases));
    need(allFacts.length===1689&&stable(components)===stable(qAudit.allComponents),'complete-1689-fact-closure');
    validateNoLeakage(entries,components,trainIds,validationIds,blockedAliases);
    const pointer=read(resolve(root,PATHS.oldPhysical,'latest-report.json')),oldReport=resolve(root,PATHS.oldPhysical,pointer.reportDirectory);
    need(digest(readFileSync(resolve(oldReport,'output-manifest.json')))===pointer.manifestSHA256,'old-ledger-report');pin(oldReport);
    const progress=readFileSync(resolve(oldReport,'progress-index.jsonl'),'utf8').trimEnd().split('\n').map(JSON.parse),
        remaining=progress.filter(r=>r.runStatus==='not-run'),otherTrain=remaining.filter(r=>r.reservedRole==='train-new');
    need(progress.length===108&&remaining.length===96&&otherTrain.length===60&&progress.filter(r=>chosen.has(r.candidateId)).length===36
        &&progress.filter(r=>chosen.has(r.candidateId)).every(r=>r.runStatus==='not-run'&&!r.labelMask&&r.evaluation===null),'old96-progress-intact');
    const referenceRuntime='scripts/lib/horizon-diagnostic-rapier.mjs',referenceCode=readFileSync(resolve(root,referenceRuntime),'utf8');
    need(referenceCode.includes("reservedRole === 'train-new'")&&!referenceCode.includes("reservedRole === 'validation-new'"),'known-TRAIN-only-runtime-policy');
    const runtimeCode=sourceTreeHashes(resolve(root,referenceRuntime)),
        runtimeCodeSHA256=digest(json(runtimeCode)),meshContextSHA256=digest(json(geometry.runtimeInputs.assetMeshes)),
        order=deterministicOrder(entries),entryById=new Map(entries.map(e=>[e.row.candidateId,e])),
        bindings=order.map(row=>{const e=entryById.get(row.candidateId),contract=createHorizonContract(e.candidate,geometry.runtimeInputs.basinEvidence),
            semantic={candidateId:row.candidateId,reservedRole:'validation-new',trialIndex:0,candidateArtifactSHA256:digest(json(e.candidate)),
                graphInputSHA256:digest(json(e.row)),observerSemanticSHA256:digest(json(contract.semanticInput)),physicsSHA256:digest(json(DIAGNOSTIC_PHYSICS)),
                runtimeCodeSHA256,meshContextSHA256,geometryContextHash:geometry.contextHash};
            return{...row,...semantic,contractSHA256:e.contractSHA256,prospectiveSemanticContextSHA256:digest(json(semantic)),
                actualPhysicalContextHash:null,globalRawSHA256:digest(json(e.expectedGlobalRaw)),releaseStatus:e.release.status};}),
        executionSpec={version:VERSION,orderSeed:ORDER_SEED,role:'validation-new',candidateIds:bindings.map(r=>r.candidateId),
            candidateSemanticContexts:bindings.map(r=>[r.candidateId,r.prospectiveSemanticContextSHA256]),batches:3,batchSize:12,trialIndex:0,
            physics:DIAGNOSTIC_PHYSICS,observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
            futureMaximumTrials:36,keepAllFailures:true,stopOnExecutionErrorOrUnresolvedClaim:true,noAutomaticRetry:true,
            futureLedgerPolicy:'new versioned validation-only ledger after explicit approval; never append to old TRAIN-only ledger',
            outcomeReadsAllowedForPlanning:false,formalTrainingEligible:false},
        groups=[...new Set(bindings.map(r=>r.poolId))].map(poolId=>{const es=entries.filter(e=>e.row.poolId===poolId),pairs=hardPairs(es.map(e=>e.facts));
            need(es.length===4&&new Set(es.map(e=>stable(e.expectedGlobalRaw))).size===1&&pairs.length>0,'matched-pool-global-parity');
            return{poolId,componentId:es[0].componentId,mechanism:es[0].row.mechanism,candidateIds:es.map(e=>e.row.candidateId).sort(),staticSpatialPairs:pairs,
                captureOutcomesKnown:false,successfulTimePairLabelsKnown:false,formalTrainingEligible:false};}),
        runtimeCompatibility={referenceRuntime,referenceVersion:'horizon120-development-rapier-p53b-v1',referenceCodeSHA256:runtimeCode[referenceRuntime],
            currentRolePolicy:'train-new-only',validationRoleSupported:false,oldRuntimeMustRemainUnchanged:true,
            directReuseForValidationForbidden:true,relabelTrainRecordAsValidationForbidden:true,
            requiredBeforeExecution:['new versioned validation-only runtime and record validator',
                'same frozen gravity/friction, GLB colliders, initialization, integration and ordered capture semantics',
                'independent role/context/label tests and source-level physical-equation parity with the frozen TRAIN reference',
                'separate immutable validation execution context and fresh explicit user approval'],
            status:'blocked-pending-new-validation-role-runtime-and-QA',formalTrainingEligible:false},
        plan={version:VERSION,authorization:authorization(),runtimeCompatibility,executionSpec,executionSpecSHA256:digest(json(executionSpec)),runOrder:bindings,
            labelPolicy:{captured:'ordered first MK basin within frozen120s observation; no residence requirement',
                completePhysicalFailure:'valid captureLabel0; preserve raw observed diagnostics and full trajectory',
                notRunOrExecutionError:'no capture or regression target; isolate errors; never fabricate negative',
                successfulTime:'effectiveMotionTime only when actually captured',pairedTime:'only both captured; abs observed time gap >=0.5s useful ranking',
                independentValidationOnly:true,mayMoveIntoTraining:false,oldValidationRecycled:false,testOpened:false},
            futureRequiredArtifacts:['new explicit approval and immutable execution-context freeze','one durable claim and one verified result per fixed ID',
                'all raw successful/failed trajectories and result SHA-256','three batch checkpoints including true status counts',
                'independent raw-label QA and a NEW graph-data version; never overwrite P54-Q unlabelled graphs'],
            modelEvaluationPolicy:{authorizedNow:false,normalizationMustRemainTrain120Only:true,fitVocabularyOnValidation:false,
                noOutcomeBasedCandidateReplacement:true,freezeTrainingAndBaselineComparisonProtocolBeforeEvaluation:true,
                noTestOpening:true,noGeneralizationClaimFromGeometry:true},formalTrainingEligible:false},
        preview=previewResume(plan),byMechanism=Object.fromEntries(MECHANISMS.map(m=>[m,bindings.filter(r=>r.mechanism===m).length])),
        quality={version:VERSION,planningComplete:true,candidates:36,geometryRebuilt:36,uniqueCandidateIds:36,validationComponents:9,matchedPools:9,
            staticSpatialPairs:groups.reduce((s,g)=>s+g.staticSpatialPairs.length,0),byMechanism,
            batches:[0,1,2].map(n=>({batchIndex:n,candidates:bindings.filter(r=>r.batchIndex===n).length,byMechanism:Object.fromEntries(MECHANISMS.map(m=>[m,bindings.filter(r=>r.batchIndex===n&&r.mechanism===m).length]))})),
            functionalEntityCounts:[...new Set(bindings.map(r=>r.functionalEntities))].sort((a,b)=>a-b),orderedVisitCounts:[...new Set(bindings.map(r=>r.orderedVisits))].sort((a,b)=>a-b),
            fullStaticFacts:1689,fullComponents:components.length,trainComponents:qAudit.observedTrainComponents.length,noLineageOrResourceOrShapeLeakage:true,
            allPhysicsAndMeshHashesMatched:true,allReleasesVerified:true,noFallbackOrGuidanceIntroduced:true,
            physicalLabelsAvailable:0,notRun:36,executionErrors:0,captured:null,physicalFailureCount:null,usableObservedTimePairs:null,
            actualPhysicalContextCreated:false,newPhysicalRuns:0,optimizerSteps:0,validationOutcomeReads:0,testOutcomeReads:0,trainOutcomeReads:0,
            old96NotRun:96,otherTrain60Excluded:true,executionAuthorized:false,readyForSeparateExecutionApproval:false,
            validationRuntimeCompatible:false,needsNewValidationRoleRuntime:true,readyForValidationRuntimeImplementation:true,
            readyForTraining:false,readyForModelSelection:false,formalTrainingEligible:false};
    finite({plan,quality});
    const contents={'plan.json':json(plan),'candidate-bindings.json':json(bindings),'batches.json':json(quality.batches),
        'matched-pool-plan.json':json(groups),'resume-preview.json':json(preview),'quality-report.json':json(quality),
        'component-audit.json':json({allComponents:components,validationComponentIds:qAudit.validationComponents,trainComponentIds:qAudit.observedTrainComponents,
            blockedHistoricalAliases:[...blockedAliases].sort(),ancestorResourceShapeClosureApplied:true,statisticalIndependenceProven:false,outcomeFieldsUsed:false}),
        'validation-inputs.jsonl':source.values.map(json).join(''),'candidate-artifacts.json':json(entries.map(e=>({candidateId:e.row.candidateId,candidate:e.candidate}))),
        'excluded-train60.json':json(otherTrain.map(r=>({candidateId:r.candidateId,reservedRole:r.reservedRole,runStatus:r.runStatus,executionAuthorized:false}))),
        'runtime-inputs.json':json({...geometry.runtimeInputs,runtimeCodeHashes:runtimeCode,runtimeCodeSHA256,meshContextSHA256}),
        'protected-before.json':json(before)},
        context={version:VERSION,paths:PATHS,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),
            prerequisiteManifests:Object.fromEntries(Object.entries(PATHS).filter(([k])=>k!=='oldPhysical').map(([k,d])=>[d+'/'+(k==='graphs'?'data-manifest.json':'output-manifest.json'),
                digest(readFileSync(resolve(root,d,k==='graphs'?'data-manifest.json':'output-manifest.json')))])),
            oldProgressManifestSHA256:pointer.manifestSHA256,dataHashes:Object.fromEntries(Object.entries(contents).map(([f,c])=>[f,digest(c)])),
            executionSpecSHA256:plan.executionSpecSHA256,physicalTrialsAuthorizedNow:0,newPhysicalRuns:0,formalTrainingEligible:false},
        hash=digest(json(context)),output=resolve(root,'output/independent-validation36-plan/p54r-v1',hash.slice(0,16)),freeze=resolve(output,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString();
    const files={...contents,'context.json':json(context),'freeze-record.json':json({contextHash:hash,frozenAtUtc,beforeAnyNewValidationPhysicalRun:true,
        physicalTrialsAuthorizedNow:0,actualPhysicalContextCreated:false,formalTrainingEligible:false})};
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash:hash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(before)===stable(protectedSnapshot()),'protected-history-mutated');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash:hash,...quality};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only; no execution command');
    console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only',log:s=>console.error(s)}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
