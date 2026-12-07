import { readFileSync,mkdirSync,existsSync } from 'node:fs';import { resolve,relative } from 'node:path';import { fileURLToPath,pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { admissionProtectedSnapshot } from './audit-physical-training-admission.mjs';
import { exclusions } from './prepare-descent-controlled-pilot.mjs';
import { loadLongInputs } from './prepare-long-matched-geometry.mjs';
import { pin } from './prepare-horizon120-supplement.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { read,json,digest,immutable,sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { componentsFor,stable } from './lib/extended-scope-data-protocol.mjs';
import { VERSION,LIMITS,STOCK,need,generate } from './lib/short-prefix-reuse-geometry.mjs';
export const REVIEW='output/physical-training-admission/p54n-v1/63dd5ad20c9d0820';
export const REVIEW_QA='output/physical-training-admission-qa/p54n-v1/2026-10-23T08-53-11-687Z';
export const I='output/descent-controlled-geometry/p54i-v1/00ae71b54cb50200';
export const L='output/receiver-tail-controls/p54l-v1/75ea99c06f0cb366';
export const shortPrefixProtectedSnapshot=()=>({old:admissionProtectedSnapshot(),review:treeHashes(resolve(root,REVIEW)),qa:treeHashes(resolve(root,REVIEW_QA))});
export function loadStaticInputs(){
    pin(REVIEW);pin(REVIEW_QA);pin(I);pin(L);const qa=read(resolve(root,REVIEW_QA,'verification-report.json'));
    need(qa.allEngineeringChecksPassed&&qa.freshChecks===281&&qa.newPhysicalRuns===0&&!qa.testOpened,'P54N-prerequisite');
    for(const[f,h]of Object.entries(qa.sourceHashes))need(digest(readFileSync(resolve(root,f)))===h,'prior-source-drift');
    const {args,history}=loadLongInputs(),exclude=exclusions(),i=read(resolve(root,I,'generated-pairs.json')),l=read(resolve(root,L,'generated-controls.json')),
        oldFacts=[...exclude.rows.map(r=>r.facts),...i.entries.map(e=>e.facts),...l.entries.map(e=>e.facts)],
        reference=i.entries.find(e=>e.row.mechanism==='reuse-before-lower-ground-receiver'&&e.candidate.recipe.arm==='early'),
        upper=reference.candidate.recipe.early?.length??reference.row.static.entities.filter(e=>e.layer===1).length,
        reuse=reference.row.static.visits.slice(upper,upper+2),
        reuseTurnWord=reuse.filter(v=>v.inputDir!==v.outputDir).map(v=>['','R','U','L'][(v.outputDir-v.inputDir+4)%4]).join('');
    need(reference&&upper===18&&reuse.length===2&&reuse.map(v=>v.instanceId).join(',')==='e0,e1'
        &&stable(reference.row.static.inventory)===stable(STOCK),'registered-static-reference');
    const oldLayouts=new Set([...oldFacts.map(f=>f.layoutHash),...history.aliases.filter(a=>a.startsWith('layout:')).map(a=>a.slice(7))]);
    return{args,oldFacts,blockedAliases:exclude.blockedAliases,blockedComponents:exclude.blockedComponents,oldLayouts,
        oldLegacyLayouts:new Set(history.canonicalLayoutSignatures),resourceHash:reference.facts.resourceHash,reuseTurnWord,
        referenceCandidateId:reference.row.candidateId,runtimeInputs:read(resolve(root,I,'runtime-inputs.json'))};
}
export function prepare({verifyOnly=false,log=()=>{},...extra}={}){
    need(typeof verifyOnly==='boolean'&&!Object.keys(extra).length,'no-physics-or-limit-overrides');
    const before=shortPrefixProtectedSnapshot(),inputs=loadStaticInputs(),sourceHashes=sourceTreeHashes(fileURLToPath(import.meta.url)),
        protocol={version:VERSION,limits:LIMITS,availableInventory:STOCK,physics:inputs.oldFacts.length?read(resolve(root,I,'context.json')).physics:null,
            objective:'fixed23 functional entities, shorter upper prefix, two matched lower-tail layouts; geometry only, no claim about capture/time',
            withinPairControls:['same initial state, entire prefix through receiver, reused channels, registered descent and release',
                'same used model inventory including supports,23 entities and25 ordered visits','same real MK input, ordered turn word and raw136 globals'],
            acrossUpperLengthResiduals:'support counts, total lower path and global tensors differ; only within-pair comparisons are strictly matched',
            selection:'deterministic bounded static enumeration; heldout aliases prefiltered symbolically before candidate construction, verified after real graph build',
            fullWorkingClosure:'all successfully built entries including unselected/rejected-pair arms; not only accepted candidates',
            referenceCandidateId:inputs.referenceCandidateId,referencePurpose:'static registered reuse directions/resource only, not a physics-outcome-selected parent',
            registeredReuseTurnWord:inputs.reuseTurnWord,
            sourceAllocation:'TRAIN-only; new roots describe genuinely new recipes, not independent components; full old/new heldout/quarantine closure excluded',
            authorization:{maximumAcceptedCandidates:12,physicalRuns:0,trainingRuns:0,old96Authorized:false,testOpened:false},
            futurePhysicalReview:{maximumProspectiveTrials:12,separateFrozenExecutionPlanRequired:true,oneTrialEach:true,retainAllFailures:true,
                compareSuccessfulTimeOnlyWhenBothCaptured:true,minimumUsefulTimeGapSeconds:0.5,noPhysicsOverrides:true,noPrefixSplicing:true},formalTrainingEligible:false},
        planContext={version:VERSION,protocol,sourceHashes,priorReviewManifestSHA256:digest(readFileSync(resolve(root,REVIEW,'output-manifest.json'))),
            priorQaManifestSHA256:digest(readFileSync(resolve(root,REVIEW_QA,'output-manifest.json'))),
            protectedSnapshotSHA256:digest(json(before)),sourceFactsSHA256:digest(json(inputs.oldFacts)),
            blockedAliasesSHA256:digest(json([...inputs.blockedAliases].sort())),referenceGeometryManifestSHA256:digest(readFileSync(resolve(root,I,'output-manifest.json')))},
        planHash=digest(json(planContext)),plan=resolve(root,'output/short-prefix-reuse-geometry-plan/p54o-v1',planHash.slice(0,16)),freeze=resolve(plan,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString(),planFiles={'context.json':json(planContext),'protocol.json':json(protocol),
            'freeze-record.json':json({planHash,frozenAtUtc,beforeAnyCandidateBuild:true,physicalRunsAuthorized:0,formalTrainingEligible:false})};
    if(!verifyOnly)mkdirSync(plan,{recursive:true});for(const[f,c]of Object.entries(planFiles))immutable(resolve(plan,f),c,verifyOnly);
    immutable(resolve(plan,'output-manifest.json'),json({contextHash:planHash,files:Object.fromEntries(Object.entries(planFiles).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    const result=generate(inputs.args,{...inputs,log}),all=componentsFor([...inputs.oldFacts,...result.workingEntries.map(e=>e.facts)]),
        selected=new Set(result.entries.map(e=>e.row.candidateId)),touched=all.filter(c=>c.candidateIds.some(id=>selected.has(id)));
    need(touched.every(c=>!c.aliases.some(a=>inputs.blockedAliases.has(a))),'full-working-transitive-heldout-overlap');
    for(const[model,e]of Object.entries(inputs.runtimeInputs.assetMeshes))need(digest(readFileSync(resolve(root,'assets/models/edited',model)))===e.sha256,'real-mesh-drift');
    const quality={version:VERSION,newCandidates:result.entries.length,pairs:result.pairs.length,geometryCapacityComplete:result.geometryCapacityComplete,
        byUpperEntities:Object.fromEntries(LIMITS.upperLengths.map(n=>[n,{candidates:result.pairs.filter(p=>p.upperEntities===n).length*2,
            pairs:result.pairs.filter(p=>p.upperEntities===n).length,firstDescentIndex:n-1,totalFunctionalEntities:23,orderedVisits:25}])),
        allLabelsNotRunAndMasked:true,strictSpatialGlobalParityPairs:result.pairs.length,fullWorkingEntries:result.workingEntries.length,
        fullWorkingComponents:all.length,sourceStaticRecords:inputs.oldFacts.length,touchedTrainComponents:touched.length,
        blockedSourceComponents:inputs.blockedComponents.size,heldoutOrQuarantineOverlap:false,independentTasksProven:false,
        geometryDoesNotProveCapture:true,readyForGeometryQA:result.geometryCapacityComplete,readyForPhysics:false,readyForTraining:false,
        newPhysicalRuns:0,optimizerSteps:0,newModelsTrained:0,validationLabelReads:0,testLabelReads:0,old96NotRun:96,testOpened:false,formalTrainingEligible:false},
        files={'generated-controls.json':json(result),'pair-controls.json':json(result.pairs),'graph-inputs.jsonl':result.entries.map(e=>json({...e.row,expectedGlobalRaw:e.expectedGlobalRaw})).join(''),
            'runtime-inputs.json':json(inputs.runtimeInputs),'geometry-quality-report.json':json(quality),'protected-before.json':json(before),
            'component-audit.json':json({allComponents:all,sourceStaticRecords:inputs.oldFacts.length,newWorkingIds:result.workingEntries.map(e=>e.row.candidateId),
                acceptedIds:[...selected],touchedTrainComponentIds:touched.map(c=>c.componentId),blockedSourceComponentIds:[...inputs.blockedComponents].sort(),
                heldoutAliasesSHA256:planContext.blockedAliasesSHA256,outcomeFieldsUsed:false}),
            'plan-reference.json':json({directory:relative(root,plan).replaceAll('\\','/'),contextHash:planHash,
                manifestSHA256:digest(readFileSync(resolve(plan,'output-manifest.json')))})},
        context={version:VERSION,sourceHashes,planHash,dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            protectedSnapshotSHA256:digest(json(before)),newPhysicalRuns:0,testOpened:false,formalTrainingEligible:false},
        contextHash=digest(json(context)),output=resolve(root,'output/short-prefix-reuse-geometry/p54o-v1',contextHash.slice(0,16));
    files['context.json']=json(context);if(!verifyOnly)mkdirSync(output,{recursive:true});
    for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(shortPrefixProtectedSnapshot())===stable(before),'history-or-physical-results-changed');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash,plan:relative(root,plan).replaceAll('\\','/'),planHash,...quality,
        pairBuildAttempts:result.pairBuildAttempts,preconstructionFilteredRecipes:result.preconstructionFilteredRecipes,rejections:result.rejections.length};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only');
    console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only',log:s=>process.stderr.write(s+'\n')}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
