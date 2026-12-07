// Versioned runtime implementation blueprint; never initializes Rapier or creates results.
import {readFileSync,existsSync,mkdirSync} from 'node:fs';import {resolve,relative} from 'node:path';import {fileURLToPath,pathToFileURL} from 'node:url';
import {root} from './run-balanced-physical-batch.mjs';
import {protectedSnapshot as priorProtected} from './prepare-independent-validation36.mjs';import {treeHashes} from './run-remaining-balanced-physical.mjs';
import {read,json,digest,immutable,sourceTreeHashes} from './lib/physical-pilot-files.mjs';import {stable} from './lib/extended-scope-data-protocol.mjs';
import {PLAN,PLAN_QA,REFERENCE,RUNTIME,VERSION,loadValidation36Interface,optionsForCandidate} from './lib/validation36-runtime-interface.mjs';
import {VALIDATION_RUNTIME_VERSION} from './lib/horizon-validation-rapier.mjs';
export const protectedSnapshot=()=>({old:priorProtected(),plan:treeHashes(resolve(root,PLAN)),planQa:treeHashes(resolve(root,PLAN_QA))});
const need=(ok,msg)=>{if(!ok)throw Error('P54S-prepare-'+msg);};
export function prepare({verifyOnly=false}={}){
    const before=protectedSnapshot(),s=loadValidation36Interface(),bindings=s.bindings.map(b=>({...b,validationRuntimeVersion:VALIDATION_RUNTIME_VERSION,
        sourceContextHash:s.planContextHash,actualPhysicalContextHash:null,executionAuthorized:false}));
    for(const b of bindings)need(optionsForCandidate(s,b.candidateId,{physicalContextHash:'a'.repeat(64),prospectiveSemanticContextSHA256:b.prospectiveSemanticContextSHA256}).reservedRole==='validation-new','options-contract');
    const policy={version:VERSION,implementation:'new validation-only runtime; metadata-only changes from frozen TRAIN reference',
        authorization:{physicalTrials:0,modelTraining:0,modelInference:0,testOpenings:0},
        userIntent:'implement runtime and verify consistency only; do not start36 real trials',
        futureExecutionRequirements:['fresh explicit approval limited to frozen36','new validation-only immutable execution context and batch driver',
            '3 batches12, one trial each, durable claims/results, stop on errors or unresolved attempts','all observed failures retained; never relabel TRAIN records'],
        optionsAreNotPermission:true,lowLevelRuntimeNotAnAuthorizedBatchDriver:true,formalTrainingEligible:false},
        quality={version:VERSION,runtimeVersion:VALIDATION_RUNTIME_VERSION,candidates:36,planContextHash:s.planContextHash,
            validationRoleImplemented:true,trainRoleRejected:true,sourceParityExact:true,physicsChanged:false,oldRuntimeChanged:false,
            all36CandidateBindingsVerified:true,allGLBHashesVerified:true,actualPhysicalContextCreated:false,physicalLabelsAvailable:0,notRun:36,
            newPhysicalRuns:0,realRapierWorldsCreated:0,optimizerSteps:0,gnnInferenceRuns:0,executionAuthorized:false,
            sourceLevelParityProven:true,mockBranchParity:'pending-fresh-QA',realEngineNumericalParityTested:false,
            readyForRuntimeQA:true,readyForSeparateBoundedExecutionApproval:false,readyForTraining:false,formalTrainingEligible:false},
        files={'policy.json':json(policy),'candidate-bindings.json':json(bindings),'source-parity.json':json(s.parity),
            'quality-report.json':json(quality),'runtime-reference.json':json({reference:REFERENCE,referenceSHA256:digest(readFileSync(resolve(root,REFERENCE))),
                validation:RUNTIME,validationSHA256:digest(readFileSync(resolve(root,RUNTIME))),referenceRuntimeVersion:s.plan.runtimeCompatibility.referenceVersion,
                validationRuntimeVersion:VALIDATION_RUNTIME_VERSION,physics:s.plan.executionSpec.physics}),
            'plan-reference.json':json({directory:PLAN,contextHash:s.planContextHash,manifestSHA256:s.planManifestSHA256,qaDirectory:PLAN_QA}),
            'protected-before.json':json(before)},
        context={version:VERSION,sourceHashes:sourceTreeHashes(fileURLToPath(import.meta.url)),dataHashes:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)])),
            planContextHash:s.planContextHash,planManifestSHA256:s.planManifestSHA256,physicalTrialsAuthorized:0,newPhysicalRuns:0,formalTrainingEligible:false},
        hash=digest(json(context)),output=resolve(root,'output/validation36-runtime/p54s-v1',hash.slice(0,16)),freeze=resolve(output,'freeze-record.json'),
        frozenAtUtc=existsSync(freeze)?read(freeze).frozenAtUtc:new Date().toISOString();
    files['context.json']=json(context);files['freeze-record.json']=json({contextHash:hash,frozenAtUtc,beforeAnyValidationRun:true,physicalTrialsAuthorized:0,formalTrainingEligible:false});
    if(!verifyOnly)mkdirSync(output,{recursive:true});for(const[f,c]of Object.entries(files))immutable(resolve(output,f),c,verifyOnly);
    immutable(resolve(output,'output-manifest.json'),json({contextHash:hash,files:Object.fromEntries(Object.entries(files).map(([f,c])=>[f,digest(c)]))}),verifyOnly);
    need(stable(before)===stable(protectedSnapshot()),'protected-history-mutated');
    return{output:relative(root,output).replaceAll('\\','/'),contextHash:hash,...quality};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){try{
    const a=process.argv.slice(2);need(a.length===1&&['--prepare-only','--verify-only'].includes(a[0]),'usage --prepare-only | --verify-only; no --run');
    console.log(JSON.stringify(prepare({verifyOnly:a[0]==='--verify-only'}),null,2));
}catch(e){console.error(e.stack);process.exitCode=1;}}
