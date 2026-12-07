// P54-S fixed36 identity/context boundary. Options are NOT execution permission.
import {readFileSync} from 'node:fs';import {resolve} from 'node:path';
import {root} from '../run-balanced-physical-batch.mjs';import {pin} from '../prepare-horizon120-supplement.mjs';
import {read,json,digest} from './physical-pilot-files.mjs';
import {stable} from './extended-scope-data-protocol.mjs';
import {verifySourceParity} from './validation-runtime-parity.mjs';
import {DIAGNOSTIC_PHYSICS} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const PLAN='output/independent-validation36-plan/p54r-v1/3e474f07dc0e0d0f';
export const PLAN_QA='output/independent-validation36-plan-qa/p54r-v1/2026-10-23T14-51-01-913Z';
export const REFERENCE='scripts/lib/horizon-diagnostic-rapier.mjs';
export const RUNTIME='scripts/lib/horizon-validation-rapier.mjs';
export const VERSION='fixed36-validation-runtime-interface-p54s-v1';
const need=(ok,msg)=>{if(!ok)throw Error('P54S-'+msg);};
export function loadValidation36Interface(){
    const manifest=pin(PLAN);pin(PLAN_QA);const plan=read(resolve(root,PLAN,'plan.json')),context=read(resolve(root,PLAN,'context.json')),
        qa=read(resolve(root,PLAN_QA,'verification-report.json'));
    need(manifest.contextHash===digest(readFileSync(resolve(root,PLAN,'context.json')))&&manifest.contextHash===qa.planContextHash
        &&qa.allEngineeringChecksPassed&&qa.freshChecks===103&&qa.newPhysicalRuns===0,'frozen-plan-and-QA');
    for(const[f,h]of Object.entries({...context.sourceHashes,...qa.sourceHashes}))need(digest(readFileSync(resolve(root,f)))===h,'plan-source-drift');
    need(digest(readFileSync(resolve(root,REFERENCE)))===plan.runtimeCompatibility.referenceCodeSHA256,'frozen-reference-drift');
    const parity=verifySourceParity(readFileSync(resolve(root,REFERENCE),'utf8'),readFileSync(resolve(root,RUNTIME),'utf8')),
        artifacts=read(resolve(root,PLAN,'candidate-artifacts.json')),bindings=read(resolve(root,PLAN,'candidate-bindings.json')),
        runtime=read(resolve(root,PLAN,'runtime-inputs.json')),byId=new Map(artifacts.map(e=>[e.candidateId,e.candidate])),
        bindingById=new Map(bindings.map(e=>[e.candidateId,e]));
    need(byId.size===36&&bindingById.size===36&&stable(plan.runOrder)===stable(bindings)
        &&stable(plan.executionSpec.physics)===stable(DIAGNOSTIC_PHYSICS),'fixed36-context');
    for(const b of bindings)need(b.reservedRole==='validation-new'&&byId.has(b.candidateId)
        &&digest(json(byId.get(b.candidateId)))===b.candidateArtifactSHA256,'fixed-candidate-hash');
    for(const[m,h]of Object.entries(runtime.assetMeshes))need(digest(readFileSync(resolve(root,'assets/models/edited',m)))===h.sha256,'GLB-drift');
    return{version:VERSION,plan,planContextHash:manifest.contextHash,planManifestSHA256:digest(readFileSync(resolve(root,PLAN,'output-manifest.json'))),
        bindings,byId,bindingById,runtime,parity,executionAuthorized:false,actualPhysicalContextHash:null};
}
export function assertCandidateBinding(state,id,candidate,semanticContext){
    const b=state.bindingById.get(id);
    need(b&&b.reservedRole==='validation-new'&&candidate?.candidateId===id,'candidate-outside-frozen-validation36');
    need(digest(json(candidate))===b.candidateArtifactSHA256,'candidate-content-mismatch');
    need(semanticContext===b.prospectiveSemanticContextSHA256,'candidate-semantic-context-mismatch');return b;
}
export function optionsForCandidate(state,id,request){
    const {physicalContextHash,prospectiveSemanticContextSHA256,...extra}=request??{};
    need(!Object.keys(extra).length&&typeof physicalContextHash==='string'&&/^[a-f0-9]{64}$/.test(physicalContextHash),'context-or-override');
    assertCandidateBinding(state,id,state.byId.get(id),prospectiveSemanticContextSHA256);
    return{root,basinEvidence:structuredClone(state.runtime.basinEvidence),physicalContextHash,sourceContextHash:state.planContextHash,reservedRole:'validation-new'};
}
export function assertCurrentExecutionDisabled(state){
    need(state.executionAuthorized===false&&state.actualPhysicalContextHash===null,'unrecognized-execution-authority');
    throw Error('P54S-no-execution-approval: runtime preflight only; separately approved batch driver/context required');
}
