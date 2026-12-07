// P54-R: pure planning/preview only. No physical engine, ledger writes or training.
import {digest,json} from './physical-pilot-files.mjs';
import {stable,MECHANISMS} from './extended-scope-data-protocol.mjs';
export const VERSION='independent-validation36-preflight-plan-p54r-v1';
export const ORDER_SEED=20261023;
export const need=(ok,why)=>{if(!ok)throw Error('P54R-'+why);};
export const authorization=()=>({state:'planning-only-user-declined-execution-this-turn',physicalTrialsAuthorizedNow:0,
    futureProposedMaximumTrials:36,futureProposedPerCandidate:1,trainingRunsAuthorizedNow:0,modelEvaluationsAuthorizedNow:0,
    testOpeningsAuthorizedNow:0,remainingTrain60Authorized:false,oldLedgerWritesAllowed:false,
    requiresNewExplicitUserExecutionApproval:true,formalTrainingEligible:false});

export function deterministicOrder(entries){
    need(entries.length===36&&new Set(entries.map(e=>e.row.candidateId)).size===36,'exact36-unique');
    const pools=new Map();
    for(const e of entries){need(e.row.reservedRole==='validation-new'&&MECHANISMS.includes(e.row.mechanism),'validation-role-mechanism');
        if(!pools.has(e.row.poolId))pools.set(e.row.poolId,[]);pools.get(e.row.poolId).push(e);}
    need(pools.size===9&&[...pools.values()].every(es=>es.length===4&&new Set(es.map(e=>e.row.mechanism)).size===1
        &&new Set(es.map(e=>e.componentId)).size===1),'nine-intact-pools');
    const groups=MECHANISMS.map(m=>[...pools].filter(([,es])=>es[0].row.mechanism===m)
        .sort(([a],[b])=>digest(json([ORDER_SEED,a])).localeCompare(digest(json([ORDER_SEED,b])))));
    need(groups.every(g=>g.length===3),'three-pools-per-mechanism');
    return [0,1,2].flatMap(batch=>groups.flatMap(g=>g[batch][1].slice().sort((a,b)=>a.row.candidateId.localeCompare(b.row.candidateId))
        .map(e=>({candidateId:e.row.candidateId,reservedRole:'validation-new',poolId:e.row.poolId,componentId:e.componentId,
            mechanism:e.row.mechanism,batchIndex:batch,trialIndex:0,functionalEntities:e.facts.functionalEntities,
            supportEntities:e.facts.supportEntities,orderedVisits:e.facts.orderedVisits,runStatus:'not-run',labelMask:false,
            executionAuthorized:false,formalTrainingEligible:false})))).map((r,runIndex)=>({...r,runIndex}));
}

export function validateNoLeakage(entries,components,trainIds,validationIds,blockedAliases){
    need(entries.length===36&&validationIds.length===36&&new Set(validationIds).size===36,'validation-list36');
    const byId=new Map(components.flatMap(c=>c.candidateIds.map(id=>[id,c]))),validation=new Set(validationIds),train=new Set(trainIds);
    need(train.size===120&&!trainIds.some(id=>validation.has(id)),'train-validation-id-overlap');
    need(new Set(entries.map(e=>e.row.candidateId)).size===36&&entries.every(e=>validation.has(e.row.candidateId)
        &&e.row.reservedRole==='validation-new'&&byId.get(e.row.candidateId)?.componentId===e.componentId),'role-and-component-binding');
    const touched=[...new Set(validationIds.map(id=>byId.get(id)))];need(touched.length===9&&!touched.includes(undefined),'nine-validation-components');
    need(touched.every(c=>!c.candidateIds.some(id=>train.has(id))&&!c.aliases.some(a=>blockedAliases.has(a))),'train-history-quarantine-component-leakage');
    return true;
}

export function assertExecutionNotAuthorized(plan){
    need(stable(plan.authorization)===stable(authorization()),'authorization-record-drift');
    throw Error('P54R-execution-not-authorized: planning only; a new separately approved execution version is required');
}

// Metadata-only preview. It cannot create claims, results, physics worlds or authority.
export function previewResume(plan,checkpoint={executionSpecSHA256:plan.executionSpecSHA256,rows:[]}){
    need(checkpoint.executionSpecSHA256===plan.executionSpecSHA256&&Array.isArray(checkpoint.rows),'checkpoint-context');
    const byId=new Map(plan.runOrder.map(r=>[r.candidateId,r])),seen=new Map();
    for(const r of checkpoint.rows){const p=byId.get(r.candidateId);
        need(p&&!seen.has(r.candidateId)&&r.reservedRole==='validation-new'&&r.trialIndex===0,'checkpoint-id-role-trial');
        need(r.prospectiveSemanticContextSHA256===p.prospectiveSemanticContextSHA256,'candidate-context-mismatch');
        need(['completed','execution-error','interrupted-unresolved','not-run'].includes(r.runStatus),'checkpoint-status');
        if(['completed','execution-error'].includes(r.runStatus))need(/^[a-f0-9]{64}$/.test(r.recordSHA256),'record-hash-required');
        need(!('evaluation' in r)&&!('captured' in r),'preview-metadata-only');seen.set(r.candidateId,r);
    }
    const pending=[],recorded=[],quarantined=[];
    for(const p of plan.runOrder){const r=seen.get(p.candidateId);if(!r||r.runStatus==='not-run')pending.push(p.candidateId);
        else if(r.runStatus==='completed')recorded.push(p.candidateId);else quarantined.push({candidateId:p.candidateId,reason:r.runStatus});}
    return {previewOnly:true,executionAuthorized:false,physicalTrialsExecuted:0,wouldBePendingCandidateIds:pending,
        alreadyRecordedCandidateIds:recorded,quarantined,automaticRetryCandidateIds:[],
        requiresManualReviewBeforeAnyFutureResume:quarantined.length>0,formalTrainingEligible:false};
}
