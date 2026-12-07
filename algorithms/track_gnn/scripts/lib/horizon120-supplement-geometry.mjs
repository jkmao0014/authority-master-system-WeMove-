// Rebuild fixed P54-F identities; never call geometry search/generation factories.
import { developmentEntry,auditLongEntry } from './long-matched-geometry.mjs';
import { extendedFacts } from './extended-scope-geometry.mjs';
import { rawGlobalVector } from './matched-time-geometry.mjs';
import { factAliases,stable,fingerprint,hardPairs } from './extended-scope-data-protocol.mjs';
import { digest,json } from './physical-pilot-files.mjs';
import { createHorizonContract,DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION }
    from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export const VERSION='fixed108-horizon120-supplement-geometry-p54g-v1';
export const need=(ok,why)=>{if(!ok)throw Error('P54G-'+why);};
export const roleFor=role=>{need(['proposed-train-extension','proposed-independent-validation'].includes(role),'proposal-role');
    return role==='proposed-train-extension'?'train-new':'validation-new';};

export function rebuildEntry(source,proposal,index,args){
    need(source.candidate.candidateId===proposal.candidateId&&source.row.candidateId===index.candidateId,'source-id');
    need(digest(json(source.row))===index.originalStaticRowSHA256,'source-static-hash');
    need(source.row.static.physics.maxTime===60&&source.row.label.runStatus==='not-run'&&source.row.label.evaluation===null,'60s-prelabel-only');
    auditLongEntry(source,args); // Rebuild real GLB graph, registered ports, inventory, bounds, support and release.
    const fresh=developmentEntry(source.candidate,args),contract=createHorizonContract(fresh.candidate,args.basinEvidence);
    need(fresh.release.status==='reference-clearance-compatible','release');
    const row={...fresh.row,reservedRole:roleFor(proposal.proposedRole),
        static:{...fresh.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...fresh.row.provenance,protocolVersion:VERSION,datasetVersion:VERSION,
            observerVersion:HORIZON_OBSERVER_VERSION,labelSemanticsVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
            source60StaticSHA256:index.originalStaticRowSHA256,sourceProposalRole:proposal.proposedRole,
            componentId:proposal.componentId,admissionState:'prelabel-only-no-physical-label'}};
    const result={candidate:fresh.candidate,row,release:fresh.release,expectedGlobalRaw:rawGlobalVector(row.static),
        spatialWalkFingerprint:fresh.spatialWalkFingerprint,contractSHA256:fingerprint(contract.semanticInput),
        componentId:proposal.componentId,source60StaticSHA256:index.originalStaticRowSHA256,formalTrainingEligible:false};
    result.facts=extendedFacts(result);
    need(stable(factAliases(result.facts))===stable(factAliases(source.facts))&&result.facts.layoutHash===source.facts.layoutHash,'layout-or-family-changed');
    need(digest(json(result.candidate))===digest(json(source.candidate)),'candidate-changed');
    need(result.facts.taskContextHash!==source.facts.taskContextHash&&result.facts.globalStaticFingerprint!==source.facts.globalStaticFingerprint,'horizon-not-bound');
    need(stable(result.row.static.initialPosition)===stable(source.row.static.initialPosition),'initialization-changed');
    return result;
}

export function auditMatchedGroups(entries,proposal){
    const byId=new Map(entries.map(e=>[e.row.candidateId,e]));
    need(entries.length===108&&byId.size===108,'fixed108-count');
    const assignments=new Map(),groups=[];
    for(const group of proposal.selectedGroups){
        const rows=group.candidateIds.map(id=>byId.get(id));need(rows.length===4&&rows.every(Boolean),'matched-four');
        need(new Set(rows.map(e=>e.facts.layoutHash)).size===4,'distinct-layouts');
        need(new Set(rows.map(e=>stable(e.expectedGlobalRaw))).size===1,'120s-global-parity');
        const roles=new Set(rows.map(e=>e.row.reservedRole));need(roles.size===1&&[...roles][0]===roleFor(group.proposedRole),'role-correspondence');
        const pairSet=new Set(hardPairs(rows.map(e=>e.facts)).map(stable));
        need(pairSet.has(stable([...group.prelabelSpatialPair].sort())),'predeclared-spatial-pair');
        if(!assignments.has(group.componentId))assignments.set(group.componentId,new Set());assignments.get(group.componentId).add([...roles][0]);
        groups.push({componentId:group.componentId,poolId:group.poolId,mechanism:group.mechanism,reservedRole:[...roles][0],
            candidateIds:group.candidateIds,hardPairs:[...pairSet].map(JSON.parse),globalRawSHA256:digest(json(rows[0].expectedGlobalRaw))});
    }
    need(groups.length===27&&[...assignments.values()].every(v=>v.size===1),'component-leakage');
    for(const field of ['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId']){
        const train=new Set(entries.filter(e=>e.row.reservedRole==='train-new').map(e=>e.row[field]));
        need(!entries.filter(e=>e.row.reservedRole==='validation-new').some(e=>train.has(e.row[field])),'new-grouping-leakage:'+field);
    }
    return groups;
}
