// Static provenance only. No outcome, model, simulation or optimizer API.
import {createHash} from 'node:crypto';
import {routeSignatures,structuralFeatures} from './physical-data-capacity.mjs';
import {canonicalTurns,turnWord,resourceFingerprint,layoutFingerprint} from './matched-time-data-protocol.mjs';
import {physicalLayoutSignature} from './multilayer-batch-candidates.mjs';
export const VERSION='relative-physical-lineage-reservation-v1',SEED=20261025;
export const ROLES=['train-proposed','validation-proposed','test-proposed'],LENGTHS=[12,16,20,24];
const need=(x,m)=>{if(!x)throw Error('relative-lineage: '+m);};
export const stable=v=>Array.isArray(v)?'['+v.map(stable).join(',')+']':v&&typeof v==='object'?'{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+':'+stable(v[k])).join(',')+'}':JSON.stringify(v);
export const sha=b=>createHash('sha256').update(b).digest('hex');
export function staticRecord(entry,{historical=true,source='',taskId=null,selected=false}={}){
    const r=entry.row,s=r.static,c=entry.candidate,first=s.visits[0];
    need(r.candidateId===c.candidateId&&r.label?.runStatus==='not-run'&&r.label.evaluation===null&&r.label.executionError===null,'requires original unlabelled static row');
    need(entry.evaluation==null&&r.formalTrainingEligible===false,'no observed result may enter static index');
    const resource=resourceFingerprint({inventory:s.inventory,workspace:s.workspace,startModel:first.modelName,startMode:first.modeId}),
        geometry=routeSignatures(r),shape=canonicalTurns(turnWord(s.visits)),aliases=['candidate:'+r.candidateId,'resource:'+resource,'shape:'+shape,
            'layout:'+layoutFingerprint(c),'canonical-layout:'+physicalLayoutSignature(c),'geometry-family:'+geometry.geometryFamilyHash];
    const placeholders=[];
    for(const k of ['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId']){
        need(typeof r[k]==='string'&&r[k].length>0,'missing original identity '+k);
        if(/unassigned|preflight-only/.test(r[k]))placeholders.push(k+':'+r[k]);else aliases.push(k+':'+r[k]);
    }
    const parentId=c.ancestry?.candidateId??r.ancestry?.candidateId??null;if(parentId)aliases.push('candidate:'+parentId);
    return{id:r.candidateId,parentId,aliases:[...new Set(aliases)].sort(),historical,selected,taskId,source,
        resourceHash:resource,geometryFamilyHash:geometry.geometryFamilyHash,shape,placeholders,
        features:structuralFeatures(r),originalRole:r.reservedRole,originalIds:Object.fromEntries(['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId'].map(k=>[k,r[k]]))};
}
export function closeStaticRecords(records){
    const parent=records.map((_,i)=>i),find=i=>{while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i];}return i;},
        union=(a,b)=>{a=find(a);b=find(b);if(a!==b)parent[Math.max(a,b)]=Math.min(a,b);},owners=new Map(),ids=new Set(records.map(r=>r.id));
    records.forEach((r,i)=>{need(Array.isArray(r.aliases)&&r.aliases.includes('candidate:'+r.id),'candidate alias required');
        for(const a of r.aliases){if(owners.has(a))union(i,owners.get(a));else owners.set(a,i);}});
    const groups=new Map();records.forEach((r,i)=>{const k=find(i);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r);});
    return [...groups.values()].map(rows=>{
        const aliases=[...new Set(rows.flatMap(r=>r.aliases))].sort(),allIds=[...new Set(rows.map(r=>r.id))].sort(),history=rows.filter(r=>r.historical),selected=rows.filter(r=>r.selected);
        return{componentId:sha(stable(aliases)),candidateIds:allIds,aliases,historicalIds:[...new Set(history.map(r=>r.id))].sort(),
            selectedCandidateIds:[...new Set(selected.map(r=>r.id))].sort(),taskIds:[...new Set(selected.map(r=>r.taskId))].sort(),
            lengths:[...new Set(selected.map(r=>r.features.functionalEntities))].sort((a,b)=>a-b),
            missingAncestors:[...new Set(rows.map(r=>r.parentId).filter(p=>p&&!ids.has(p)))].sort(),
            unresolvedPlaceholders:[...new Set(selected.flatMap(r=>r.placeholders))].sort(),
            historySources:[...new Set(history.map(r=>r.source))].sort()};
    }).sort((a,b)=>a.componentId.localeCompare(b.componentId));
}
export function proposeStratifiedReservation(groups){
    const selected=groups.filter(g=>g.selectedCandidateIds.length),fresh=selected.filter(g=>!g.historicalIds.length&&!g.missingAncestors.length&&!g.unresolvedPlaceholders.length),
        byLength=Object.fromEntries(LENGTHS.map(n=>[n,fresh.filter(g=>g.lengths.length===1&&g.lengths[0]===n)]));
    const blockers=[];
    if(selected.some(g=>g.historicalIds.length))blockers.push('historical-task-or-family-overlap');
    if(selected.some(g=>g.missingAncestors.length))blockers.push('missing-ancestor-evidence');
    if(selected.some(g=>g.unresolvedPlaceholders.length))blockers.push('raw-family-identities-not-finalized');
    if(fresh.some(g=>g.lengths.length!==1))blockers.push('cross-length-component-requires-new-stratification-plan');
    if(LENGTHS.some(n=>byLength[n].length<3))blockers.push('fewer-than-three-independent-components-per-length');
    // A 6/3/3 split cannot put all four lengths into both three-component holdouts.
    const minimum={perRoleComponents:4,totalComponents:12,roles:ROLES,lengths:LENGTHS,minimumComponentsPerLength:3,
        sixThreeThreeSatisfiesFullLengthCoverage:false};
    if(blockers.length)return{status:'withheld-not-an-independent-dataset',assignments:[],blockers,minimum,
        eligibleFreshComponents:fresh.length,eligibleByLength:Object.fromEntries(LENGTHS.map(n=>[n,byLength[n].length])),finalSplitFrozen:false};
    const assignments=[];
    for(const n of LENGTHS){const ranked=[...byLength[n]].sort((a,b)=>sha(SEED+'|'+a.componentId).localeCompare(sha(SEED+'|'+b.componentId)));
        // All leftover components go to TRAIN, not silently discarded.
        ranked.forEach((g,i)=>assignments.push({componentId:g.componentId,candidateIds:g.selectedCandidateIds,taskIds:g.taskIds,
            target:n,proposedRole:i===0?'validation-proposed':i===1?'test-proposed':'train-proposed'}));}
    return{status:'label-blind-static-proposal-only',assignments,blockers:[],minimum,eligibleFreshComponents:fresh.length,
        finalSplitFrozen:false,statisticalIndependenceProven:false};
}
export function assertReservationClosure(groups,assignments){
    const roles=new Map();for(const a of assignments)for(const id of a.candidateIds){need(ROLES.includes(a.proposedRole)&&!roles.has(id),'duplicate assignment or unknown role');roles.set(id,a.proposedRole);}
    for(const g of groups){const seen=new Set(g.selectedCandidateIds.map(id=>roles.get(id)).filter(Boolean));need(seen.size<=1,'connected family split across roles');
        if(seen.size){need(g.selectedCandidateIds.every(id=>roles.has(id)),'partial component assignment');need(!g.historicalIds.length&&!g.missingAncestors.length&&!g.unresolvedPlaceholders.length,'historical or unresolved component admitted');}}
    return true;
}
export function trainingVocabulary(rows,reservation){
    if(reservation.blockers.length||!reservation.assignments.length)return{status:'withheld-no-admitted-training-groups',vocabulary:null,
        fitCandidateIds:[],labelsUsed:false,validationOrTestUsedToFit:false,normalizationFitted:false,reason:reservation.blockers};
    const roles=new Map(reservation.assignments.flatMap(a=>a.candidateIds.map(id=>[id,a.proposedRole]))),train=rows.filter(r=>roles.get(r.candidateId)==='train-proposed');
    need(train.length>0&&roles.size===rows.length&&rows.every(r=>roles.has(r.candidateId)),'no training data or incomplete row assignment');
    const unique=xs=>[...new Set(xs)].sort(),model=['UNK',...unique(train.flatMap(r=>r.static.entities.map(e=>e.modelName))).filter(x=>x!=='UNK')],
        mode=['NONE','UNK',...unique(train.flatMap(r=>r.static.visits.map(v=>v.modeId))).filter(x=>!['NONE','UNK'].includes(x))];
    const types={'measured-port-contact':'sequence-contact','registered-passive-flight':'sequence-registered-flight','terminal-contact':'terminal-contact','terminal-passive-flight':'terminal-passive-flight'},edge=new Set();
    for(const r of train){if(r.static.visits.length){edge.add('entity-to-visit');edge.add('visit-to-entity');}
        for(const t of r.static.transitions){need(Boolean(types[t.type]),'unknown training transition');edge.add(types[t.type]);edge.add('reverse-'+types[t.type]);}
        if(r.static.entities.some((a,i)=>r.static.entities.some((b,j)=>i!==j&&Math.abs(a.col-b.col)+Math.abs(a.row-b.row)+Math.abs(a.layer-b.layer)===1)))edge.add('entity-adjacency');}
    return{status:'train-proposal-only-not-admitted-or-deployed',vocabulary:{model,mode,edge:['UNK',...unique([...edge])]},fitCandidateIds:train.map(r=>r.candidateId).sort(),
        labelsUsed:false,validationOrTestUsedToFit:false,normalizationFitted:false,
        heldoutCoverage:rows.filter(r=>roles.get(r.candidateId)!=='train-proposed').map(r=>({candidateId:r.candidateId,role:roles.get(r.candidateId),
            unknownModels:unique(r.static.entities.map(e=>e.modelName)).filter(m=>!model.includes(m)),unknownModes:unique(r.static.visits.map(v=>v.modeId)).filter(m=>!mode.includes(m))}))};
}
