import { fingerprint,SEED,MECHANISMS } from './extended-scope-data-protocol.mjs';
export const SMOKE_VERSION='train-only-long-matched-real-smoke-p53-v1';
const need=(ok,why)=>{if(!ok)throw Error('P53-selection-'+why);};
const cmp=(a,b)=>a<b?-1:a>b?1:0;
export function selectExtendedSmoke(allRows,reservation){
    need(allRows.length===144&&reservation.capacityPassed&&reservation.selectedCandidateIds.length===144,'frozen144-capacity');
    const byId=new Map(allRows.map(e=>[e.candidate.candidateId,e])),chosen=[],strata=[];
    need(byId.size===144&&reservation.selectedCandidateIds.every(id=>byId.has(id)),'source-ID-correspondence');
    const bins=MECHANISMS.map(mechanism=>{
        const slots=reservation.provisionalSlotMatches.filter(p=>p.role==='train-new'&&p.mechanism===mechanism);
        need(slots.length===6&&!slots.some(p=>p.provisionalOnly),'six-frozen-training-components-per-mechanism');
        const candidates=slots.map(slot=>{
            need(slot.candidateIds.length===4&&slot.candidateIds.every(id=>byId.has(id)&&reservation.candidateAssignments[id]==='train-new'),'train-role-only');
            const options=slot.candidateIds.map(id=>byId.get(id)).sort((a,b)=>a.facts.functionalEntities-b.facts.functionalEntities
                ||cmp(fingerprint([SEED,a.candidate.candidateId]),fingerprint([SEED,b.candidate.candidateId])));
            return{slot,options,min:options[0].facts.functionalEntities,max:options.at(-1).facts.functionalEntities};
        });
        strata.push({mechanism,role:'train-new',planned:4,sourceComponents:slots.length});return{mechanism,candidates};
    });
    // Four rounds, one route per mechanism each round. No label or learned-score access.
    for(let round=0;round<4;round++)for(const bin of bins){
        bin.candidates.sort((a,b)=>(round%2?b.max-a.max:a.min-b.min)||cmp(fingerprint([SEED,a.slot.componentId]),fingerprint([SEED,b.slot.componentId])));
        const item=bin.candidates.shift(),entry=round%2?item.options.at(-1):item.options[0];
        chosen.push({...entry,reservedRole:'train-new',componentId:item.slot.componentId,runIndex:chosen.length});
    }
    need(chosen.length===12&&new Set(chosen.map(e=>e.componentId)).size===12&&new Set(chosen.map(e=>e.candidate.candidateId)).size===12,'twelve-distinct-training-components');
    return{version:SMOKE_VERSION,rootSeed:SEED,rows:chosen,strata,selectionUsesOutcomes:false,selectionUsesGnn:false,
        sourceRolesUnchanged:true,unselectedCandidateIds:allRows.filter(e=>!chosen.some(c=>c.candidate.candidateId===e.candidate.candidateId)).map(e=>e.candidate.candidateId),
        formalTrainingEligible:false};
}
