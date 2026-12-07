// Static preflight only: no GNN inference, trial execution, outcome labels or dataset admission.
import {MODELS,DEFAULT_INPUT,sha} from './physical-gnn-design.mjs';
import {stable} from './interactive-design-store.mjs';
export const VERSION='relative-physical-data-capacity-preflight-v1';
export const MAXIMUM_PER_TASK=8;
export function capacityTasks(){
    const profiles=[
        {id:'balanced',startModel:'2.glb',stock:{'2.glb':6,'3.glb':2,'5.glb':6,'6.glb':6,'7.glb':6,'8.glb':6,'9.glb':2,'10.glb':2}},
        {id:'straight-rich',startModel:'4.glb',stock:{'2.glb':10,'3.glb':4,'5.glb':3,'6.glb':3,'7.glb':3,'8.glb':3,'9.glb':4,'10.glb':4}},
        {id:'turn-rich',startModel:'4.glb',stock:{'2.glb':3,'3.glb':1,'5.glb':8,'6.glb':8,'7.glb':8,'8.glb':8,'9.glb':1,'10.glb':1}}
    ];
    return [12,16,20,24].flatMap(target=>profiles.map(p=>({taskId:`two-${target}-${p.id}`,profile:p.id,input:{...structuredClone(DEFAULT_INPUT),
        target,startModel:p.startModel,twoLayer:true,lengthMode:'exact',cols:18,rows:18,beamWidth:64,budget:20000,
        seed:202610270+[12,16,20,24].indexOf(target)*3+profiles.indexOf(p),experimentalConsent:true,
        inventory:Object.fromEntries(MODELS.map(m=>[m,m==='4.glb'?target+4:m==='11.glb'||m==='MK.glb'?1:p.stock[m]??0]))}})));
}
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],q=x=>Math.round(x*1e8)||0;
export function routeSignatures(row){
    const s=row.static,first=s.visits[0],[dx,dz]=dirs[first.inputDir],anchor=first.input;
    const coord=p=>p===null?null:[q((p.x-anchor.x)*dx+(p.z-anchor.z)*dz),q(p.y),q(-(p.x-anchor.x)*dz+(p.z-anchor.z)*dx)];
    const aliases=new Map(),alias=id=>{if(!aliases.has(id))aliases.set(id,aliases.size);return aliases.get(id);};
    const visits=s.visits.map(v=>[alias(v.instanceId),coord(v.input),coord(v.output),(v.inputDir-first.inputDir+4)%4,
        v.outputDir===null?null:(v.outputDir-first.inputDir+4)%4,v.terminal]);
    const supports=s.entities.filter(e=>e.modelName==='1.glb').map(e=>coord({x:e.col+.5,y:e.layer+.5,z:e.row+.5})).sort((a,b)=>stable(a).localeCompare(stable(b)));
    const topology={visits,supports,transitions:s.transitions.map(t=>t.type)};
    // Ignoring model names intentionally coalesces geometric twins across inventories and part aliases.
    return {geometryFamilyHash:sha(stable(topology)),modelRouteHash:sha(stable({topology,models:s.visits.map(v=>v.modelName)})),
        familyDefinition:'ordered port geometry + entity reuse aliases + support positions + transition kinds; horizontal translation/quarter-turn invariant; models/stock/IDs ignored conservatively'};
}
export function structuralFeatures(row){
    const s=row.static,v=s.visits,drop=s.transitions.find(t=>t.requireAirborneThenReceiverContact),turns=v.map(x=>x.outputDir!==null&&x.outputDir!==x.inputDir),
        sequence=turns.map((turn,i)=>turn?((v[i].outputDir-v[i].inputDir+4)%4===1?'R':'L'):null),n=turns.filter(Boolean).length;
    let longest=0,current=0,same=0,alternating=0;
    for(let i=0;i<sequence.length;i++){
        current=turns[i]?current+1:0;longest=Math.max(longest,current);
        if(i&&sequence[i]&&sequence[i-1]){if(sequence[i]===sequence[i-1])same++;else alternating++;}
    }
    const at=drop?.fromIndex??null,density=n/Math.max(1,v.length-1);
    return{functionalEntities:s.entities.filter(e=>e.modelName!=='1.glb').length,visits:v.length,reusedEntities:new Set(v.filter((x,i)=>v.findIndex(z=>z.instanceId===x.instanceId)!==i).map(x=>x.instanceId)).size,
        upperFunctionalEntities:s.entities.filter(e=>e.modelName!=='1.glb'&&e.layer===1).length,
        groundFunctionalEntities:s.entities.filter(e=>e.modelName!=='1.glb'&&e.layer===0).length,supportEntities:s.entities.filter(e=>e.modelName==='1.glb').length,
        dropFromSequenceIndex:at,dropPositionBin:at===null?'none':at/(v.length-1)<1/3?'early':at/(v.length-1)<2/3?'middle':'late',
        turnCount:n,turnDensity:density,turnDensityBin:density<.35?'low':density<.65?'medium':'high',maximumConsecutiveTurns:longest,
        consecutiveSameDirectionPairs:same,alternatingDirectionPairs:alternating,startModelName:v[0].modelName,
        modeIds:[...new Set(v.map(x=>x.modeId))].sort(),modelNames:[...new Set(v.map(x=>x.modelName))].sort()};
}
export function selectCapacityCandidates(task,entries,knownFamilies){
    for(const {row}of entries)if(row.reservedRole!=='interactive-development'||row.formalTrainingEligible!==false||row.label.runStatus!=='not-run'||row.label.evaluation!==null||row.label.executionError!==null)
        throw Error('capacity selection admits unlabelled interactive static rows only');
    const decorated=entries.map(entry=>({entry,signatures:routeSignatures(entry.row),features:structuralFeatures(entry.row),
        key:sha(VERSION+'|'+task.taskId+'|'+routeSignatures(entry.row).geometryFamilyHash+'|'+entry.row.candidateId)}));
    const observed=decorated.filter(x=>knownFamilies.has(x.signatures.geometryFamilyHash));
    const unique=new Map();for(const d of decorated.sort((a,b)=>a.key.localeCompare(b.key)))if(!knownFamilies.has(d.signatures.geometryFamilyHash)&&!unique.has(d.signatures.geometryFamilyHash))unique.set(d.signatures.geometryFamilyHash,d);
    const groups=new Map();for(const d of unique.values()){
        const key=d.features.dropPositionBin+'|'+d.features.turnDensityBin;
        if(!groups.has(key))groups.set(key,[]);groups.get(key).push(d);
    }
    const selected=[],keys=[...groups.keys()].sort();
    for(let i=0;selected.length<MAXIMUM_PER_TASK;i++){
        let added=false;for(const k of keys){const d=groups.get(k)[i];if(d&&selected.length<MAXIMUM_PER_TASK){selected.push(d);added=true;}}
        if(!added)break;
    }
    const bins=key=>decorated.reduce((a,d)=>(a[d.features[key]]=(a[d.features[key]]??0)+1,a),{});
    return {selected,generated:entries.length,generatedDropPositionBins:bins('dropPositionBin'),generatedTurnDensityBins:bins('turnDensityBin'),observedFamilyExcluded:observed.length,eligibleDistinctFamilies:unique.size,
        duplicateFamiliesWithinTask:decorated.length-observed.length-unique.size,shortfall:MAXIMUM_PER_TASK-selected.length};
}
export function groupedComponents(tasks){
    const parents=tasks.map((_,i)=>i),root=i=>{while(parents[i]!==i){parents[i]=parents[parents[i]];i=parents[i];}return i;},owners=new Map();
    for(const [i,t]of tasks.entries())for(const c of t.candidates){
        const key=c.signatures.geometryFamilyHash;if(owners.has(key))parents[root(i)]=root(owners.get(key));else owners.set(key,i);
    }
    const groups=new Map();for(const[i,t]of tasks.entries()){
        const key=root(i);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(t.taskId);
    }
    return [...groups.values()].map(ids=>ids.sort()).sort((a,b)=>a[0].localeCompare(b[0])).map(taskIds=>({groupId:'capacity-group-'+sha(stable(taskIds)).slice(0,16),taskIds,
        candidateIds:tasks.filter(t=>taskIds.includes(t.taskId)).flatMap(t=>t.candidates.map(c=>c.candidateId)).sort()}));
}
export function proposeReservations(tasks,components){
    if(tasks.length!==12||tasks.some(t=>t.candidates.length!==8)||components.length!==12)return {status:'withheld-capacity-or-family-shortfall',assignments:[],
        reason:'require twelve nonoverlapping task components and8 candidates per task; never split a connected component to fill6/3/3'};
    const ranked=[...components].sort((a,b)=>sha(VERSION+'|roles|'+a.groupId).localeCompare(sha(VERSION+'|roles|'+b.groupId)));
    return{status:'provisional-static-reservations-not-a-final-independent-test',assignments:ranked.map((g,i)=>({...g,proposedRole:i<6?'train-proposed':i<9?'validation-proposed':'test-proposed'})),
        historicalDatasetIndependenceVerified:false,trainingAuthorized:false,physicalExecutionAuthorized:false,testLabelAccessAuthorized:false,
        reason:'labels absent; old60 geometry-family exclusion checked, but earlier training/validation/test lineage audit still required before final dataset admission'};
}
export function vocabularyPreview(tasks,reservations,oldRegistry){
    if(!reservations.assignments.length)return{status:'withheld-no-reservations',vocabulary:null};
    const roles=new Map(reservations.assignments.flatMap(g=>g.taskIds.map(id=>[id,g.proposedRole]))),
        train=tasks.filter(t=>roles.get(t.taskId)==='train-proposed').flatMap(t=>t.candidates),
        modes=['NONE','UNK',...[...new Set(train.flatMap(c=>c.features.modeIds))].filter(x=>x!=='NONE'&&x!=='UNK').sort()];
    return{status:'train-proposal-static-only-preview-not-deployed',fitRoles:['train-proposed'],labelsUsed:false,validationOrTestUsedToFit:false,
        sourceCandidateIds:train.map(c=>c.candidateId).sort(),mode:modes,modeSHA256:sha(stable(modes)),
        addedModesBeyondOldTrainingVocabulary:modes.filter(m=>!oldRegistry.mode.includes(m)),
        heldoutCoverage:tasks.filter(t=>roles.get(t.taskId)!=='train-proposed').map(t=>({taskId:t.taskId,proposedRole:roles.get(t.taskId),
            unknownModes:[...new Set(t.candidates.flatMap(c=>c.features.modeIds))].filter(m=>!modes.includes(m)).sort()})),
        disclaimer:'preview is conditional on future approved split; no normalization, weights, training labels or frozen model altered'};
}
