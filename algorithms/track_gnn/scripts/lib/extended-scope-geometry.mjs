// P51 acceptance fixtures and static adapter; never a dataset reservation or physics result.
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createExtendedContract,EXTENDED_OBSERVER_VERSION,EXTENDED_SCOPE_VERSION } from '../../assets/vendor/motion-design/ExtendedScopeObserver.js';
import { MK_BASIN_RULE } from '../../assets/vendor/motion-design/MkBasinCapture.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { fingerprint,stable,validateFacts,normalizedInventory } from './extended-scope-data-protocol.mjs';
import { resourceFingerprint,turnWord,layoutFingerprint } from './matched-time-data-protocol.mjs';
import { rawGlobalVector,spatialWalkFingerprint } from './matched-time-geometry.mjs';

export const VERSION='extended-scope-runtime-acceptance-p51-v1';
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],angles=[0,Math.PI/2,Math.PI,-Math.PI/2],
    need=(ok,why)=>{if(!ok)throw Error('P51-geometry:'+why);};
const stock={'1.glb':32,'2.glb':32,'4.glb':32,'5.glb':32,'6.glb':32,'7.glb':32,'8.glb':32,'11.glb':2,'MK.glb':1};
function mode(model,from,to){return angles.flatMap(rotation=>supportedChannelModes({modelName:model,rotation})).find(m=>
    (m.entryLane==='top'||m.terminal)&&m.inputTravelDir===from&&(to===null?m.terminal:m.outputDir===to));}
function entity(id,model,col,row,layer,from,to){const m=mode(model,from,to);need(m,'missing-mode');return{instanceId:id,modelName:model,col,row,layer,rotation:m.rotation};}
function graphFor(functional,args){const supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row))
    .map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0}));
    return buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory:stock,workspace:{cols:18,rows:18,layers:2}},args.evidence);}
function tailPath(col,row,incoming,extra,occupied){
    const path=[];function visit(x,z,d,left){if(x<1||z<1||x>16||z>16||occupied.has(x+','+z))return false;
        if(left===0){path.push({col:x,row:z,from:d,to:null});return true;}
        occupied.add(x+','+z);for(const delta of[0,1,3]){const to=(d+delta)%4;path.push({col:x,row:z,from:d,to});
            if(visit(x+dirs[to][0],z+dirs[to][1],to,left-1))return true;path.pop();}occupied.delete(x+','+z);return false;}
    need(visit(col,row,incoming,extra),'bounded-tail-unavailable');return path;
}
function completeCandidate(graph,walk,end,body){
    const first=graph.nodes.find(n=>n.channelId===walk[0]),family='p48-task-'+resourceFingerprint({inventory:graph.inventory,workspace:graph.workspace,
        startModel:first.modelName,startMode:first.modeId}).slice(0,20);
    const saved=JSON.parse(JSON.stringify({graph,walk,endChannelId:end,taskFamilyId:family,taskId:family+'-development',
        ...body,trainingEligible:false,formalTrainingEligible:false,dataPurpose:'runtime-acceptance-fixture-not-training-data'}));
    return{version:VERSION,candidateId:'p51-fixture-'+fingerprint(saved).slice(0,20),...saved};
}
export function makeContactFixture(count,args){
    need(Number.isInteger(count)&&count>=6&&count<=25,'acceptance-fixture-scope');
    const start=entity('start','4.glb',3,3,0,0,0),path=tailPath(4,3,0,count-2,new Set(['3,3']));
    const rest=path.map((p,i)=>entity('tail-'+i,p.to===null?'MK.glb':p.from===p.to?'2.glb':'5.glb',p.col,p.row,0,p.from,p.to));
    const graph=graphFor([start,...rest],args),wanted=[{id:'start',from:0,to:0},...path.map((p,i)=>({id:'tail-'+i,...p}))],
        nodes=wanted.map(p=>graph.nodes.find(n=>n.instanceId===p.id&&(p.to===null?n.terminal:n.mode.entryLane==='top'&&n.mode.inputTravelDir===p.from&&n.mode.outputDir===p.to)));
    return completeCandidate(graph,nodes.slice(0,-1).map(n=>n.channelId),nodes.at(-1).channelId,{mechanism:'contact-interface-acceptance-only',
        structuralRootId:'p51-contact-acceptance-root',routeFamilyId:'p51-contact-acceptance-family',routeLineageId:'p51-contact-acceptance-lineage',
        poolId:'p51-acceptance-unassigned',ancestry:null,terminalTransfer:{type:'contact'},fixtureEntities:count});
}
export function extendGroundFixture(base,count,args){
    need(Number.isInteger(count)&&count>=6&&count<=24,'acceptance-fixture-scope');
    const c=base.candidate,oldEnd=c.graph.nodes.find(n=>n.channelId===c.endChannelId),functional=c.graph.entities.filter(e=>!['1.glb','MK.glb'].includes(e.modelName));
    const extra=count-functional.length-1;need(extra>=0,'tail-cannot-shrink');
    const path=tailPath(oldEnd.placement.col,oldEnd.placement.row,oldEnd.mode.inputTravelDir,extra,new Set(functional.map(e=>e.col+','+e.row))),
        tail=path.map((p,i)=>entity('p51-tail-'+i,p.to===null?'MK.glb':p.from===p.to?'2.glb':'5.glb',p.col,p.row,0,p.from,p.to)),graph=graphFor([...functional,...tail],args);
    const nodes=path.map((p,i)=>graph.nodes.find(n=>n.instanceId==='p51-tail-'+i&&(p.to===null?n.terminal:n.mode.entryLane==='top'&&n.mode.inputTravelDir===p.from&&n.mode.outputDir===p.to)));
    return completeCandidate(graph,[...c.walk,...nodes.slice(0,-1).map(n=>n.channelId)],nodes.at(-1).channelId,
        {mechanism:c.mechanism,structuralRootId:c.structuralRootId,routeFamilyId:c.routeFamilyId,routeLineageId:c.routeLineageId,
            poolId:'p51-acceptance-unassigned',ancestry:{candidateId:c.candidateId,relationship:'acceptance-only-tail-extension-not-reservation'},
            intermediateTransfers:c.intermediateTransfers,terminalTransfer:{type:'contact'},fixtureEntities:count});
}
export function makeAcceptanceFixtures(inputs){const{args,base}=inputs,fixtures=[];
    const parent=m=>base.find(e=>e.facts.mechanism===m&&e.candidate.terminalTransfer.type==='contact');
    for(const n of[17,20,24]){
        fixtures.push(makeContactFixture(n,args));
        for(const m of['registered-drop-to-ground-receiver','reuse-before-lower-ground-receiver']){
            need(parent(m),'missing-parent-interface');fixtures.push(extendGroundFixture(parent(m),n,args));}
    }
    return fixtures;
}
export function extendedRow(candidate,args){
    const rebuilt=buildNonuniformPhysicalGraph({entities:candidate.graph.entities,inventory:candidate.graph.inventory,workspace:candidate.graph.workspace},args.evidence);
    need(stable(JSON.parse(JSON.stringify(rebuilt)))===stable(candidate.graph),'frozen-graph-rebuild');
    const c=createExtendedContract(candidate,args.basinEvidence),release=auditPhysicalRelease(candidate,args.root);
    need(release.status==='reference-clearance-compatible','initial-release-pending');
    const visits=[...c.nodes,c.end].map((n,index)=>({index,instanceId:n.instanceId,physicalChannelId:n.physicalChannelId,modelName:n.modelName,
        modeId:n.modeId,input:n.input,output:n.output??null,baseLayer:n.placement.layer,rotation:n.placement.rotation,
        inputDir:n.mode.inputTravelDir,outputDir:n.terminal?null:n.mode.outputDir,terminal:Boolean(n.terminal)}));
    const transitions=[...c.semanticInput.transitions,{fromIndex:visits.length-2,toIndex:visits.length-1,type:'terminal-'+c.transferType,
        hardConstraintPassed:c.transferType==='contact'?true:null,requireAirborneThenReceiverContact:c.transferType==='passive-flight',flightRegion:c.terminalRegion}];
    const s={entities:candidate.graph.entities,visits,transitions,workspace:candidate.graph.workspace,inventory:candidate.graph.inventory,
        initialPosition:release.initialPosition,physics:c.physics,basinEvidence:args.basinEvidence,basinRule:MK_BASIN_RULE,functionalEntityMaximum:24,noOutcomeDerivedInputs:true};
    const row={candidateId:candidate.candidateId,taskId:candidate.taskId,taskFamilyId:candidate.taskFamilyId,routeFamilyId:candidate.routeFamilyId,
        routeLineageId:candidate.routeLineageId,structuralRootId:candidate.structuralRootId,poolId:candidate.poolId,
        mechanism:candidate.mechanism,ancestry:candidate.ancestry,reservedRole:'runtime-acceptance-only-unassigned',static:s,
        label:{runStatus:'not-run',evaluation:null,executionError:null},provenance:{candidateSHA256:fingerprint(candidate),
            observerVersion:EXTENDED_OBSERVER_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,labelSemanticsVersion:c.labelVersion},formalTrainingEligible:false};
    return{candidate,row,release,expectedGlobalRaw:rawGlobalVector(s),spatialWalkFingerprint:spatialWalkFingerprint(s),
        contractSummary:{interfaceKind:c.interfaceKind,functionalEntities:s.entities.filter(e=>e.modelName!=='1.glb').length,
            visits:visits.length,plannedReusedEntities:c.plannedReusedEntities,geometryVerified:true,physicsVerified:false},
        trainingData:false,formalTrainingEligible:false};
}

export function extendedFacts(entry){
    const {row,candidate}=entry,s=row.static;
    need(['registered-drop-to-ground-receiver','reuse-before-lower-ground-receiver','straight-fed-curved-return'].includes(row.mechanism),'contact-bench-not-dataset-mechanism');
    const used={},counts={};for(const e of s.entities)used[e.modelName]=(used[e.modelName]??0)+1;
    for(const v of s.visits)counts[v.instanceId]=(counts[v.instanceId]??0)+1;
    const first=s.visits[0],d=dirs[first.inputDir],resourceHash=resourceFingerprint({inventory:s.inventory,workspace:s.workspace,startModel:first.modelName,startMode:first.modeId});
    const context={inventory:normalizedInventory(s.inventory),workspace:s.workspace,initialPosition:s.initialPosition,
        initialVelocity:[d[0]*s.physics.initialSpeedCells,0,d[1]*s.physics.initialSpeedCells],
        firstVisit:Object.fromEntries(['modelName','modeId','input','output','baseLayer','rotation','inputDir','outputDir'].map(k=>[k,first[k]])),
        physics:s.physics,basinRule:s.basinRule,objective:'successful-effective-motion-time',functionalEntityMaximum:24};
    const f={candidateId:row.candidateId,taskFamilyId:row.taskFamilyId,routeFamilyId:row.routeFamilyId,routeLineageId:row.routeLineageId,
        structuralRootId:row.structuralRootId,poolId:row.poolId,taskContextHash:fingerprint(context),resourceHash,
        layoutHash:layoutFingerprint(candidate),globalStaticFingerprint:fingerprint(entry.expectedGlobalRaw),mechanism:row.mechanism,turnWord:turnWord(s.visits),
        functionalEntities:s.entities.filter(e=>e.modelName!=='1.glb').length,orderedVisits:s.visits.length,supportEntities:used['1.glb']??0,
        plannedReusedEntities:Object.values(counts).filter(n=>n>1).length,usedInventory:used,
        portChordProxyCells:s.visits.reduce((sum,v)=>sum+(v.output?Math.hypot(...['x','y','z'].map(k=>v.output[k]-v.input[k])):0),0)
            +s.transitions.reduce((sum,t)=>{const a=s.visits[t.fromIndex].output,b=s.visits[t.toIndex].input;return sum+Math.hypot(...['x','y','z'].map(k=>b[k]-a[k]));},0),
        parentCandidateId:candidate.ancestry?.candidateId??null,runStatus:'not-run',captureLabel:null,labelMask:false,formalTrainingEligible:false};
    validateFacts(f);return f;
}
