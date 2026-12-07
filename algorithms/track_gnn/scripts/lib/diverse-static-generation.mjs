// Version-isolated geometry generation. No learned scoring, labels or simulation.
import {buildNonuniformPhysicalGraph} from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import {measuredPortConnection} from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import {PORT_CONTINUITY_TOLERANCE} from '../../assets/vendor/motion-design/GeometryCalibration.js';
import {DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import {LOWER_LANDING_INTERFACE} from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import {VERSION as ROW_VERSION} from './physical-gnn-design.mjs';
import {extendedRow} from './extended-scope-geometry.mjs';
import {posedNode,absoluteWalkKey,rotationIndex} from './diverse-channel-registry.mjs';
import {canonicalTurns,turnWord,resourceFingerprint} from './matched-time-data-protocol.mjs';
import {sha,stable} from './relative-dataset-lineage.mjs';
export const VERSION='diverse-port-driven-static-generator-v1',SEED=20261025;
const need=(v,m)=>{if(!v)throw Error('diverse-static: '+m);},dirs=[[1,0],[0,1],[-1,0],[0,-1]];
const symbol=m=>m.terminal?'M':['S','R','U','L'][(m.outputDir-m.inputTravelDir+4)%4];
export function validateSpec(s){
    need(s&&Number.isInteger(s.target)&&s.target>=6&&s.target<=24,'target6..24');
    need(s.workspace?.layers===2&&['cols','rows'].every(k=>Number.isInteger(s.workspace[k])&&s.workspace[k]>=2&&s.workspace[k]<=18),'two-layer registered workspace');
    need(['contact','registered-drop'].includes(s.kind),'supported generation kind');
    need(Number.isInteger(s.budget)&&s.budget>0&&Number.isInteger(s.beamWidth)&&s.beamWidth>0&&Number.isInteger(s.maximumReturned)&&s.maximumReturned>0,'positive bounded search');
    need(s.inventory&&Object.values(s.inventory).every(n=>Number.isInteger(n)&&n>=0&&n<=100)&&s.inventory['MK.glb']===1,'stock');
    need(!Object.hasOwn(s,'physics')&&!Object.hasOwn(s,'friction'),'frozen physics only');
    need(s.start&&['2.glb','4.glb'].includes(s.start.modelName)&&[0,1].includes(s.start.layer),'registered start');
    need(s.kind!=='registered-drop'||s.start.layer===1&&s.inventory['11.glb']===1&&s.inventory['4.glb']>=1,'registered drop scope');
    const allowed=s.allowedDropIndices??[];need(allowed.every(i=>Number.isInteger(i)&&i>=1&&i<=s.target-3),'drop must leave receiver and MK');
    need(s.kind==='contact'||allowed.length>0,'drop indices required');return s;
}
export function stockAndSupport(entities,s){
    const counts={},cells=new Set(entities.map(e=>[e.col,e.row,e.layer].join(',')));
    for(const e of entities){counts[e.modelName]=(counts[e.modelName]??0)+1;
        if(e.col<0||e.col>=s.workspace.cols||e.row<0||e.row>=s.workspace.rows||![0,1].includes(e.layer))return false;}
    if(cells.size!==entities.length)return false;
    const supports=entities.filter(e=>e.layer===1&&!cells.has([e.col,e.row,0].join(','))).length;
    return Object.entries(counts).every(([m,n])=>n<=(s.inventory[m]??0))&&supports<=(s.inventory['1.glb']??0);
}
export function diverseBeam(states,width,seed){
    const groups=new Map();for(const state of states){
        const key=state.nodes.map(n=>symbol(n.mode)).join('')+'|'+(state.transferIndex??'none');
        if(!groups.has(key))groups.set(key,[]);groups.get(key).push(state);}
    const ranked=[...groups].map(([key,xs])=>({key:sha(seed+'|geometry|'+key),xs}))
        .sort((a,b)=>a.key.localeCompare(b.key)).map(({xs})=>xs.map(state=>({state,key:sha(seed+'|'+absoluteWalkKey(state.nodes))}))
            .sort((a,b)=>a.key.localeCompare(b.key)).map(x=>x.state)),kept=[];
    for(let round=0;kept.length<width&&ranked.some(xs=>xs.length>round);round++)for(const xs of ranked){if(xs[round])kept.push(xs[round]);if(kept.length===width)break;}
    return kept;
}
export function generatePortDriven(raw,registry,{signal,exhaustive=false}={}){
    const s=validateSpec(raw),startMode=registry.modes.find(m=>m.modelName===s.start.modelName&&m.entryLane==='top'&&m.inputTravelDir===0&&m.outputDir===0&&rotationIndex(m.rotation)===0);
    need(startMode,'missing verified start mode');
    const first={instanceId:'e0',...s.start,rotation:startMode.rotation};need(stockAndSupport([first],s),'invalid start stock/support');
    const pool=registry.modes.filter(m=>(m.entryLane==='top'||m.terminal)&&s.inventory[m.modelName]>0&&m.modelName!=='11.glb'),
        drops=registry.modes.filter(m=>m.modelName==='11.glb'&&m.inputTravelDir===0&&m.outputDir===0),
        entries=[],seen=new Set(),rejections={},perDepth=[];let expanded=0,beam=[{nodes:[posedNode(first,startMode)],transferIndex:null}],budgetExhausted=false,returnLimitHit=false;
    const reject=k=>rejections[k]=(rejections[k]??0)+1;
    for(let depth=1;depth<s.target&&beam.length;depth++){
        const next=[];let available=0;
        for(const state of beam){
            if(signal?.aborted)throw Error('diverse-static: cancelled');
            const last=state.nodes.at(-1),falling=last.entity.modelName==='11.glb',from=last.mode.outputDir;
            let options=pool;
            if(falling)options=pool.filter(m=>m.modelName==='4.glb'&&m.inputTravelDir===0&&m.outputDir===0);
            else if(s.kind==='registered-drop'&&state.transferIndex===null&&s.allowedDropIndices.includes(depth))options=[...options,...drops];
            for(const m of options.filter(m=>m.inputTravelDir===from)){
                if(expanded>=s.budget){budgetExhausted=true;break;}expanded++;
                if(m.inputTravelDir!==from){reject('direction');continue;}
                if(m.terminal?depth!==s.target-1||s.kind==='registered-drop'&&state.transferIndex===null:depth===s.target-1){reject('length-or-terminal');continue;}
                if(s.kind==='registered-drop'&&state.transferIndex===null&&!falling&&m.modelName!=='11.glb'&&depth>=Math.max(...s.allowedDropIndices)){reject('drop-window-ended');continue;}
                const local=m.geometryPorts.input.point,fall=falling?{col:last.entity.col+1,row:last.entity.row,layer:0}:
                    {col:Math.round(last.output.x-.5-local.x),row:Math.round(last.output.z-.5-local.z),layer:Math.round(last.output.y-local.y)},
                    e={instanceId:'e'+depth,modelName:m.modelName,...fall,rotation:m.rotation},node=posedNode(e,m);
                // Use the existing measured tolerances, not a stricter fabricated 1e-6 contact threshold.
                if(!falling&&!measuredPortConnection({...last,placement:last.entity},{...node,placement:e}).ok){reject('port-height-position');continue;}
                const entities=[...state.nodes.map(n=>n.entity),e];
                if(!stockAndSupport(entities,s)){reject('bounds-overlap-stock-support');continue;}
                if(falling&&state.nodes.some(n=>n.entity.col===e.col&&n.entity.row===e.row)){reject('registered-receiver-column-obstructed');continue;}
                const ns={nodes:[...state.nodes,node],transferIndex:falling?depth-1:state.transferIndex};
                if(!m.terminal){next.push(ns);available++;continue;}
                const key=absoluteWalkKey(ns.nodes);if(seen.has(key)){reject('exact-duplicate');continue;}seen.add(key);entries.push(ns);
                if(!exhaustive&&entries.length>=s.maximumReturned){returnLimitHit=true;break;}
            }
            if(budgetExhausted||returnLimitHit)break;
        }
        let kept;
        if(exhaustive)kept=next;
        else if(s.kind==='registered-drop'){
            const descended=next.filter(x=>x.transferIndex!==null),upper=next.filter(x=>x.transferIndex===null),half=Math.ceil(s.beamWidth/2);
            kept=[...diverseBeam(descended,half,s.seed),...diverseBeam(upper,s.beamWidth-Math.min(half,descended.length),s.seed)];
            if(kept.length<s.beamWidth){const used=new Set(kept);kept.push(...diverseBeam(next.filter(x=>!used.has(x)),s.beamWidth-kept.length,s.seed));}
        }else kept=diverseBeam(next,s.beamWidth,s.seed);
        perDepth.push({depth,parents:beam.length,expandedOptions:available,kept:kept.length,discardedByBeam:next.length-kept.length});beam=kept;
        if(budgetExhausted||returnLimitHit)break;
    }
    return{spec:s,entries,diagnostics:{expanded,budget:s.budget,budgetExhausted,returnLimitHit,
        beamTruncated:perDepth.some(d=>d.discardedByBeam>0),perDepth,rejections,completed:entries.length,
        exhaustiveComplete:exhaustive&&!budgetExhausted&&!returnLimitHit,noRouteIsNotProofOfInfeasibility:true,
        contactTolerance:PORT_CONTINUITY_TOLERANCE,seed:s.seed,recipe:'port-driven S/L/R modes; no fixed turn skeleton; all registered requested drop indices'}};
}
export function materializeWalk(nodes,args,{inventory,workspace,recipe,taskId,transferIndex=null,lowerLanding=false,terminalFlight=false}={}){
    const unique=new Map();for(const n of nodes)unique.set(n.entity.instanceId,n.entity);
    const functional=[...unique.values()].map(e=>Object.fromEntries(['instanceId','modelName','col','row','layer','rotation'].map(k=>[k,e[k]]))),supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row))
        .map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0})),
        graph=JSON.parse(JSON.stringify(buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory,workspace},args.evidence))),
        mapped=nodes.map(n=>graph.nodes.find(g=>g.instanceId===n.entity.instanceId&&g.modeId===n.mode.id));
    need(mapped.every(Boolean),'registered graph mapping');
    const context={version:VERSION,entities:functional,ordered:mapped.map(n=>[n.instanceId,n.modeId]),workspace,physics:DIAGNOSTIC_PHYSICS,recipe},
        id='diverse-'+sha(stable(context)).slice(0,24),root='diverse-recipe-'+sha(stable({kind:recipe.kind,taskId})).slice(0,24),
        resource=resourceFingerprint({inventory,workspace,startModel:mapped[0].modelName,startMode:mapped[0].modeId}),
        flight=(a,b)=>({from:a.channelId,to:b.channelId,type:'passive-flight-candidate',geometryStatus:'requires-rapier',hardConstraintPassed:null}),
        candidate={version:VERSION,candidateId:id,taskId,taskFamilyId:'diverse-resource-'+resource,routeFamilyId:root,routeLineageId:root,structuralRootId:root,
            poolId:'diverse-static-development-unlabelled',ancestry:null,mechanism:lowerLanding?'reuse-before-lower-ground-receiver':
                transferIndex!==null?'registered-drop-to-ground-receiver':terminalFlight?'straight-fed-curved-return':'contact-only',
            graph,walk:mapped.slice(0,-1).map(n=>n.channelId),endChannelId:mapped.at(-1).channelId,terminalTransfer:{type:terminalFlight?'passive-flight':'contact'},
            recipe,formalTrainingEligible:false};
    if(transferIndex!==null)candidate.intermediateTransfers=[{...flight(mapped[transferIndex],mapped[transferIndex+1]),...(lowerLanding?{interfaceVersion:LOWER_LANDING_INTERFACE}:{})}];
    if(terminalFlight)candidate.proposedFlight=flight(mapped.at(-2),mapped.at(-1));
    const entry=extendedRow(candidate,args);
    entry.row={...entry.row,version:ROW_VERSION,reservedRole:'interactive-development',static:{...entry.row.static,physics:DIAGNOSTIC_PHYSICS},
        provenance:{...entry.row.provenance,protocolVersion:ROW_VERSION,generatorVersion:VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
            observerVersion:HORIZON_OBSERVER_VERSION,labelSemanticsVersion:HORIZON_LABEL_VERSION,physicalExecutionAuthorized:false}};
    return entry;
}
export function candidateDiversity(entry){
    const s=entry.row.static,visits=s.visits,used=s.entities.filter(e=>e.modelName!=='1.glb'),counts=new Map();
    for(const v of visits)counts.set(v.instanceId,(counts.get(v.instanceId)??0)+1);
    const drop=visits.findIndex(v=>v.output&&v.output.y<v.input.y-1e-6),baseTransfer=s.transitions.find(t=>t.requireAirborneThenReceiverContact),word=turnWord(visits),
        realLayers=[...new Set(visits.map(v=>v.baseLayer))].sort(),turns=word.length;
    return{functionalEntities:used.length,visitCount:visits.length,reusedEntities:[...counts].filter(([,n])=>n>1).length,
        reuseVisitIndices:visits.filter(v=>visits.slice(0,v.index).some(w=>w.instanceId===v.instanceId)).map(v=>v.index),
        supportEntities:s.entities.length-used.length,upperFunctionalEntities:used.filter(e=>e.layer===1).length,groundFunctionalEntities:used.filter(e=>e.layer===0).length,
        turnWord:word,canonicalTurns:canonicalTurns(word),turnCount:turns,turnDensity:turns/Math.max(1,visits.length-1),
        maxConsecutiveTurns:Math.max(0,...visits.map(v=>v.terminal||v.inputDir===v.outputDir?'S':'T').join('').split('S').map(x=>x.length)),
        sameDirectionTurnPairs:[...word].slice(1).filter((c,i)=>c===word[i]).length,alternatingTurnPairs:[...word].slice(1).filter((c,i)=>c!==word[i]).length,
        firstDescentIndex:drop,heightDescentCount:visits.filter(v=>v.output&&v.output.y<v.input.y-1e-6).length,
        dropPositionBin:drop<0?'none':drop/(visits.length-1)<1/3?'early':drop/(visits.length-1)<2/3?'middle':'late',
        baseLayerTransferIndex:baseTransfer?.fromIndex??-1,baseLayerTransferCount:s.transitions.filter(t=>t.requireAirborneThenReceiverContact).length,
        modelNames:[...new Set(used.map(e=>e.modelName))].sort(),modeIds:[...new Set(visits.map(v=>v.modeId))].sort(),
        channelLanes:[...new Set(entry.candidate.graph.nodes.filter(n=>entry.candidate.walk.includes(n.channelId)||n.channelId===entry.candidate.endChannelId).map(n=>n.mode.entryLane))].sort(),
        realLayers,mechanism:entry.row.mechanism};
}
export function physicalSignatures(entry){
    const s=entry.row.static,round=v=>Number(v.toFixed(8)),point=p=>p&&[p.x,p.y,p.z],order=new Map();
    for(const v of s.visits)if(!order.has(v.instanceId))order.set(v.instanceId,order.size);
    const entities=s.entities.map(e=>[e.modelName,e.col,e.row,e.layer,rotationIndex(e.rotation),order.get(e.instanceId)??'support']).sort((a,b)=>stable(a).localeCompare(stable(b))),
        visits=s.visits.map(v=>[order.get(v.instanceId),v.modelName,point(v.input),point(v.output),v.baseLayer,v.inputDir,v.outputDir]),
        exact={entities,visits,transitions:s.transitions,initialPosition:s.initialPosition,workspace:s.workspace,physics:s.physics,basinEvidence:s.basinEvidence,basinRule:s.basinRule};
    // Physical identity retains absolute height/bounds/release. Augmentation grouping
    // is separate: siblings are not counted twice, but never declared identical physics.
    const origin=s.visits[0].input,dir=s.visits[0].inputDir,c=Math.cos(dir*Math.PI/2),z=Math.sin(dir*Math.PI/2),
        xy=p=>p&&[round(c*(p.x-origin.x)+z*(p.z-origin.z)),round(p.y),round(-z*(p.x-origin.x)+c*(p.z-origin.z))],
        topology={entities:s.entities.map(e=>[xy({x:e.col+.5,y:e.layer,z:e.row+.5}),e.modelName==='1.glb'?'support':order.get(e.instanceId)]).sort((a,b)=>stable(a).localeCompare(stable(b))),
            visits:s.visits.map(v=>[order.get(v.instanceId),xy(v.input),xy(v.output),v.baseLayer]),
            transfers:s.transitions.map(t=>[t.type,t.fromIndex,t.toIndex]),initialRelative:xy(s.initialPosition),physics:s.physics},
        models={...topology,modelByEntity:[...order.keys()].map(id=>s.entities.find(e=>e.instanceId===id).modelName),
            rotations:[...order.keys()].map(id=>(rotationIndex(s.entities.find(e=>e.instanceId===id).rotation)+dir)%4)};
    return{physicalContextSHA256:sha(stable(exact)),augmentationFamilySHA256:sha(stable(models)),topologySHA256:sha(stable(topology)),
        physicalMergeRule:'exact placed geometry,world heights,bounds,release,physics and ordered modes; ignores IDs and unused stock only',
        augmentationRule:'group horizontal rigid siblings for quota only,not a physical-label equivalence'};
}
