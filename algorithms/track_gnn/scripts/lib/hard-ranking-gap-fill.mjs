// P54-AG: fill only frozen AF deficits; no old candidate mutation and no physics/model calls.
import {supportedChannelModes} from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import {buildNonuniformPhysicalGraph} from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import {createHorizonContract,DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION} from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
import {developmentEntry,dropCandidate,inventoryProfile} from './long-matched-geometry.mjs';
import {extendedFacts} from './extended-scope-geometry.mjs';import {enumerateLongDrops} from './long-matched-programs.mjs';
import {rawGlobalVector,spatialWalkFingerprint} from './matched-time-geometry.mjs';import {physicalLayoutSignature} from './multilayer-batch-candidates.mjs';
import {stable,fingerprint,factAliases,canonicalTurns,finite} from './extended-scope-data-protocol.mjs';
import {resourceFingerprint} from './matched-time-data-protocol.mjs';import {chooseQuartet} from './hard-ranking-geometry.mjs';
export const VERSION='hard-ranking-gap-fill-geometry-p54ag-v1',SEED=20261024;
export const LIMITS=Object.freeze({windowLengths:[6,5,4],maxSymbolicExpansionsPerSource:16000,maxRecipesPerSource:256,
    maxNewGraphAttemptsPerDeficit:512,maxQueueSourcesPerDeficit:64,maxDropProgramsInspected:12000,
    dropEnumeration:{maximumDropPrograms:40000,maximumPerShape:48},targetCombinedCandidates:72});
export const need=(v,r)=>{if(!v)throw Error('P54AG-'+r);};
const dirs=[[1,0],[0,1],[-1,0],[0,-1]],angles=[0,Math.PI/2,Math.PI,-Math.PI/2],cmp=(a,b)=>a<b?-1:a>b?1:0,rank=v=>fingerprint([SEED,v]),cache=new Map();
function mode(model,from,to){const k=[model,from,to].join(':');if(!cache.has(k))cache.set(k,angles.flatMap(rotation=>supportedChannelModes({modelName:model,rotation})).find(m=>m.entryLane==='top'&&m.inputTravelDir===from&&m.outputDir===to));return cache.get(k);}
export function wrap(candidate,extra){const{version,candidateId,...body}=candidate,saved=JSON.parse(JSON.stringify({...body,...extra,generationPurpose:'unlabelled-frozen-AF-deficit-fill-only',trainingEligible:false,formalTrainingEligible:false}));
    return{version:VERSION,candidateId:'p54ag-'+fingerprint(saved).slice(0,20),...saved};}
export function buildEntry(candidate,args,role,slotId){
    const{version,candidateId,...body}=candidate;need(version===VERSION&&candidateId==='p54ag-'+fingerprint(body).slice(0,20),'candidate-content-hash');
    const e=developmentEntry(candidate,args),contract=createHorizonContract(candidate,args.basinEvidence);
    e.row={...e.row,reservedRole:role,static:{...e.row.static,physics:DIAGNOSTIC_PHYSICS},provenance:{...e.row.provenance,
        generatorVersion:VERSION,protocolVersion:VERSION,observerVersion:HORIZON_OBSERVER_VERSION,labelSemanticsVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,diagnosticOnly:true}};
    e.expectedGlobalRaw=rawGlobalVector(e.row.static);e.globalRaw=e.expectedGlobalRaw;e.facts=extendedFacts(e);e.slotId=slotId;
    e.contractSHA256=fingerprint(contract.semanticInput);e.spatialWalkFingerprint=spatialWalkFingerprint(e.row.static);e.componentId=null;
    e.dataPurpose='unlabelled-geometry-gap-fill-not-admitted-training';return e;
}

export function windowRecipes(candidate){
    const nodes=candidate.walk.map(id=>candidate.graph.nodes.find(n=>n.channelId===id)),uses=new Map(),locked=new Set(nodes.slice(0,2).map(n=>n.instanceId));
    for(const n of nodes)uses.set(n.instanceId,(uses.get(n.instanceId)??0)+1);
    for(const t of [...(candidate.intermediateTransfers??[]),...(candidate.proposedFlight?[candidate.proposedFlight]:[])])for(const id of[t.from,t.to]){
        const n=candidate.graph.nodes.find(n=>n.channelId===id);if(n)locked.add(n.instanceId);}
    if(candidate.terminalTransfer?.type==='passive-flight')locked.add(nodes.at(-1).instanceId);
    let expanded=0;const recipes=[];const counts={unsupportedWindows:0};
    for(const length of LIMITS.windowLengths)for(let index=2;index+length<=nodes.length;index++){
        if(expanded>=LIMITS.maxSymbolicExpansionsPerSource||recipes.length>=LIMITS.maxRecipesPerSource)break;
        const window=nodes.slice(index,index+length),last=window.at(-1),layer=window[0].placement.layer,
            ids=new Set(window.map(n=>n.instanceId)),fixed=candidate.graph.entities.filter(e=>e.modelName!=='1.glb'&&!ids.has(e.instanceId)),
            blocked=new Set(fixed.filter(e=>e.layer===layer).map(e=>e.col+','+e.row)),
            end={col:last.placement.col+dirs[last.mode.outputDir][0],row:last.placement.row+dirs[last.mode.outputDir][1],direction:last.mode.outputDir};
        if(window.some(n=>uses.get(n.instanceId)!==1||locked.has(n.instanceId)||n.mode.entryLane!=='top'||n.placement.layer!==layer
                ||!['2.glb','4.glb','5.glb','6.glb','7.glb','8.glb'].includes(n.modelName))
                ||window.slice(1).some((n,i)=>!candidate.graph.edges.some(e=>e.from===window[i].channelId&&e.to===n.channelId))){counts.unsupportedWindows++;continue;}
        const tokens=window.map(n=>({node:n,delta:(n.mode.outputDir-n.mode.inputTravelDir+4)%4,key:n.modelName+':'+(n.mode.outputDir-n.mode.inputTravelDir+4)%4})),used=new Set(),occupied=new Set(),path=[];
        function visit(col,row,d){
            if(expanded>=LIMITS.maxSymbolicExpansionsPerSource||recipes.length>=LIMITS.maxRecipesPerSource)return;expanded++;
            if(path.length===length){if(col===end.col&&row===end.row&&d===end.direction&&path.some((p,i)=>p.col!==window[i].placement.col||p.row!==window[i].placement.row||p.to!==window[i].mode.outputDir))
                    recipes.push({index,length,placements:path.map(p=>({...p}))});return;}
            if(col<0||row<0||col>=candidate.graph.workspace.cols||row>=candidate.graph.workspace.rows||blocked.has(col+','+row)||occupied.has(col+','+row))return;
            if(Math.abs(col-end.col)+Math.abs(row-end.row)>length-path.length)return;
            const seen=new Set();occupied.add(col+','+row);
            const choices=tokens.map((t,i)=>({...t,i})).sort((a,b)=>cmp(rank([index,path.map(p=>[p.modelName,p.from,p.to]),a.key]),rank([index,path.map(p=>[p.modelName,p.from,p.to]),b.key]))||a.i-b.i);
            for(const t of choices){if(used.has(t.i)||seen.has(t.key))continue;seen.add(t.key);const to=(d+t.delta)%4,m=mode(t.node.modelName,d,to);if(!m)continue;
                used.add(t.i);path.push({instanceId:t.node.instanceId,modelName:t.node.modelName,col,row,layer,rotation:m.rotation,from:d,to});
                visit(col+dirs[to][0],row+dirs[to][1],to);path.pop();used.delete(t.i);}
            occupied.delete(col+','+row);
        }
        visit(window[0].placement.col,window[0].placement.row,window[0].mode.inputTravelDir);
    }
    return{recipes,expanded,...counts};
}
export function applyWindow(parent,recipe,rootParentId,args){
    const changed=new Map(recipe.placements.map(p=>[p.instanceId,p])),functional=parent.graph.entities.filter(e=>e.modelName!=='1.glb').map(e=>{
        if(!changed.has(e.instanceId))return e;const{from,to,...placement}=changed.get(e.instanceId);return placement;}),
        supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row)).map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0})),
        graph=buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory:parent.graph.inventory,workspace:parent.graph.workspace},args.evidence),
        nodes=parent.walk.map(id=>parent.graph.nodes.find(n=>n.channelId===id));
    for(const[j,p]of recipe.placements.entries())nodes[recipe.index+j]=graph.nodes.find(n=>n.instanceId===p.instanceId&&n.mode.entryLane==='top'&&n.mode.inputTravelDir===p.from&&n.mode.outputDir===p.to);
    need(nodes.every(Boolean),'window-channel-unavailable');
    return wrap(parent,{graph,walk:nodes.map(n=>n.channelId),ancestry:{candidateId:rootParentId,relationship:'same-role-4to6-window-layout-gap-fill'},
        recipe:{rootSeed:SEED,kind:'bounded-window-gap-fill',rootParentCandidateId:rootParentId,edits:[...(parent.recipe?.kind==='bounded-window-gap-fill'?parent.recipe.edits:[]),{index:recipe.index,length:recipe.length,placements:recipe.placements}]}});
}
const expected=error=>/^(P54AG-(window-channel-unavailable|global-mismatch|alias-conflict|duplicate-layout|no-spatial-change)$|P52-recipe:|P51-geometry:initial-release-pending$|P23-observer:|P25-observer:|P33-observer:|P51-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(String(error.message??error));

export function fillSlot(slot,seeds,context,options={}){
    const role=slot.proposedRole==='train-extension'?'train-new':'validation-new',retained=options.retained??[],valid=[],rejections=[],byGlobal=new Map(),queue=[],
        signatures=new Set(context.oldSignatures),allowedAliases=new Set(options.allowedAliases??[]),seenPrograms=new Set();
    for(const e of retained){const k=stable(e.expectedGlobalRaw);if(!byGlobal.has(k))byGlobal.set(k,[]);byGlobal.get(k).push(e);}
    for(const e of seeds)queue.push({entry:e,rootId:e.row.candidateId,global:context.globalByAnchor.get(e.row.candidateId)??e.expectedGlobalRaw});
    let attempts=0,symbolic=0,sources=0,inspected=0,selection=[];
    function accept(e,referenceGlobal){
        need(stable(e.expectedGlobalRaw)===stable(referenceGlobal),'global-mismatch');
        const aliases=factAliases(e.facts);need(!aliases.some(a=>context.oldAliases.has(a)&&!allowedAliases.has(a)),'alias-conflict');
        need(!signatures.has(e.legacyRotationTranslationSignature)&&!context.oldLayouts.has(e.facts.layoutHash),'duplicate-layout');
        need(!seeds.some(s=>s.spatialWalkFingerprint===e.spatialWalkFingerprint),'no-spatial-change');
        signatures.add(e.legacyRotationTranslationSignature);valid.push(e);const k=stable(e.expectedGlobalRaw);if(!byGlobal.has(k))byGlobal.set(k,[]);byGlobal.get(k).push(e);
        selection=chooseQuartet(byGlobal.get(k))??[];
    }
    function editQueued(){
        while(queue.length&&sources<LIMITS.maxQueueSourcesPerDeficit&&attempts<LIMITS.maxNewGraphAttemptsPerDeficit&&!selection.length){
            const source=queue.shift(),search=windowRecipes(source.entry.candidate);sources++;symbolic+=search.expanded;
            for(const recipe of search.recipes){if(attempts>=LIMITS.maxNewGraphAttemptsPerDeficit||selection.length)break;attempts++;
                try{const candidate=applyWindow(source.entry.candidate,recipe,source.rootId,context.args),e=buildEntry(candidate,context.args,role,slot.slotId);accept(e,source.global);
                    queue.push({entry:e,rootId:source.rootId,global:source.global});
                }catch(error){if(!expected(error))throw error;rejections.push({attempt:attempts,recipeSHA256:fingerprint(recipe),reason:String(error.message??error),physicalLabel:null});}}
        }
    }
    editQueued();
    // Only a completely empty reserved validation slot may acquire a new from-scratch seed.
    if(!selection.length&&role==='validation-new'&&seeds.length===0&&options.dropEnumeration){
        const firstMode=mode('4.glb',0,0),profiles=Array.from({length:240},(_,i)=>i).sort((a,b)=>cmp(rank(['stock',a]),rank(['stock',b]))),
            profile=profiles.find(i=>!context.oldAliases.has('resource:'+resourceFingerprint({inventory:inventoryProfile(i),workspace:{cols:18,rows:18,layers:2},startModel:'4.glb',startMode:firstMode.id})));
        if(profile!==undefined)outer:for(const[shape,programs]of options.dropEnumeration.groups){
            if(context.oldAliases.has('shape:'+canonicalTurns(shape)))continue;
            for(const program of programs){if(inspected++>=LIMITS.maxDropProgramsInspected||attempts>=LIMITS.maxNewGraphAttemptsPerDeficit||selection.length)break outer;
                const key=fingerprint(program);if(seenPrograms.has(key))continue;seenPrograms.add(key);attempts++;
                try{const rootId='p54ag-root-'+fingerprint({mechanism:slot.mechanism,program}).slice(0,16),candidate=wrap(dropCandidate(program,0,inventoryProfile(profile),rootId,context.args),
                    {ancestry:null,recipe:{rootSeed:SEED,kind:'fresh-drop-gap-seed',profile,program}}),e=buildEntry(candidate,context.args,role,slot.slotId),aliases=factAliases(e.facts);
                    need(!aliases.some(a=>context.oldAliases.has(a)),'alias-conflict');need(!signatures.has(e.legacyRotationTranslationSignature)&&!context.oldLayouts.has(e.facts.layoutHash),'duplicate-layout');
                    signatures.add(e.legacyRotationTranslationSignature);valid.push(e);const k=stable(e.expectedGlobalRaw);byGlobal.set(k,[e]);allowedAliases.clear();aliases.forEach(a=>allowedAliases.add(a));
                    queue.push({entry:e,rootId:e.row.candidateId,global:e.expectedGlobalRaw});editQueued();
                    // Once a new component is acquired, do not switch roots to cherry-pick capacity.
                    break outer;
                }catch(error){if(!expected(error))throw error;rejections.push({attempt:attempts,recipeSHA256:key,reason:String(error.message??error),physicalLabel:null});}
            }
        }
    }
    finite(valid);return{slotId:slot.slotId,role,mechanism:slot.mechanism,newEntries:valid,selected:selection,rejections,attempts,symbolicExpansions:symbolic,sourcesInspected:sources,programsInspected:inspected,
        deficit:4-selection.length,reason:selection.length?null:attempts>=LIMITS.maxNewGraphAttemptsPerDeficit?'graph-attempt-budget':'bounded-window-neighbourhood-exhausted'};
}
export const enumerateDrops=()=>enumerateLongDrops(LIMITS.dropEnumeration);
