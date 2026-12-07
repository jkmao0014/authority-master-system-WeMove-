// P49: additive geometry exploration; frozen P47/P48 protocols and observers are not changed.
import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { LOWER_LANDING_INTERFACE } from '../../assets/vendor/motion-design/ReuseThenLandingObserver.js';
import { createUnifiedContract } from '../../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { canonicalLoopTurns } from './structural-coverage-pilot.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';
import { fingerprint, resourceFingerprint, finite, stable, SEED } from './matched-time-data-protocol.mjs';
import { createPreflightRow, inventoryProfile, selectQuartet, capacityReservation } from './matched-time-geometry.mjs';

export const VERSION = 'expanded-registered-curved-return-geometry-p49-v1';
export const LIMITS = Object.freeze({ maximumUpperEntities:15, maximumLowerVisits:6, maximumExpandedStates:4000000,
    maximumRecipesPerRootMechanism:64, maximumRoots:80, maximumWorkingEntriesPerPool:32,
    workspace:{cols:18,rows:18,layers:2}, functionalEntityMaximum:16, rootSeed:SEED });
const dirs=[[1,0],[0,1],[-1,0],[0,-1]], angles=[0,Math.PI/2,Math.PI,-Math.PI/2];
const cmp=(a,b)=>a<b?-1:a>b?1:0;
const need=(ok,reason)=>{if(!ok)throw Error('P49-'+reason);};
const pointKey=p=>['x','y','z'].map(k=>Number(p[k].toFixed(7))).join(',');
const hole=n=>[pointKey(n.input),pointKey(n.output)].sort().join('|');
const turnWord=path=>path.filter(p=>p.from!==p.to).map(p=>(p.to-p.from+4)%4===1?'R':'L').join('');
export const structuralRootForPath=path=>'p41-root-'+hash(['straight-fed-curved-return',canonicalLoopTurns(turnWord(path))]).slice(0,16);
function topMode(model,from,to){return angles.flatMap(rotation=>supportedChannelModes({modelName:model,rotation})).find(m=>
    (m.entryLane==='top'||m.terminal)&&m.inputTravelDir===from&&(to===null?m.terminal:m.outputDir===to));}
function entity(id,model,p,layer=1){const m=topMode(model,p.from,p.to);need(m,'registered-top-mode');
    return{instanceId:id,modelName:model,col:p.col,row:p.row,layer,rotation:m.rotation};}
function graphFor(functional,inventory,args){const supports=functional.filter(e=>e.layer===1&&!functional.some(f=>f.layer===0&&f.col===e.col&&f.row===e.row))
    .map(e=>({instanceId:'support-'+e.instanceId,modelName:'1.glb',col:e.col,row:e.row,layer:0,rotation:0}));
    return buildNonuniformPhysicalGraph({entities:[...functional,...supports],inventory,workspace:LIMITS.workspace},args.evidence);}

// Cache nodes built from the same registered graph builder, not guessed port coordinates.
export function registeredNodeTemplates(args){const cache=new Map();return(model,from,to,p)=>{
    const k=[model,from,to].join(':');if(!cache.has(k)){
        const placement=entity('template',model,{col:7,row:7,from,to});
        const graph=graphFor([placement],inventoryProfile(80),args);
        cache.set(k,graph.nodes.filter(n=>n.instanceId==='template'));
    }
    const shift=q=>q&&({x:q.x+p.col-7,y:q.y,z:q.z+p.row-7});
    return cache.get(k).map(n=>({...n,input:shift(n.input),output:shift(n.output)}));
};}

// A top walk may enter an earlier 4/7/8 lower opening from the registered 11
// drop, then traverse additional *different* lower holes. No 9/10
// counterflow, new flight interface, contact tolerance, or physical guidance.
export function enumerateExpandedReturns(args,{progress=()=>{}}={}){
    const templates=registeredNodeTemplates(args),groups=new Map(), occupied=new Map(),path=[];
    let expanded=0,dropClosures=0,lowerWalks=0,recipeCount=0,truncated=false,lastProgress=0;
    function lowerPrograms(upper){
        const last=upper.at(-1),drop=templates('11.glb',last.from,last.to,last).find(n=>n.mode.entryLane==='top');
        const variants=(index,assignments)=>{
            const p=upper[index],models=p.from===p.to?['4.glb']:['7.glb','8.glb'];
            if(index===upper.length-1)return[];
            return models.filter(m=>!assignments[index]||assignments[index]===m).flatMap(model=>templates(model,p.from,p.to,p)
                .filter(n=>['middle','lower-high','lower-low'].includes(n.mode.entryLane))
                .map(n=>({...n,model,index})));
        };
        const nextIndex=node=>occupied.get([Math.floor(node.output.x+dirs[node.mode.outputDir][0]*1e-5),
            Math.floor(node.output.z+dirs[node.mode.outputDir][1]*1e-5)].join(','));
        function walk(current,lower,assignments,used){
            if(lower.length>=2){
                lowerWalks++;const direction=current.mode.outputDir,[dx,dz]=dirs[direction],p=upper[current.index];
                const free=n=>!occupied.has([p.col+dx*n,p.row+dz*n].join(','));
                for(const landing of [false,true]){
                    if(landing&&!(current.modeId==='7.glb:nonuniform:0:1-0'||current.modeId==='8.glb:nonuniform:0:1-2'))continue;
                    const tail=landing?3:1;if(!Array.from({length:tail},(_,i)=>i+1).every(free)||upper.length+tail>16)continue;
                    const mechanism=landing?'reuse-before-lower-ground-receiver':'straight-fed-curved-return',rootId=structuralRootForPath(upper);
                    const key=rootId+':'+mechanism;if(!groups.has(key))groups.set(key,[]);const group=groups.get(key);
                    if(group.length>=LIMITS.maximumRecipesPerRootMechanism)continue;
                    const recipe={upper:structuredClone(upper),lower:lower.map(n=>({index:n.index,model:n.model,modeId:n.modeId})),
                        models:upper.map((p,i)=>i===upper.length-1?'11.glb':assignments[i]??(p.from===p.to?'4.glb':'7.glb')),
                        mechanism,rootId};
                    // Exact recipe uniqueness only; full layout/history checks follow below.
                    const signature=fingerprint(recipe);if(!group.some(r=>r.signature===signature)){group.push({...recipe,signature});recipeCount++;}
                }
            }
            if(lower.length>=LIMITS.maximumLowerVisits)return;
            const index=nextIndex(current);if(index===undefined)return;
            for(const node of variants(index,assignments)){
                const key=index+':'+hole(node);if(used.has(key)||!measuredPortConnection(current,node).ok)continue;
                // Include the historical straight-first family too; its root is
                // retained and any layout duplicates/exposure are checked later.
                const next={...assignments,[index]:node.model},seen=new Set(used);seen.add(key);walk(node,[...lower,node],next,seen);
            }
        }
        walk(drop,[],{},new Set());
    }
    function visit(col,row,incoming){
        if(expanded>=LIMITS.maximumExpandedStates){truncated=true;return;}expanded++;
        if(col<1||col>16||row<1||row>16||occupied.has(col+','+row))return;
        if(path.length+1>=6){
            // The drop must exit toward an earlier eligible entity. Its ports get
            // checked against exact registered templates and later the full graph.
            const target=occupied.get([col+dirs[incoming][0],row+dirs[incoming][1]].join(','));
            if(target!==undefined&&(target===0||path[target].from!==path[target].to)){
                const p={col,row,from:incoming,to:incoming,drop:true};occupied.set(col+','+row,path.length);
                dropClosures++;lowerPrograms([...path,p]);occupied.delete(col+','+row);
            }
        }
        if(path.length+1>=LIMITS.maximumUpperEntities)return;
        occupied.set(col+','+row,path.length);
        for(const delta of [0,1,3]){const to=(incoming+delta)%4;path.push({col,row,from:incoming,to});
            visit(col+dirs[to][0],row+dirs[to][1],to);path.pop();if(truncated)break;}
        occupied.delete(col+','+row);
        if(expanded-lastProgress>=250000){lastProgress=expanded;progress({stage:'symbolic-registered-geometry',expanded,dropClosures,recipeCount});}
    }
    // A curve-first start frees its lower-high opening; an interior top channel
    // otherwise occupies that opening's neighbour. Starting 4, 7, or 8 changes
    // the true initial context and cannot be mixed in one four-route task.
    for(const to of [0,1,3]){path.push({col:7,row:7,from:0,to});occupied.set('7,7',0);
        visit(7+dirs[to][0],7+dirs[to][1],to);occupied.delete('7,7');path.pop();}
    const roots=[...new Set([...groups.values()].flatMap(rs=>rs.map(r=>r.rootId)))].sort((a,b)=>cmp(fingerprint([SEED,a]),fingerprint([SEED,b]))).slice(0,LIMITS.maximumRoots);
    const recipes=[...groups.values()].flat().filter(r=>roots.includes(r.rootId)).sort((a,b)=>cmp(a.signature,b.signature));
    return{recipes,enumeration:{expandedStates:expanded,searchTruncatedByBudget:truncated,dropClosures,lowerWalks,
        recipesBeforeRootLimit:recipeCount,selectedRecipes:recipes.length,selectedRoots:roots.length,rootIds:roots,
        limitation:'deterministic bounded exploration, not exhaustive feasibility proof'}};
}

export function candidateFromRecipe(recipe,inventory,args){
    const functional=recipe.upper.map((p,i)=>entity('e'+i,recipe.models[i],p)),g=graphFor(functional,inventory,args);
    const upper=recipe.upper.map((p,i)=>g.nodes.find(n=>n.instanceId==='e'+i&&n.mode.entryLane==='top'&&n.mode.inputTravelDir===p.from&&n.mode.outputDir===p.to));
    const lower=recipe.lower.map(p=>g.nodes.find(n=>n.instanceId==='e'+p.index&&n.modeId===p.modeId));
    need(upper.every(Boolean)&&lower.every(Boolean),'recipe-channel');const source=lower.at(-1),direction=source.mode.outputDir,[dx,dz]=dirs[direction];
    const landing=recipe.mechanism==='reuse-before-lower-ground-receiver';
    const tail=(landing?[[1,'receiver','4.glb'],[2,'ground-straight','2.glb'],[3,'mk','MK.glb']]:[[1,'mk','MK.glb']])
        .map(([distance,id,model])=>entity(id,model,{col:source.placement.col+dx*distance,row:source.placement.row+dz*distance,
            from:direction,to:model==='MK.glb'?null:direction},0));
    need(tail.every(t=>!functional.some(e=>e.col===t.col&&e.row===t.row)),'occupied-flight-column');
    const graph=graphFor([...functional,...tail],inventory,args),nodes=[...upper,...lower];
    const pick=id=>graph.nodes.find(n=>n.instanceId===id&&(n.terminal||n.mode.entryLane==='top'&&n.mode.inputTravelDir===direction&&n.mode.outputDir===direction));
    const intermediateAt=nodes.length-1;if(landing)nodes.push(pick('receiver'),pick('ground-straight'));
    const end=pick('mk'),flight={from:source.channelId,to:landing?pick('receiver').channelId:end.channelId,
        type:'passive-flight-candidate',geometryStatus:'requires-rapier',hardConstraintPassed:null};
    const taskFamilyId='p48-task-'+resourceFingerprint({inventory:graph.inventory,workspace:graph.workspace,startModel:nodes[0].modelName,startMode:nodes[0].modeId}).slice(0,20);
    const body={graph,walk:nodes.map(n=>n.channelId),endChannelId:end.channelId,mechanism:recipe.mechanism,
        poolId:recipe.rootId+':'+recipe.mechanism+':'+taskFamilyId,structuralRootId:recipe.rootId,routeFamilyId:recipe.rootId+'-family',routeLineageId:recipe.rootId+'-lineage',
        taskFamilyId,taskId:taskFamilyId+'-development',ancestry:null,terminalTransfer:{type:landing?'contact':'passive-flight'},
        ...(landing?{intermediateTransfers:[{...flight,interfaceVersion:LOWER_LANDING_INTERFACE}]}:{proposedFlight:flight}),
        recipe:{rootSeed:SEED,kind:'registered-drop-to-reused-lower-walk',...recipe,intermediateAt:landing?intermediateAt:null,
            structuralRootUsesUnchangedP41UpperShapeIdentity:true},generationPurpose:'real-geometry-feasibility-only-no-role-or-physical-label',
        trainingEligible:false,formalTrainingEligible:false};
    finite(body);const saved=JSON.parse(JSON.stringify(body));return{version:VERSION,candidateId:'p49-'+fingerprint(saved).slice(0,20),...saved};
}

export function generateExpandedReturns(args,history,baseEntries,{progress=()=>{}}={}){
    const enumeration=enumerateExpandedReturns(args,{progress}),working=new Map(),rejected=[],releaseCache=new Map(),unadmitted=[];
    const oldSignatures=new Set(args.geometryHistory.map(physicalLayoutSignature)),historyAliases=new Set(history.aliases),
        existingLayouts=new Set(baseEntries.map(e=>e.facts.layoutHash));
    let attempted=0;
    for(const recipe of enumeration.recipes){
        const first=topMode(recipe.models[0],recipe.upper[0].from,recipe.upper[0].to);
        const key=recipe.rootId+':'+recipe.mechanism+':'+recipe.models[0]+':'+first.id;
        if(!working.has(key))working.set(key,[]);const pool=working.get(key);
        if(pool.length>=LIMITS.maximumWorkingEntriesPerPool)continue;
        const inventory=inventoryProfile(80+enumeration.enumeration.rootIds.indexOf(recipe.rootId));attempted++;
        try{const candidate=candidateFromRecipe(recipe,inventory,args),contract=createUnifiedContract(candidate,args.basinEvidence),release=auditPhysicalRelease(candidate,args.root);
            if(release.status!=='reference-clearance-compatible'){
                const reason='pending-initial-release-evidence';rejected.push({recipeHash:recipe.signature,reason,releaseReason:release.reason,
                    kind:'geometry-preflight-pending-not-physical-failure'});
                unadmitted.push({candidate,release,geometryContractAccepted:true,scopeAdmitted:false,
                    lowerVisitCount:recipe.lower.length,plannedReusedEntities:contract.plannedReusedEntities,
                    rejectionReason:reason,runStatus:'not-run',captureLabel:null,labelMask:false,formalTrainingEligible:false});continue;}
            const entry=createPreflightRow(candidate,args,releaseCache);
            if(historyAliases.has('layout:'+entry.facts.layoutHash)||oldSignatures.has(entry.legacyRotationTranslationSignature)||existingLayouts.has(entry.facts.layoutHash)){
                rejected.push({recipeHash:recipe.signature,reason:'historical-or-P48-layout-duplicate',kind:'geometry-preflight-rejection-not-physical-failure'});continue;}
            if(!pool.some(e=>e.facts.layoutHash===entry.facts.layoutHash))pool.push(entry);
        }catch(e){
            const message=String(e.message??e);if(!/^(P49-|P48-recipe:|P23-observer:|P25-observer:|P33-observer:|entity-overlap$|unsupported-placement$|inventory-exceeded$|layout-out-of-bounds$|illegal-port-connection$|repeated-physical-channel$)/.test(message))throw e;
            rejected.push({recipeHash:recipe.signature,reason:message,kind:'geometry-preflight-rejection-not-physical-failure'});
        }
        if(attempted%100===0)progress({stage:'real-graph-and-release-audit',attempted,workingPools:working.size});
    }
    const added=[],poolAttempts=[],unpooled=[];
    for(const[poolId,rows]of working){const quartet=selectQuartet(rows);poolAttempts.push({poolId,legalWorkingCandidates:rows.length,
        accepted:Boolean(quartet),reason:quartet?null:'requires-four-layouts-and-same-global-spatial-hard-pair'});
        if(quartet)added.push(...quartet);else unpooled.push(...rows);}
    const entries=[...baseEntries,...added],capacity=capacityReservation(entries,history.aliases);
    return{version:VERSION,limits:LIMITS,entries,addedCandidateCount:added.length,baseCandidateCount:baseEntries.length,
        enumeration:enumeration.enumeration,realGraphAttempts:attempted,recipesSkippedAtWorkingPoolLimit:enumeration.recipes.length-attempted,
        poolAttempts,rejected,unadmitted,unpooled,capacity,
        physicalTrialsExecuted:0,trainingRuns:0,modelTestOpened:false,formalTrainingEligible:false};
}

export function auditExpandedEntry(entry,args){
    const c=entry.candidate,{version,candidateId,...body}=c;
    need(version===VERSION&&candidateId==='p49-'+fingerprint(body).slice(0,20),'candidate-hash');
    const rebuilt=buildNonuniformPhysicalGraph({entities:c.graph.entities,inventory:c.graph.inventory,workspace:c.graph.workspace},args.evidence);
    need(stable(JSON.parse(JSON.stringify(rebuilt)))===stable(c.graph),'graph-rebuild');
    need(c.structuralRootId===structuralRootForPath(c.recipe.upper),'upper-root-laundering');
    need(stable(createPreflightRow(c,args,new Map()))===stable(entry),'derived-entry');return true;
}

export function auditPendingGeometry(record,args){
    const c=record.candidate,{version,candidateId,...body}=c;
    need(version===VERSION&&candidateId==='p49-'+fingerprint(body).slice(0,20),'pending-candidate-hash');
    const rebuilt=buildNonuniformPhysicalGraph({entities:c.graph.entities,inventory:c.graph.inventory,workspace:c.graph.workspace},args.evidence);
    need(stable(JSON.parse(JSON.stringify(rebuilt)))===stable(c.graph),'pending-graph-rebuild');
    const contract=createUnifiedContract(c,args.basinEvidence),release=auditPhysicalRelease(c,args.root);
    need(release.status==='pending-release-evidence'&&stable(release)===stable(record.release),'pending-release-evidence');
    need(stable(contract.plannedReusedEntities)===stable(record.plannedReusedEntities),'pending-reuse');
    need(record.geometryContractAccepted===true&&record.scopeAdmitted===false&&record.runStatus==='not-run'
        &&record.captureLabel===null&&record.labelMask===false&&record.formalTrainingEligible===false,'pending-not-a-physical-label');return true;
}
