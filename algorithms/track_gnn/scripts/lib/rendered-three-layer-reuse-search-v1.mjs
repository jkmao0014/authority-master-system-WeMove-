import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {alignedModes} from './rendered-forward-pose3d-v4.mjs';
import {multiLevelModes,passageUsage} from './rendered-multilevel-reuse-v1.mjs';
import {createSupportedGroovePolicy} from './rendered-supported-groove-policy-v1.mjs';
import {supportVariants,topGrooveModes,fitsStock,groundSuccessors,closeRoute} from './two-layer-natural-drop.mjs';
import {worldPort,quaternion,applyR,transpose,modelQuery,planScheme} from './rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {pointOnArc} from './rendered-gravity-channel-policy-v1.mjs';
import {staticRoute} from './rendered-pose3d-curriculum-v1.mjs';
import {decisionInput,nativeKey} from './rendered-pose3d-search-v2.mjs';
import {candidateStock} from './rendered-pose3d-web-search-v7.mjs';
import {searchKit} from './platform-two-layer-v2.mjs';
import {PROJECT_ROOT,sha,stable} from './platform-simulation.mjs';

import {retainByBlockCount,countsByPhysicalSize} from './rendered-physical-count-portfolio-v1.mjs';

export const REUSE_SEARCH_METHOD='three-layer-return-and-catch-v1';
export const REUSE_SEARCH_VERSION='three-layer-return-and-catch-v4';
const PROFILE_PATH=resolve(PROJECT_ROOT,'assets/data/three-layer-reuse-profile-v1.json');
const layerHeight=48;
const tolerance=.000021;
const same=(a,b)=>a.every((x,i)=>Math.abs(x-b[i])<tolerance);
const inside=([x,y,z],area)=>x>=24&&x<=area.cols*48-24&&y<=-24&&y>=24-area.rows*48&&z>=24&&z<=120;
const byVisit=(state,v)=>state.entities.find(e=>e.id===v.id);
const part=(id,mode,center_mm)=>({id,model:mode.model,r:mode.r,center_mm,quaternion_xyzw:quaternion(mode.r)});
const modeKey=m=>stable([m.model,m.r,m.input,m.output]);
const nextVisit=(entity,mode)=>({id:entity.id,input:mode.input,output:mode.output,kind:mode.kind,
    provenance:mode.provenance,witness:mode.localPoints});
let validatedProfiles;

export function reuseOpening(plan){
    const models=new Map(plan.entities.map(entity=>[entity.id,entity.model]));
    return plan.visits.slice(0,4).map(visit=>models.get(visit.id));
}

export function reuseStartVariants(plan,flight,input){
    const id=plan.visits[0].id;
    const original=byVisit(plan,plan.visits[0]);
    const passes=plan.visits.filter(visit=>visit.id===id);
    const visitsById=new Set(plan.visits.map(visit=>visit.id));
    const matches=(a,b)=>same(a.position_mm,b.position_mm)&&same(a.normal,b.normal);
    const targets=passes.map(visit=>[worldPort(original,visit.input),worldPort(original,visit.output)]);
    const modes=multiLevelModes().filter(mode=>mode.model!==original.model&&input.nativeInventory[mode.model]
        &&(input.startModel==='auto'||input.startModel===mode.model+'.glb'));
    const policy=createSupportedGroovePolicy(),result=new Map();
    const kit=searchKit(input.nativeInventory);
    const supportOptions=supportVariants(input.nativeInventory).filter(mode=>mode.model===original.model);
    for(const mode of modes){
        const start=part(id,mode,original.center_mm);
        const compatible=(candidate,[a,b])=>matches(a,worldPort(start,candidate.input))&&matches(b,worldPort(start,candidate.output));
        if(!compatible(mode,targets[0])||!bearing(start,'bottom').passed)continue;
        const poseModes=modes.filter(candidate=>candidate.model===mode.model&&stable(candidate.r)===stable(mode.r));
        const replacement=[mode,...targets.slice(1).map(target=>poseModes.find(candidate=>compatible(candidate,target)))];
        if(replacement.some(candidate=>!candidate))continue;
        let index=0;
        const visits=plan.visits.map(visit=>visit.id===id?nextVisit(start,replacement[index++]):visit);
        const unchanged=plan.entities.map(body=>body.id===id?start:body);
        const layouts=[unchanged];
        if(!fitsStock(unchanged,input.nativeInventory)){
            // Reuse the released block as a support when the replacement start
            // would otherwise exceed the inventory.
            for(const body of unchanged.filter(body=>body.model===start.model&&!visitsById.has(body.id))){
                for(const support of supportOptions){
                    layouts.push(unchanged.map(entity=>entity===body?part(body.id,support,body.center_mm):entity));
                }
            }
        }
        for(const entities of layouts){
            if(!fitsStock(entities,input.nativeInventory)||visits.some(visit=>visit.id===id
                &&!policy.channel(entities,start,visit).allowed))continue;
            const variant={entities,visits};
            const key=nativeKey(variant);
            if(result.has(key))continue;
            const draft=planScheme({...variant,id:'alternate-start-'+key.slice(0,20),title:'三层轨道'});
            draft.kit=kit;
            const scheme=renderedCatalog().WTrack.validate(draft);
            result.set(key,{key,plan:variant,scheme,flights:[flight],usage:passageUsage(variant),
                stock:candidateStock({plan:variant})});
        }
    }
    return [...result.values()];
}

function profiles(){
    if(validatedProfiles)return validatedProfiles;
    const file=JSON.parse(readFileSync(PROFILE_PATH,'utf8'));
    if(file.version!==1)throw Error('未知三层回穿端口配置');
    const modes=new Map(multiLevelModes().map(m=>[modeKey(m),m]));
    const flatModes=new Map(topGrooveModes().map(m=>[modeKey(m),m]));
    function resolveMode(item,lookup){
        const mode=lookup.get(modeKey(item));
        if(!mode)throw Error('三层回穿端口配置与积木模型不匹配');
        return mode;
    }
    validatedProfiles=file.profiles.map(p=>({
        core:p.core.map(m=>resolveMode(m,modes)),carriers:p.carriers,
        receivers:p.receivers.map(m=>resolveMode(m,flatModes)),
    }));
    return validatedProfiles;
}

function roundRobin(items,group,limit){
    const byGroup=new Map();
    for(const item of items){
        const key=group(item);
        if(!byGroup.has(key))byGroup.set(key,[]);
        byGroup.get(key).push(item);
    }
    const buckets=[...byGroup.values()],out=[];
    for(let i=0;out.length<limit&&buckets.some(rows=>rows[i]);i++)
        for(const rows of buckets)if(rows[i]&&out.length<limit)out.push(rows[i]);
    return out;
}

function closedReturn(input,profile,policy){
    const [startMode,downMode,middleMode,returnMode]=profile.core;
    if(input.startModel!=='auto'&&input.startModel!==startMode.model+'.glb')return [];
    const inventory=input.nativeInventory;
    const center=[Math.floor(input.cols/2)*48+24,-Math.floor(input.rows/2)*48-24,120];
    const start=part('start',startMode,center);
    let prefix={inventory,entities:[start],visits:[nextVisit(start,startMode)]};
    for(const [i,mode] of [downMode,middleMode,returnMode].entries()){
        const proposal=alignedModes(prefix,[mode]).find(p=>inside(p.entity.center_mm,input)&&
            (i===2?p.alreadyPlaced&&p.entity.id===start.id:!p.alreadyPlaced&&p.entity.center_mm[2]===120-i*48));
        if(!proposal)return [];
        prefix={...prefix,entities:proposal.alreadyPlaced?prefix.entities:[...prefix.entities,proposal.entity],
            visits:[...prefix.visits,proposal.visit]};
    }
    const outlet=worldPort(start,prefix.visits.at(-1).output);
    if(outlet.normal[2]!==0||Math.abs(outlet.position_mm[2]-96)>tolerance)return [];
    const supports=supportVariants(inventory),results=[];
    for(const [index,mode] of profile.carriers.entries()){
        const carrier=part('return-carrier',mode,[center[0],center[1],72]);
        const entities=[...prefix.entities,carrier];
        if(entities.some(e=>e!==carrier&&same(e.center_mm,carrier.center_mm)))continue;
        const middle=byVisit(prefix,prefix.visits[2]);
        for(const [i,parent] of [start,middle].entries()){
            const position=[parent.center_mm[0],parent.center_mm[1],24];
            const available=supports.map(s=>part('ground-support-'+i,s,position))
                .filter(e=>fitsStock([...entities,e],inventory));
            const chosen=available[(index+i*2)%available.length];
            if(!chosen)break;
            entities.push(chosen);
        }
        if(entities.length!==6||!fitsStock(entities,inventory))continue;
        if(!policy.channel(entities,start,prefix.visits.at(-1)).allowed)continue;
        results.push({...prefix,entities});
    }
    return results;
}

function catchChoices(state,input,profile){
    const source=byVisit(state,state.visits.at(-1));
    const outlet=worldPort(source,state.visits.at(-1).output);
    const expectedNormal=outlet.normal.map(v=>-v);
    const choices=[];
    for(const cells of [1,2]){
        const center=[source.center_mm[0]+cells*layerHeight*outlet.normal[0],
            source.center_mm[1]+cells*layerHeight*outlet.normal[1],24];
        if(!inside(center,input)||state.entities.some(e=>same(e.center_mm,center)
            ||same(e.center_mm,[center[0],center[1],72])))continue;
        for(const m of profile.receivers){
            if(!same(m.inormal,expectedNormal))continue;
            const receiver=part('lower-catch',m,center),entities=[...state.entities,receiver];
            if(!fitsStock(entities,input.nativeInventory))continue;
            choices.push({state:{...state,entities,visits:[...state.visits,nextVisit(receiver,m)]},
                flight:{kind:'natural-drop',from:source.id,to:receiver.id,receiverModel:receiver.model}});
        }
    }
    return choices;
}

function proposedAction(before,after){
    const visit=after.visits.at(-1);
    const existing=before.entities.some(e=>e.id===visit.id);
    const repeated=before.visits.some(v=>v.id===visit.id);
    return {kind:repeated?'reuse-visited-entity':existing?'visit-preplaced-entity':'place-with-bearing-prerequisites',
        newEntities:existing?[]:[byVisit(after,visit)],visit};
}


function priorityFrontier(items, predicted, width) {
    const ranked=items.map((item,i)=>({...item,score:predicted[i].score}))
        .sort((a,b)=>b.score-a.score||a.key.localeCompare(b.key));
    // Preserve one geometric alternative alongside model-guided choices.
    const retained=[ranked[0],items[0],...ranked.slice(1)];
    return [...new Map(retained.map(item=>[item.key,item.child])).values()].slice(0,width);
}

// Open grooves with a nearby floor along the ball centreline get first probe
// opportunities. A missing floor is a priority signal, never a rejection.
function unsupportedSamples(body,visit){
    const down=applyR(transpose(body.r),[0,0,-1]);
    const mesh=modelQuery(body.model).query;
    return [.125,.25,.375,.5,.625,.75,.875].filter(fraction=>{
        const hits=mesh.hits(pointOnArc(visit.witness,fraction),down);
        return !hits.some(distance=>distance>0&&distance<=12);
    }).length;
}

export function reuseTailChoices(plan,flight,input,excluded,limit){
    if(limit===0)return [];
    const state={entities:plan.entities.filter(entity=>entity.id!==plan.visits.at(-1).id),
        visits:plan.visits.slice(0,-1),inventory:input.nativeInventory};
    const kit=searchKit(input.nativeInventory);
    const possibilities=[];
    for(const child of groundSuccessors(state,input)){
        if(child.entities.length!==state.entities.length+1||!fitsStock([...child.entities,{model:'MK'}],state.inventory))continue;
        const candidate=closeRoute(child,input,kit,flight);
        if(!candidate)continue;
        const key=nativeKey(candidate.plan),visit=child.visits.at(-1),body=byVisit(child,visit);
        if(excluded.has(key))continue;
        possibilities.push({...candidate,key,flights:[flight],usage:passageUsage(candidate.plan),
            unsupported:unsupportedSamples(body,visit),
            heading:worldPort(body,visit.output).normal.join(','),model:body.model});
    }
    const ordered=possibilities.sort((a,b)=>a.unsupported-b.unsupported||a.key.localeCompare(b.key));
    const unique=[...new Map(ordered.map(row=>[row.key,row])).values()];
    const choices=[];
    for(const missing of new Set(unique.map(row=>row.unsupported))){
        choices.push(...roundRobin(unique.filter(row=>row.unsupported===missing),row=>row.heading,limit-choices.length));
        if(choices.length===limit)break;
    }
    return choices;
}

export async function searchReuseWithCatch(input,{score,limit,signal,includeOpenings=false}){
    const policy=createSupportedGroovePolicy(),kit=searchKit(input.nativeInventory);
    const seen=new Set(),candidates=[];
    const openingClosures=new Map();
    let openings=0,catchActions=0,scoredActions=0;

    function archive(frontier,base,head){
        for(const child of frontier){
            const candidate=closeRoute(child,input,kit,base.flight);
            if(!candidate)continue;
            const key=nativeKey(candidate.plan);
            if(seen.has(key))continue;
            seen.add(key);
            const usage=passageUsage(candidate.plan);
            if(usage.routeLayers!==3||usage.upperThenLowerBodies!==1)continue;
            candidates.push({key,head,plan:candidate.plan,scheme:candidate.scheme,flights:[base.flight],
                stock:candidateStock(candidate),usage});
        }
    }

    async function extend(frontier,head,width,targetCount){
        const proposals=frontier.flatMap(state=>groundSuccessors(state,input)
            .filter(child=>(targetCount===undefined||child.entities.length+1===targetCount)
                &&fitsStock([...child.entities,{model:'MK'}],input.nativeInventory))
            .map(child=>({state,child,action:proposedAction(state,child)})));
        const nextModel=({child})=>byVisit(child,child.visits.at(-1)).model+':'+child.visits.at(-1).kind;
        const ordered=proposals.map(proposal=>({...proposal,key:nativeKey(proposal.child),
            order:sha(head+stable(proposal.child.visits.at(-1)))}))
            .sort((a,b)=>a.order.localeCompare(b.order)||a.key.localeCompare(b.key));
        const unique=[...new Map(ordered.map(item=>[item.key,item])).values()];
        const shortlist=roundRobin(unique,nextModel,12);
        if(!shortlist.length)return [];
        signal.throwIfAborted();
        const predicted=await score(shortlist.map(item=>({kind:'action',input:decisionInput(item.state,item.action)})));
        scoredActions+=predicted.length;
        return priorityFrontier(shortlist,predicted,width);
    }

    let lengthFrontier=[];
    for(const p of profiles()){
        signal.throwIfAborted();
        const head=p.core.map(m=>m.model).join('>');
        for(const opening of closedReturn(input,p,policy)){
            openings++;
            const catches=catchChoices(opening,input,p);
            if(!catches.length)continue;
            const beforeReturn={...opening,visits:opening.visits.slice(0,-1)};
            const pairs=[[beforeReturn,opening],...catches.map(c=>[opening,c.state])];
            const values=await score(pairs.map(([before,after])=>({kind:'action',
                input:decisionInput(before,proposedAction(before,after))})));
            scoredActions+=values.length;
            const staged=catches.map((base,i)=>({...base,priority:values[i+1].score})).sort((a,b)=>b.priority-a.priority);
            for(const base of staged){
                catchActions++;
                if(includeOpenings){
                    const end=closeRoute(base.state,input,kit,base.flight);
                    if(end){
                        const key=nativeKey(end.plan);
                        openingClosures.set(key,{key,head,plan:end.plan,scheme:end.scheme,flights:[base.flight],
                            usage:passageUsage(end.plan),stock:candidateStock(end)});
                    }
                }
                let frontier=[base.state];
                for(let depth=1;depth<=4&&frontier.length;depth++){
                    frontier=await extend(frontier,head,Math.min(depth<=2?3:2,input.beamWidth));
                    archive(frontier,base,head);
                }
                const grown=frontier.filter(state=>state.entities.length+1===12);
                if(grown.length)lengthFrontier.push({frontier:grown,base,head});
            }
        }
    }
    const attemptedByCount={};
    // Each length has its own expansion allowance. A short branch cannot take
    // the slots assigned to 13–16 placed bodies.
    const openingLimit=Math.max(1,Math.min(8,Math.floor(input.budget/16)));
    for(const count of [13,14,15,16]){
        const batch=roundRobin(lengthFrontier,row=>row.head+':'+row.base.flight.receiverModel,openingLimit);
        attemptedByCount[count]=batch.length;
        const next=[];
        for(const lane of batch){
            const frontier=await extend(lane.frontier,lane.head,Math.min(2,input.beamWidth),count);
            if(!frontier.length)continue;
            archive(frontier,lane.base,lane.head);
            next.push({...lane,frontier});
        }
        lengthFrontier=next;
    }
    const shortOpenings=[...openingClosures.values()];
    const openingScores=shortOpenings.length?await score(shortOpenings.map(row=>({kind:'route',
        input:staticRoute({plan:row.plan},input.nativeInventory)}))):[];
    const direct=shortOpenings.map((row,i)=>({...row,predicted:openingScores[i]}));
    if(!candidates.length)return {entries:[],openingPool:direct,diagnostics:{openings,catchActions,scoredActions,attemptedByCount,
        generatedByCount:{},retainedByCount:{},retained:0}};
    signal.throwIfAborted();
    const scores=await score(candidates.map(candidate=>({kind:'route',
        input:staticRoute({plan:candidate.plan},input.nativeInventory)})));
    const ranked=candidates.map((row,i)=>({...row,predicted:scores[i]}))
        .sort((a,b)=>b.predicted.score-a.predicted.score||b.stock.totalEntities-a.stock.totalEntities||a.key.localeCompare(b.key));
    const size=row=>row.stock.totalEntities;
    const baseline=roundRobin(ranked.filter(row=>size(row)<=12),row=>row.head+':'+size(row)+':'+row.flights[0].receiverModel,
        Math.ceil(limit/2));
    const entries=retainByBlockCount(ranked,limit,size,{baseline,preferred:[13,14,15,16,12,11,10,9]});
    return {entries,openingPool:includeOpenings?[...ranked.filter(row=>size(row)<=12),...direct]:[],
        diagnostics:{openings,catchActions,scoredActions,scoredRoutes:scores.length,retained:entries.length,
        attemptedByCount,generatedByCount:countsByPhysicalSize(candidates,size),retainedByCount:countsByPhysicalSize(entries,size)}};
}
