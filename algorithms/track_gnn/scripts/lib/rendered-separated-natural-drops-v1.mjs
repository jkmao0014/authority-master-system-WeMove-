import {bearing} from './rendered-reverse-descent-v3.mjs';
import {pointOnArc} from './rendered-gravity-channel-policy-v1.mjs';
import {closeRoute, groundSuccessors, fitsStock, supportVariants, topGrooveModes} from './two-layer-natural-drop.mjs';
import {applyR, modelQuery, quaternion, transpose, worldPort} from './rendered-two-layer-plans-v1.mjs';
import {sha, stable} from './platform-simulation.mjs';

export const SEPARATED_DROP_VERSION = 'separated-natural-drops-v1';
export const SEPARATED_DROP_METHOD = 'separated-natural-drops';

const same = (a,b) => a.every((value,index) => Math.abs(value-b[index]) < .0001);
const column = e => e.center_mm.slice(0,2);
const place = (id,mode,center_mm) => ({id,model:mode.model,r:mode.r,center_mm,quaternion_xyzw:quaternion(mode.r)});
const visit = (id,mode) => ({id,input:mode.input,output:mode.output,kind:mode.kind,witness:mode.localPoints});
const bodyOf = (plan,id) => plan.entities.find(body => body.id === id);
const dot = (a,b) => a.reduce((sum,value,i) => sum+value*b[i],0);
const sub = (a,b) => a.map((value,i) => value-b[i]);

function fitBoard(entities,input){
    const occupied=new Set(entities.map(e=>e.center_mm.map(Math.round).join(',')));
    if(occupied.size!==entities.length)return null;
    let offset=[0,0];
    const bounds=[[24,input.cols*48-24],[24-input.rows*48,-24]];
    for(const [axis,[lo,hi]] of bounds.entries()){
        const range=entities.map(body=>Math.round(body.center_mm[axis]));
        const min=Math.min(...range),max=Math.max(...range);
        if(max-min>hi-lo)return null;
        offset[axis]=min<lo?lo-min:max>hi?hi-max:0;
    }
    return entities.map(body=>({...body,center_mm:[body.center_mm[0]+offset[0],body.center_mm[1]+offset[1],body.center_mm[2]]}));
}

function continuous(mode){
    const down=applyR(transpose(mode.r),[0,0,-1]);
    const mesh=modelQuery(mode.model).query;
    return [.25,.5,.75].every(fraction=>mesh.hits(pointOnArc(mode.localPoints,fraction),down)
        .some(distance=>distance>0&&distance<=12));
}

function row(candidate,flights,score){
    const key=sha(stable([candidate.plan.entities.map(body=>[body.model,body.center_mm,body.r]).sort(),
        candidate.plan.visits.map(visit=>[visit.id,visit.input,visit.output])]));
    return {...candidate,key,kit:candidate.scheme.kit,flights,rank:score,method:SEPARATED_DROP_METHOD};
}

export function separatedDropProposals(parents,input,signal){
    const inventory=input.nativeInventory, supports=supportVariants(inventory);
    const launchModes=topGrooveModes().filter(mode=>inventory[mode.model]
        &&(input.startModel==='auto'||mode.model+'.glb'===input.startModel)
        &&bearing(mode,'bottom').passed&&continuous(mode));
    const unique=new Map();
    for(const {static:{plan,flight,scheme}} of parents){
        signal.throwIfAborted();
        const dropIndex=plan.visits.findIndex(v=>v.id===flight.from);
        if(dropIndex<0||plan.visits[dropIndex+1]?.id!==flight.to)continue;
        const previousSource=bodyOf(plan,flight.from),previousReceiver=bodyOf(plan,flight.to);
        const direction=worldPort(previousSource,plan.visits[dropIndex].output).normal;
        if(direction[2]!==0)continue;
        const originalSpan=dot(sub(previousReceiver.center_mm,previousSource.center_mm),direction);
        const shift=originalSpan>72?-48:48;
        const travelled=new Set(plan.visits.map(v=>v.id));
        for(let receive=0;receive<=dropIndex;receive++){
            const target=bodyOf(plan,plan.visits[receive].id);
            const inlet=worldPort(target,plan.visits[receive].input);
            if(Math.abs(target.center_mm[2]-72)>.001||inlet.normal[2]!==0||Math.abs(inlet.position_mm[2]-96)>.001)continue;
            const feedDirection=inlet.normal.map(v=>-v);
            const mid=plan.visits.slice(receive,dropIndex+1).map(v=>bodyOf(plan,v.id));
            const supportsOfMid=plan.entities.filter(body=>!travelled.has(body.id)&&Math.abs(body.center_mm[2]-24)<.001
                &&mid.some(upper=>same(column(upper),column(body))));
            for(let end=plan.visits.length-1;end>=dropIndex+2;end--){
                const remaining=plan.visits.slice(receive,end);
                const lower=plan.visits.slice(dropIndex+1,end).map(v=>bodyOf(plan,v.id)).map(body=>({...body,
                    center_mm:body.center_mm.map((value,i)=>value+shift*direction[i])}));
                const carried=[...mid,...supportsOfMid,...lower];
                if(carried.length+4>16)continue;
                for(const gap of [2,1]){
                    const center=target.center_mm.map((value,i)=>i===2?120:value+gap*48*inlet.normal[i]);
                    if(carried.some(body=>same(column(body),center.slice(0,2))))continue;
                    for(const mode of launchModes.filter(mode=>same(mode.onormal,feedDirection))){
                        const top=place('upper-feed',mode,center);
                        const entities=[top,...carried];
                        const columnSupports=[];
                        for(const height of [24,72]){
                            const support=supports.map(s=>place('upper-support-'+height,s,[center[0],center[1],height]))
                                .find(s=>fitsStock([...entities,...columnSupports,s,{model:'MK'}],inventory));
                            if(!support)break;
                            columnSupports.push(support);
                        }
                        if(columnSupports.length!==2)continue;
                        // Leave one cell available for the terminal when translating against the board edge.
                        const last=remaining.at(-1),lastBody=lower.at(-1);
                        const exit=worldPort(lastBody,last.output).normal;
                        const terminal={center_mm:lastBody.center_mm.map((value,i)=>value+48*exit[i])};
                        const fitted=fitBoard([...entities,...columnSupports,terminal],input);
                        if(!fitted)continue;
                        const state={entities:fitted.slice(0,-1),visits:[visit(top.id,mode),...remaining],inventory};
                        const first={from:top.id,to:target.id},second={from:flight.from,to:flight.to};
                        const candidate=closeRoute(state,input,scheme.kit,second);
                        if(!candidate)continue;
                        const lane=[shift, gap, mode.kind,mid.length,target.model,previousReceiver.model].join(':');
                        const primary=shift<0&&gap===2&&mode.kind==='straight';
                        const curvedNear=shift<0&&gap===1&&mode.kind==='quarter-arc';
                        const rank={lane,primary,curvedNear,mid:mid.length};
                        const proposal=row(candidate,[first,second],rank);
                        if(!unique.has(proposal.key))unique.set(proposal.key,proposal);
                    }
                }
            }
        }
    }
    return [...unique.values()];
}

export function pickSeparatedDrops(generated,limit){
    const sorted=[...generated].sort((a,b)=>Number(b.rank.primary)-Number(a.rank.primary)
        ||Number(b.rank.curvedNear)-Number(a.rank.curvedNear)||a.rank.mid-b.rank.mid
        ||b.plan.entities.length-a.plan.entities.length||a.key.localeCompare(b.key));
    const lanes=new Map();
    const chosen=[];
    for(const item of sorted){
        const key=item.rank.lane;
        if(!lanes.has(key))lanes.set(key,item);
    }
    for(const predicate of [row=>row.rank.primary,row=>row.rank.curvedNear]){
        const item=[...lanes.values()].find(candidate=>predicate(candidate)&&!chosen.includes(candidate));
        if(item&&chosen.length<limit)chosen.push(item);
    }
    for(const item of [...lanes.values(),...sorted]){
        if(chosen.length===limit)break;
        if(!chosen.includes(item))chosen.push(item);
    }
    return chosen;
}

export function repairSeparatedDrop(entry,input){
    const {plan,flights,scheme}=entry.static;
    const to=flights[1].to, receiver=bodyOf(plan,to);
    const index=plan.visits.findIndex(v=>v.id===to);
    const inlet=worldPort(receiver,plan.visits[index].input);
    const dropped=new Set(plan.visits.slice(index).map(v=>v.id));
    const before=plan.entities.filter(body=>!dropped.has(body.id));
    const inventory=input.nativeInventory;
    for(const mode of topGrooveModes().filter(mode=>mode.kind==='straight'&&mode.model!==receiver.model
        &&same(mode.inormal,inlet.normal)&&continuous(mode))){
        const replacement=place(to,mode,receiver.center_mm);
        if(!same(worldPort(replacement,mode.input).position_mm,inlet.position_mm))continue;
        const entities=[...before,replacement];
        if(!fitsStock([...entities,{model:'MK'}],inventory))continue;
        const state={entities,visits:[...plan.visits.slice(0,index),visit(to,mode)],inventory};
        for(const next of [state,...groundSuccessors(state,input).slice(0,2)]){
            const candidate=closeRoute(next,input,scheme.kit,flights[1]);
            if(candidate)return row(candidate,flights,null);
        }
    }
    return null;
}
