// A separate, reference-free surface generator. Enumerate abstract shapes before allocating model poses.
import assert from 'node:assert/strict';
import {surfaceModes,createSingleLayerSampler,randomSource,pathFamily} from './single-layer-long-sampler.mjs';
import {finishWebCandidate,candidateStock,nativeKit} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {worldPort} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {staticRoute} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
export const VERSION='single-layer-topology-first-v1';
export const DIRECTIONS=[[1,0],[0,1],[-1,0],[0,-1]];
const turn=(heading,symbol)=>(heading+({S:0,L:1,R:3}[symbol]))%4;
const heading=normal=>DIRECTIONS.findIndex(([x,y])=>normal[0]===x&&normal[1]===y&&normal[2]===0);
export function modeSymbol(mode){
    const incoming=heading(mode.inormal.map(x=>-x)),outgoing=heading(mode.onormal);
    if(incoming<0||outgoing<0)return null;
    const delta=(outgoing-incoming+4)%4;
    if(mode.kind==='straight'&&delta===0)return 'S';
    return mode.kind==='quarter-arc'?(delta===1?'L':delta===3?'R':null):null;
}
export function programForPlan(plan){
    return plan.visits.filter(visit=>visit.output).map(visit=>{
        const body=plan.entities.find(entity=>entity.id===visit.id);
        const incoming=heading(worldPort(body,visit.input).normal.map(x=>-x)),outgoing=heading(worldPort(body,visit.output).normal);
        assert(incoming>=0&&outgoing>=0);
        const delta=(outgoing-incoming+4)%4;
        assert([0,1,3].includes(delta));return delta===0?'S':delta===1?'L':'R';
    }).join('');
}
export function shapeCapacity(inventory){
    const models=new Map();
    for(const mode of surfaceModes())if(modeSymbol(mode)){
        const group=modeSymbol(mode)==='S'?'straight':'curve';
        assert(!models.has(mode.model)||models.get(mode.model)===group);
        models.set(mode.model,group);
    }
    return {straight:[...models].filter(([,g])=>g==='straight').reduce((sum,[m])=>sum+(inventory[m]??0),0),
        curve:[...models].filter(([,g])=>g==='curve').reduce((sum,[m])=>sum+(inventory[m]??0),0)};
}
export function enumeratePrograms({totalBodies,cols=12,rows=12,capacity,rootCell=[Math.floor(cols/2),Math.floor(rows/2)]}){
    assert(Number.isInteger(totalBodies)&&totalBodies>=2&&totalBodies<=16);
    const count=totalBodies-1,programs=[],occupied=new Set([rootCell.join(',')]);let nodes=0;
    function dfs(index,x,y,direction,straight,curve,program){
        nodes++;
        for(const symbol of index===0?['S']:['S','L','R']){
            const s=straight+Number(symbol==='S'),c=curve+Number(symbol!=='S');
            if(s>capacity.straight||c>capacity.curve)continue;
            const out=turn(direction,symbol),[dx,dy]=DIRECTIONS[out],nx=x+dx,ny=y-dy,key=nx+','+ny;
            if(nx<0||nx>=cols||ny<0||ny>=rows||occupied.has(key))continue;
            const next=program+symbol;
            if(index+1===count){programs.push(next);continue;}
            occupied.add(key);dfs(index+1,nx,ny,out,s,c,next);occupied.delete(key);
        }
    }
    dfs(0,rootCell[0],rootCell[1],1,0,0,'');
    return {programs,nodes,totalBodies,cols,rows,rootCell,capacity,
        scope:'Exhaustive only for fixed-cell north-entry straight-start self-avoiding planar S/L/R skeletons, given straight/arc stock capacities. No claim over all model/pose assignments, crossing/reuse, other primitives, roots or physical successes.'};
}
export function programCells(program,root_mm){
    let direction=1,position=[...root_mm];const cells=[position],outDirections=[];
    for(const symbol of program){direction=turn(direction,symbol);outDirections.push(direction);
        const [dx,dy]=DIRECTIONS[direction];position=[position[0]+48*dx,position[1]+48*dy,24];cells.push(position);}
    return {cells,outDirections};
}
export function createTopologySampler(raw,{samplingWeights={}}={}){
    const base=createSingleLayerSampler(raw),modes=surfaceModes().filter(mode=>modeSymbol(mode));
    const baseKit=nativeKit({...raw,minimumLayers:1,maxLayers:1});
    const rootByMode=new Map(base.roots.map(root=>[root.modeId,root]));
    const buckets=new Map();for(const mode of modes){const key=heading(mode.inormal.map(x=>-x))+':'+heading(mode.onormal);
        if(!buckets.has(key))buckets.set(key,[]);buckets.get(key).push(mode);}
    const capacity=shapeCapacity(base.inventory),risk=m=>(samplingWeights[m+':straight:late']??1)<.1;
    function fill(program,{seed,maximumNodes=256}={}){
        assert(program[0]==='S'&&/^[SLR]+$/.test(program)&&program.length+1<=15);
        const random=randomSource(seed),root_mm=base.roots[0].state.entities[0].center_mm;
        const geometry=programCells(program,root_mm),stock={...base.inventory},entities=[],visits=[],modeIds=[];
        let nodes=0,finishChecks=0,result=null;
        function dfs(index,incoming){
            if(result||nodes>=maximumNodes)return;
            if(index===program.length){
                finishChecks++;
                // Finalization performs the SAME complete release/path/raw-mesh/stock/gravity validation.
                // Ground-only construction needs no bearing search. No partial proof is relaxed at admission.
                const candidate=finishWebCandidate({inventory:base.inventory,entities,visits},baseKit,base.area,base.policy);
                if(!candidate)return;
                const counts=candidateStock(candidate);
                assert.equal(counts.totalEntities,program.length+1);assert.equal(counts.supportEntities,0);
                assert(candidate.plan.entities.every(entity=>entity.center_mm[2]===24));
                candidate.scheme.name='单层形状覆盖采样 · '+counts.totalEntities+'块';
                candidate.scheme.description='先独立枚举平面路径形状，再按库存分配原始积木姿态；完整原始几何校验通过，物理结果另记。';
                result={candidate,counts,program,seed,modeIds:[...modeIds],physicalKey:physicalKey(staticRoute(candidate,base.inventory)),
                    familyKey:pathFamily(candidate.plan,base.inventory),nodes,finishChecks};return;
            }
            const outgoing=geometry.outDirections[index],phase=index<3?'early':'late';
            const options=(buckets.get(incoming+':'+outgoing)??[]).filter(mode=>stock[mode.model]>0 && (index>0||rootByMode.has(mode.id)));
            const multiplicity={};for(const mode of options)multiplicity[mode.model]=(multiplicity[mode.model]??0)+1;
            const requiredStraight=[...program.slice(index)].filter(symbol=>symbol==='S').length;
            const safeStraight=Object.entries(stock).reduce((sum,[model,quantity])=>sum+(risk(model)?0:quantity*Number(modes.some(mode=>mode.model===model&&modeSymbol(mode)==='S'))),0);
            const needFragileEarly=index<3 && requiredStraight>safeStraight;
            const ordered=options.map(mode=>{
                const evidence=Math.max(.01,samplingWeights[mode.model+':'+mode.kind+':'+phase]??1);
                const urgency=needFragileEarly&&risk(mode.model)?8:1;
                const weight=evidence*urgency*stock[mode.model]/multiplicity[mode.model];
                return {mode,order:-Math.log(Math.max(Number.MIN_VALUE,random()))/weight};
            }).sort((a,b)=>a.order-b.order||a.mode.id.localeCompare(b.mode.id));
            for(const {mode} of ordered){
                if(result||nodes++>=maximumNodes)break;
                const id=index===0?'start':'step-'+index;
                entities.push({id,model:mode.model,r:mode.r,quaternion_xyzw:mode.quaternion_xyzw,center_mm:geometry.cells[index]});
                visits.push({id,input:mode.input,output:mode.output,kind:mode.kind,provenance:mode.provenance,witness:mode.localPoints,closedVertical:false});
                modeIds.push(mode.id);stock[mode.model]--;dfs(index+1,outgoing);stock[mode.model]++;
                modeIds.pop();visits.pop();entities.pop();
            }
        }
        dfs(0,1);
        return result??{candidate:null,program,seed,nodes,finishChecks};
    }
    return {fill,base,modes,capacity,version:VERSION};
}
