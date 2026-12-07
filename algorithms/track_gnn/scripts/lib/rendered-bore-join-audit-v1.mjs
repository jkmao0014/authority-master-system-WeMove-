// Necessary port graph and bounded concrete joins. No engine or training labels.
import assert from 'node:assert/strict';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {I,cubeRotations,applyR,quaternion,worldPort,channelPath,poseBearing,certifyLayoutPath,planScheme} from './rendered-two-layer-plans-v1.mjs';
import {sha,stable} from './platform-simulation.mjs';

export const JOIN_TOLERANCE_MM=.00002;
const neg=p=>p.map(x=>-x),distance=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]);
const cellKey=p=>p.join(',');
export const latticePoint=p=>p.map(x=>24+48*Math.round((x-24)/48));
export function portState(p,travel){
    // Relaxed necessary graph: preserve absolute height, quotient horizontal
    // translations by48mm. All registered channel endpoints are on a12mm grid,
    // except the retained10nm model5 annotation residual.
    const q=p.map(x=>Math.round(x/12));
    assert(p.every((x,i)=>Math.abs(x-q[i]*12)<=.000011));
    return [...q.slice(0,2).map(x=>(x%4+4)%4),q[2],...travel].join(',');
}
export function posedChannelModes(){
    const c=renderedCatalog(),rotations=cubeRotations(),modes=[];
    for(const proof of c.proof.models){
        const model=c.modelMap.get(proof.modelId);
        for(const [channelIndex,channel] of proof.channels.entries()){
            if(channel.terminal)continue;
            for(const reverse of [false,true])for(const [rotationIndex,r] of rotations.entries()){
                const input=reverse?channel.outputPortId:channel.inputPortId,output=reverse?channel.inputPortId:channel.outputPortId;
                const ports=[input,output].map(id=>model.ports.find(p=>p.id===id));
                const [ip,op]=ports.map(p=>applyR(r,p.position_m.map(x=>x*1000)));
                const [inormal,onormal]=ports.map(p=>applyR(r,p.normal));
                modes.push({id:proof.modelId+':'+channelIndex+':'+Number(reverse)+':'+rotationIndex,
                    model:model.name,input,output,r,ip,op,inormal,onormal,channelKind:channel.path.kind});
            }
        }
    }
    return modes;
}
export function necessaryPortGraph(modes,layers=4){
    const edges=[],adj=new Map(),reverse=new Map(),states=new Set();
    for(let layer=0;layer<layers;layer++)for(const m of modes){
        const centre=[24,24,24+48*layer],from=portState(add(centre,m.ip),neg(m.inormal)),to=portState(add(centre,m.op),m.onormal);
        const edge={modeId:m.id,layer,from,to};edges.push(edge);states.add(from);states.add(to);
        if(!adj.has(from))adj.set(from,[]);adj.get(from).push(edge);
        if(!reverse.has(to))reverse.set(to,[]);reverse.get(to).push(edge);
    }
    function reach(start,backwards=false){
        const found=new Map([[start,null]]),queue=[start],map=backwards?reverse:adj;
        for(let i=0;i<queue.length;i++)for(const e of map.get(queue[i])??[]){
            const next=backwards?e.from:e.to;if(found.has(next))continue;found.set(next,e);queue.push(next);
        }
        return found;
    }
    return {edges,states:[...states].sort(),adj,reach};
}
const makeEntity=(id,mode,centre)=>({id,model:mode.model,center_mm:centre,r:mode.r,quaternion_xyzw:quaternion(mode.r)});
export function kitStock(k){return Object.fromEntries(k.data.items.map(i=>[i.definition.model_id.replace('rendered/',''),i.quantity]));}
const counted=entities=>{const counts={};for(const e of entities)counts[e.model]=(counts[e.model]??0)+1;return counts;};
export const fitsStock=(entities,stock)=>Object.entries(counted(entities)).every(([m,n])=>n<=(stock[m]??0));

export function boundedJoinSearch(modes,kits,config){
    assert(Number.isInteger(config.maximumAdapters)&&config.maximumAdapters>=1&&config.maximumAdapters<=6);assert(config.maximumPopsPerStart>0);
    const graph=necessaryPortGraph(modes,config.layers),byId=new Map(modes.map(m=>[m.id,m]));
    const backwards=new Map();for(const e of graph.edges){if(!backwards.has(e.to))backwards.set(e.to,[]);backwards.get(e.to).push(e);}
    const target=portState([24,24,96],[0,0,-1]),distanceToTarget=new Map([[target,0]]),distanceQueue=[target];
    for(let i=0;i<distanceQueue.length;i++)for(const e of backwards.get(distanceQueue[i])??[]){
        if(distanceToTarget.has(e.from))continue;distanceToTarget.set(e.from,distanceToTarget.get(e.to)+1);distanceQueue.push(e.from);
    }
    const logs=[],rawCandidates=[],rejectedExamples=[],candidateKeys=new Set(),stocks=kits.map(k=>kitStock(k));
    const starts=modes.filter(m=>['2','4'].includes(m.model)&&stable(m.r)===stable(I)&&m.input==='x-:2'&&m.output==='x+:2');
    const shafts=modes.filter(m=>['2','3','4','5','6'].includes(m.model)&&m.channelKind==='straight'&&m.inormal[2]===1&&m.onormal[2]===-1
        &&distance(m.ip,[0,0,24])<=JOIN_TOLERANCE_MM&&distance(m.op,[0,0,-24])<=JOIN_TOLERANCE_MM);
    // Only one canonical roll per model/direction, as in the frozen baseline.
    const uniqueShafts=[...new Map(shafts.map(m=>[m.model+':'+m.input,m])).values()];
    for(const source of starts)for(const sourceLayer of config.sourceLayers){
        const centre=[168,-264,24+48*sourceLayer],initial={entities:[makeEntity('source',source,centre)],visits:[{id:'source',input:source.input,output:source.output}],lastMode:source};
        const counters={source:source.model,sourceLayer,expanded:0,alignedSuccessors:0,stockRejected:0,occupiedRejected:0,shortestGraphPruned:0,
            suffixAligned:0,suffixNoStock:0,uniqueCandidates:0,capped:false,byAdapterDepth:{}};
        // Depth-first traversal bounds retained frontier memory independently of
        // branch count. The frozen pop budget still limits exploration explicitly.
        const queue=[initial];
        while(queue.length&&counters.expanded<config.maximumPopsPerStart){
            const node=queue.pop(),depth=node.entities.length-1,last=node.entities.at(-1),out=worldPort(last,node.visits.at(-1).output);
            counters.expanded++;counters.byAdapterDepth[depth]=(counters.byAdapterDepth[depth]??0)+1;
            if((distanceToTarget.get(portState(out.position_mm,out.normal))??Infinity)>config.maximumAdapters-depth){counters.shortestGraphPruned++;continue;}
            if(out.normal[2]===-1){
                for(const shaft of uniqueShafts){
                    const proposed=sub(out.position_mm,shaft.ip),shaftCentre=latticePoint(proposed);
                    if(shaftCentre[2]!==72||distance(proposed,shaftCentre)>JOIN_TOLERANCE_MM)continue;
                    const bore=makeEntity('bore',shaft,shaftCentre),mk=makeEntity('finish',{model:'MK',r:I},[shaftCentre[0],shaftCentre[1],24]);
                    const entities=[...node.entities,bore,mk];
                    if(new Set(entities.map(e=>cellKey(e.center_mm))).size!==entities.length)continue;
                    counters.suffixAligned++;
                    const fits=kits.filter(k=>fitsStock(entities,kitStock(k)));
                    if(!fits.length){counters.suffixNoStock++;if(rejectedExamples.length<8)rejectedExamples.push({reason:'stock',entities,visits:node.visits,counts:counted(entities)});continue;}
                    const key=sha(stable(entities.map(e=>({model:e.model,center_mm:e.center_mm,r:e.r}))));
                    if(candidateKeys.has(key))continue;candidateKeys.add(key);counters.uniqueCandidates++;
                    rawCandidates.push({id:'bore-join-'+key.slice(0,16),entities,
                        visits:[...node.visits,{id:'bore',input:shaft.input,output:shaft.output},{id:'finish',input:'z+:1',output:null}],
                        fitsKits:fits.map(k=>({id:k.id,name:k.name})),adapterCount:depth,physicalStatus:'not-run',trainingEligible:false});
                }
            }
            if(depth===config.maximumAdapters)continue;
            const state=portState(out.position_mm,out.normal);
            for(const edge of graph.adj.get(state)??[]){
                if((distanceToTarget.get(edge.to)??Infinity)>config.maximumAdapters-depth-1){counters.shortestGraphPruned++;continue;}
                const m=byId.get(edge.modeId),proposed=sub(out.position_mm,m.ip),nextCentre=latticePoint(proposed);
                if(nextCentre[2]!==24+48*edge.layer||distance(nextCentre,proposed)>JOIN_TOLERANCE_MM)continue;
                counters.alignedSuccessors++;
                if(node.entities.some(e=>cellKey(e.center_mm)===cellKey(nextCentre))){counters.occupiedRejected++;continue;}
                const entity=makeEntity('adapter-'+(depth+1),m,nextCentre),entities=[...node.entities,entity];
                // Reserve MK, but not a particular bore model. Empty support cells
                // are counted as a necessary inventory bound, not supplied free.
                const cells=new Set(entities.map(e=>cellKey(e.center_mm))),required=new Set(cells);
                for(const e of entities)for(let z=e.center_mm[2]-48;z>=24;z-=48)required.add(cellKey([e.center_mm[0],e.center_mm[1],z]));
                // MK can itself occupy a required lower support cell. Do not add
                // a spurious extra block to this necessary lower bound.
                if(required.size>16||!stocks.some(stock=>fitsStock(entities,stock))){counters.stockRejected++;
                    if(rejectedExamples.length<8)rejectedExamples.push({reason:required.size>16?'minimum-support-count':'stock',entities,
                        visits:[...node.visits,{id:entity.id,input:m.input,output:m.output}],counts:counted(entities),requiredCells:required.size});
                    continue;
                }
                queue.push({entities,visits:[...node.visits,{id:entity.id,input:m.input,output:m.output}],lastMode:m});
            }
        }
        counters.capped=queue.length>0;counters.pending=queue.length;logs.push(counters);
    }
    return {config,logs,rawCandidates,rejectedExamples,
        qualification:'Finite DFS, fixed2/4 upright top-channel source, source layers2/3, adapter limit in config, then a certified centred bore in layer2 and upright ground MK. Original48mm grid and24 cube rotations. Each visit uses a distinct cube; reuse, more adapters, other releases, other terminals and bore stacks excluded. Graph ignores collisions/support/stock; concrete candidates have port/lattice/stock checks but still require support and complete-mesh clearance. Capped runs are incomplete.',
        physicsRuns:0,addedTrainingSamples:0,deployed:false};
}

// Try supports from real remaining inventory and all sampled bearing-qualified
// poses. Every rejection remains explicit; no claim of complete support search.
export function checkConcreteJoin(candidate,kits,{maximumAssignments=256,maximumSupportPops=2048,step=.2}={}){
    const active=candidate.entities,path=[];
    for(const v of candidate.visits.slice(0,-1))path.push(...channelPath(active.find(e=>e.id===v.id),v.input,v.output));
    const source=active[0],input=worldPort(source,candidate.visits[0].input),release=add(input.position_mm,input.normal.map(x=>-12.8*x));
    const finish=active.at(-1),floor=renderedCatalog().proof.basin.floorLocalY;
    path.unshift(release);path.push([finish.center_mm[0],finish.center_mm[1],finish.center_mm[2]+floor+8+.5]);
    const activeClearance=certifyLayoutPath(active,path,{step});
    const compact=p=>({passed:p.passed,continuousLowerBound_mm:p.continuousLowerBound_mm,sampleCount:p.samples.length,
        minimumSampleClearance_mm:Math.min(...p.samples.map(s=>s.clearance)),groundClearance_mm:p.groundClearance_mm});
    const joins=[];
    for(let i=1;i<candidate.visits.length;i++){
        const a=candidate.visits[i-1],b=candidate.visits[i],pa=worldPort(active.find(e=>e.id===a.id),a.output),pb=worldPort(active.find(e=>e.id===b.id),b.input);
        joins.push({from:a.id,to:b.id,gap_mm:distance(pa.position_mm,pb.position_mm),opposed:distance(pa.normal,neg(pb.normal))===0});
    }
    assert(joins.every(j=>j.opposed&&j.gap_mm<=JOIN_TOLERANCE_MM));
    const evidence={id:candidate.id,joins,release:{position_mm:release,inputPosition_mm:input.position_mm,inputNormal:input.normal},activeClearance:compact(activeClearance),staticQualified:false,
        physicsStatus:'not-run',trainingEligible:false,supportAssignments:0,supportPops:0,supportCapped:false};
    if(!activeClearance.passed){evidence.rejection='active-mesh-clearance';return evidence;}
    const byCell=new Map(active.map(e=>[cellKey(e.center_mm),e])),missing=new Map();
    for(const e of active)for(let z=e.center_mm[2]-48;z>=24;z-=48){const centre=[e.center_mm[0],e.center_mm[1],z];if(!byCell.has(cellKey(centre)))missing.set(cellKey(centre),centre);}
    evidence.requiredSupportCells=[...missing.values()];
    if(active.length+missing.size>16){evidence.rejection='support-count';return evidence;}
    const bearingCache=new Map(),bearing=(e,face)=>{const key=e.model+stable(e.r)+face;if(!bearingCache.has(key))bearingCache.set(key,poseBearing(e,face));return bearingCache.get(key);};
    // Existing active-to-active bearings cannot be repaired by filling other cells.
    const fixedBearings=[];
    for(const upper of active)if(upper.center_mm[2]>24){const lower=byCell.get(cellKey(add(upper.center_mm,[0,0,-48])));
        if(lower)fixedBearings.push({upper:upper.id,lower:lower.id,bottom:bearing(upper,'bottom'),top:bearing(lower,'top')});
        else if(!bearing(upper,'bottom').passed){evidence.rejection='active-bottom-bearing';evidence.badBearing=upper.id;return evidence;}
    }
    evidence.fixedBearings=fixedBearings;
    if(fixedBearings.some(b=>!b.bottom.passed||!b.top.passed)){evidence.rejection='active-pair-bearing';return evidence;}
    const supportPoses=[];
    for(const model of renderedCatalog().catalog.models){if(model.name==='MK')continue;for(const r of cubeRotations()){
        const e=makeEntity('support', {model:model.name,r},[24,24,24]);if(bearing(e,'top').passed&&bearing(e,'bottom').passed)supportPoses.push(e);
    }}
    const centres=[...missing.values()].sort((a,b)=>a[2]-b[2]||a[0]-b[0]||a[1]-b[1]);
    let found=null;
    for(const kit of kits.filter(k=>fitsStock(active,kitStock(k)))){
        const remaining=kitStock(kit);for(const e of active)remaining[e.model]--;
        const chosen=[];
        function visit(i){
            if(found)return;
            if(evidence.supportAssignments>=maximumAssignments||evidence.supportPops>=maximumSupportPops){evidence.supportCapped=true;return;}
            evidence.supportPops++;
            if(i===centres.length){
                evidence.supportAssignments++;const all=[...active,...chosen],proof=certifyLayoutPath(all,path,{step});
                if(proof.passed)found={kit:{id:kit.id,name:kit.name},entities:all,clearance:compact(proof)};
                return;
            }
            for(const pose of supportPoses){
                if(!remaining[pose.model])continue;
                const e={...pose,id:'support-'+(i+1),center_mm:centres[i]};
                // Local clearance eliminates a blocking support without consuming
                // the full assignment budget. Full union is rechecked at the leaf.
                const proof=certifyLayoutPath([e],path,{step});if(!proof.passed)continue;
                remaining[e.model]--;chosen.push(e);visit(i+1);chosen.pop();remaining[e.model]++;
                if(found||evidence.supportCapped)return;
            }
        }
        visit(0);if(found||evidence.supportCapped)break;
    }
    if(found){
        const plan={id:candidate.id,title:'横向顶部轨道接竖直中心孔：几何候选',family:'horizontal-to-centre-bore-diagnostic',entities:found.entities,visits:candidate.visits,
            declaration:{type:'unverified-horizontal-to-bore',portAlignmentTolerance_mm:JOIN_TOLERANCE_MM}};
        evidence.staticQualified=true;evidence.supported=found;evidence.plan=plan;evidence.scheme=planScheme(plan);evidence.plannedPath_mm=path;
    }else evidence.rejection=evidence.supportCapped?'support-budget':'no-bearing-clear-support-in-scope';
    return evidence;
}
