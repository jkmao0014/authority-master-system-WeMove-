import assert from 'node:assert/strict';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {planScheme, quaternion, worldPort} from './rendered-two-layer-plans-v1.mjs';
import {supportVariants, topGrooveModes, fitsStock, closeRoute} from './two-layer-natural-drop.mjs';
import {bearing} from './rendered-reverse-descent-v3.mjs';
import {candidateStock, validatePose3dInput} from './rendered-pose3d-web-search-v7.mjs';
import {measureNaturalDrop} from './two-layer-natural-drop-physics.mjs';
import {sha, stable} from './platform-simulation.mjs';
import {retainByBlockCount,countsByPhysicalSize} from './rendered-physical-count-portfolio-v1.mjs';
import {SEPARATED_DROP_METHOD,SEPARATED_DROP_VERSION,pickSeparatedDrops,repairSeparatedDrop,separatedDropProposals}
    from './rendered-separated-natural-drops-v1.mjs';
import * as baseline from '../../assets/vendor/wemove-numerics/v1/marble-sim.mjs';
import * as bullet from '../../../../packages/marble-physics/bullet.mjs';
const engine=process.env.WEMOVE_LIVE_BULLET==='1'?bullet:baseline;

const same = (a,b) => a.every((value,index) => Math.abs(value-b[index]) < 0.0001);
const bounds = ([x,y], {cols,rows}) => x >= 24 && x <= cols*48-24 && y <= -24 && y >= 24-rows*48;
const onColumn = (a,b) => a.center_mm[0] === b.center_mm[0] && a.center_mm[1] === b.center_mm[1];

async function passingParents(twoLayer, signal) {
    const cached = twoLayer.cachedComparison;
    if(cached?.searchId === twoLayer.searchId && cached.environmentHash === twoLayer.environmentHash) {
        const passed = new Set(cached.rows.filter(row => row.label.status === 'success').map(row => row.candidateId));
        return twoLayer.entries.filter(entry => passed.has(entry.candidateId));
    }
    const passed = [];
    for(const entry of twoLayer.entries) {
        signal.throwIfAborted();
        if((await measureNaturalDrop(entry.static, engine)).passed) passed.push(entry);
    }
    return passed;
}

function shortenedParents(parents, input) {
    const stock = input.nativeInventory, shortened = new Map();
    for(const {static:{plan,scheme,flight}} of parents) {
        const catchIndex = plan.visits.findIndex(visit => visit.id === flight.to);
        if (catchIndex < 2) continue;
        for(let count=catchIndex+2; count<plan.visits.length; count++) {
            const visits = plan.visits.slice(0,count);
            const used = new Set(visits.map(visit => visit.id));
            const raised = plan.entities.filter(entity => used.has(entity.id) && entity.center_mm[2] === 72);
            const entities = plan.entities.filter(entity => used.has(entity.id) ||
                (entity.center_mm[2] === 24 && raised.some(other => onColumn(other,entity))));
            if (entities.length > 12) continue;
            const route = closeRoute({entities,visits,inventory:stock},input,scheme.kit,flight);
            if (route) shortened.set(route.scheme.scheme_id,route);
        }
    }
    return [...shortened.values()].sort((a,b) => b.plan.entities.length-a.plan.entities.length);
}

function portfolio(parents, input, limit) {
    const stock = input.nativeInventory;
    const bearings = supportVariants(stock);
    const modes = topGrooveModes().filter(mode => mode.inormal[2] === 0 &&
        (input.startModel === 'auto' || mode.model + '.glb' === input.startModel) && bearing(mode,'bottom').passed);
    const groups = new Map();
    const seen = new Set();
    for (const candidate of parents) {
        const {entities,visits} = candidate.plan;
        const original = entities.find(entity => entity.id === visits[0].id);
        const receiver = entities.find(entity => entity.id === visits[1].id);
        const inlet = worldPort(original,visits[0].input);
        const receive = worldPort(receiver,visits[1].input);
        // Reuse a real middle-layer straight approach and land directly on its next channel.
        if(inlet.normal[2] !== 0 || !same(receive.normal,inlet.normal) ||
            !same(receiver.center_mm,original.center_mm.map((x,i) => x-48*inlet.normal[i]))) continue;
        const occupied = new Set(entities.map(entity => entity.center_mm.join(',')));
        for (const gap of [2,1]) {
            const center = original.center_mm.map((x,i) => i===2?120:x+gap*48*inlet.normal[i]);
            const column = [24,72].map(z=>[center[0],center[1],z]);
            if (!bounds(center,input) || [...column,center].some(p=>occupied.has(p.join(',')))) continue;
            for (const mode of modes.filter(m => same(m.onormal, inlet.normal.map(x=>-x)))) {
                const start = {id:'highest',model:mode.model,r:mode.r,
                    quaternion_xyzw:mode.quaternion_xyzw,center_mm:center};
                const supports = [];
                for (const center_mm of column) {
                    const part = bearings.find(b => fitsStock([...entities,start,...supports,b],stock));
                    if (!part) break;
                    supports.push({...part,id:'highest-support-'+center_mm[2],center_mm,quaternion_xyzw:quaternion(part.r)});
                }
                if (supports.length!==2) continue;
                const top = {id:start.id,input:mode.input,output:mode.output,kind:mode.kind,witness:mode.localPoints};
                const plan = {
                    entities:[start,...supports,...entities.filter(e => e.id !== original.id &&
                        !(e.center_mm[2] === 24 && e.id.includes('bearing') && onColumn(e,original)))],
                    visits:[top,...visits.slice(1)],
                };
                if(!fitsStock(plan.entities,stock)) continue;
                const key = sha(stable([plan.entities.map(e=>[e.model,e.center_mm,e.r]),
                    plan.visits.map(v=>[v.id,v.input,v.output])]));
                if (seen.has(key)) continue;
                seen.add(key);
                const family = gap+':'+mode.model+':'+visits[0].input;
                if(!groups.has(family)) groups.set(family,[]);
                groups.get(family).push({key,plan,kit:candidate.scheme.kit,
                    flights:[{from:start.id,to:receiver.id},candidate.flight]});
            }
        }
    }
    const choices = [], buckets = [...groups.values()];
    for(let depth=0;buckets.some(rows=>rows[depth]);depth++)
        for(const rows of buckets) if(rows[depth]) choices.push(rows[depth]);
    const size=item=>item.plan.entities.length;
    return retainByBlockCount(choices,limit,size,{baseline:choices.slice(0,Math.ceil(limit/2)),
        preferred:[13,14,15,16]});
}

export async function supplementThreeLayers({arm, ...raw}, twoLayer, environmentHash, signal,
    {limit = Math.min(36, Math.max(8, Math.floor(raw.budget / 3))),includeSeparatedDrops=false} = {}) {
    const input = validatePose3dInput(raw), {WTrack} = renderedCatalog();
    const parents = await passingParents(twoLayer,signal);
    const attempted=[],successful=[];
    async function probe(item){
        signal.throwIfAborted();
        const {key,plan,kit,flights} = item;
        const candidateId = 'three-drop-'+key.slice(0,24);
        const method=item.method??'raised-prefix-physical-check';
        const title=method===SEPARATED_DROP_METHOD?'两次下降':'三层自然落差';
        const draft = planScheme({...plan,id:candidateId,title:title+' · '+plan.entities.length+'块'});
        draft.description = '使用真实库存搭出两段自然落差。候选需要按平台默认步长完整通过。';
        draft.kit = kit;
        const stock = candidateStock({plan});
        assert.equal(stock.actualLayers,3);
        assert.equal(stock.routeLayers,3);
        const candidate = {
            candidateId,environmentHash,
            static:{geometryFamily:'rendered-pose3d',scheme:WTrack.validate(draft),plan,flights,order:plan.visits.map(v=>v.id)},
            prediction:{kind:'prefix-search',modelId:twoLayer.modelId,fullPose3d:true,...stock,
                searchMethod:method},
        };
        const observation = await measureNaturalDrop(candidate.static,engine);
        attempted.push(item);
        if (observation.passed) successful.push({candidate,seconds:observation.time_s});
        return {candidate,observation};
    }

    const separatedLimit=includeSeparatedDrops?Math.min(limit,4):0;
    const generated=separatedLimit?separatedDropProposals(parents,input,signal):[];
    const separatedTrials=[];
    const queue=pickSeparatedDrops(generated,separatedLimit);
    const retried=new Set();
    while(queue.length&&separatedTrials.length<separatedLimit){
        const item=queue.shift();
        const {candidate,observation}=await probe(item);
        separatedTrials.push({candidateId:candidate.candidateId,passed:observation.passed,
            drops:observation.observedDrops.filter(Boolean).length,time_s:observation.passed?observation.time_s:null});
        if(observation.passed)break;
        if(separatedTrials.length===separatedLimit)break;
        if(observation.observedDrops.every(Boolean)){
            const repaired=repairSeparatedDrop(candidate,input);
            if(repaired&&!attempted.some(item=>item.key===repaired.key))queue.unshift(repaired);
        }else if(item.rank?.curvedNear&&observation.observedDrops[0]&&!retried.has(item.rank.lane)){
            // The upper curve can face either side. A first landing alone does
            // not validate the approach angle into the subsequent descent.
            retried.add(item.rank.lane);
            const source=item.plan.entities.find(body=>body.id===item.plan.visits[0].id);
            const approach=worldPort(source,item.plan.visits[0].input).normal;
            const alternate=generated.find(choice=>{
                if(choice.rank.lane!==item.rank.lane||choice.plan.entities.length!==item.plan.entities.length
                    ||attempted.some(tested=>tested.key===choice.key)||queue.includes(choice))return false;
                const feed=choice.plan.entities.find(body=>body.id===choice.plan.visits[0].id);
                return feed.model===source.model&&!same(worldPort(feed,choice.plan.visits[0].input).normal,approach);
            });
            if(alternate)queue.unshift(alternate);
        }
    }
    const shortlisted=portfolio(shortenedParents(parents,input),input,limit-attempted.length);
    for(const item of shortlisted)await probe(item);
    successful.sort((a,b)=>b.seconds-a.seconds||a.candidate.candidateId.localeCompare(b.candidate.candidateId));
    const separated=successful.find(row=>row.candidate.prediction.searchMethod===SEPARATED_DROP_METHOD);
    const oldChoices=successful.filter(row=>row.candidate.prediction.searchMethod!==SEPARATED_DROP_METHOD).slice(0,2);
    const selected=new Set(separated?[...oldChoices,separated]:oldChoices);
    return {entries:successful.filter(row=>selected.has(row)).map(row=>row.candidate),
        diagnostics:{passingTwoLayerParents:parents.length,probed:attempted.length,passed:successful.length,
            retainedByCount:countsByPhysicalSize(attempted,row=>row.plan.entities.length),
            passedByCount:countsByPhysicalSize(successful,row=>row.candidate.prediction.totalEntities),
            ...(includeSeparatedDrops?{bestTime_s:successful[0]?.seconds??null,separatedDrops:{version:SEPARATED_DROP_VERSION,generated:generated.length,
                trials:separatedTrials,bestTime_s:separated?.seconds??null,
                bestCandidateId:separated?.candidate.candidateId??null}}:{})}};
}
