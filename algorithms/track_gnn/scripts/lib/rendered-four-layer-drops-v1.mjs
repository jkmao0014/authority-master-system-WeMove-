import { Worker } from 'node:worker_threads';
import { alignedModes } from './rendered-forward-pose3d-v3.mjs';
import { bearing } from './rendered-reverse-descent-v3.mjs';
import { applyR, modelQuery, quaternion, transpose, worldPort } from './rendered-two-layer-plans-v1.mjs';
import { pointOnArc } from './rendered-gravity-channel-policy-v1.mjs';
import { closeRoute, fitsStock, groundSuccessors, supportVariants, topGrooveModes } from './two-layer-natural-drop.mjs';
import { candidateStock } from './rendered-pose3d-web-search-v7.mjs';
import { curriculum, staticRoute } from './rendered-pose3d-curriculum-v1.mjs';
import { nativeKey } from './rendered-pose3d-search-v2.mjs';
import { pickSeparatedDrops, separatedDropProposals } from './rendered-separated-natural-drops-v1.mjs';

export const FOUR_DROP_METHOD = 'three-planned-natural-drops';
export const FOUR_LIMIT = 6;

const add = (a, b) => a.map((t, i) => t + b[i]);
const sub = (a, b) => a.map((t, i) => t - b[i]);
const scale = (a, n) => a.map(t => t * n);
const dot = (a, b) => a.reduce((total, t, i) => total + t * b[i], 0);
const near = (a, b) => Math.abs(a - b) < .0001;
const same = (a, b) => a.every((t, i) => near(t, b[i]));
const get = (plan, id) => plan.entities.find(body => body.id === id);
const cell = point => point.map(Math.round).join(',');
const block = (id, mode, center_mm) => ({ id, model: mode.model, r: mode.r, quaternion_xyzw: quaternion(mode.r), center_mm });
const visit = (id, mode) => ({ id, input: mode.input, output: mode.output, kind: mode.kind, witness: mode.localPoints });
const inBoard = ([x,y], input) => x >= 24 && x <= input.cols*48-24 && y <= -24 && y >= 24-input.rows*48;

function continuousFloor(mode) {
    const mesh = modelQuery(mode.model).query, down = applyR(transpose(mode.r), [0,0,-1]);
    return [.25,.5,.75].every(t => mesh.hits(pointOnArc(mode.localPoints,t),down).some(d => d > 0 && d <= 12));
}

function supportPlan(active, parts, stock) {
    const entities = [...active];
    const occupied = new Map(active.map(body => [cell(body.center_mm), body]));
    if (occupied.size !== active.length || new Set(active.map(body => body.id)).size !== active.length ||
        !fitsStock([...active,{model:'MK'}],stock)) return null;
    for (const body of active) {
        if (body.center_mm[2] > 24 && !bearing(body,'bottom').passed) return null;
        for (let z=body.center_mm[2]-48; z>=24; z-=48) {
            const point = [body.center_mm[0],body.center_mm[1],z], key = cell(point);
            const existing = occupied.get(key);
            if (existing) {
                if (!bearing(existing,'top').passed) return null;
                continue;
            }
            const mode = parts.find(p => fitsStock([...entities,p,{model:'MK'}],stock));
            if (!mode) return null;
            const support = block('bearing-four-'+key,mode,point);
            occupied.set(key,support);
            entities.push(support);
        }
    }
    return entities;
}

function fit(entities, point, input) {
    const limits = [[24,input.cols*48-24],[24-input.rows*48,-24]];
    const offset = [0,0,0];
    for (const [axis,[left,right]] of limits.entries()) {
        const range = [...entities.map(body => body.center_mm[axis]),point[axis]];
        const min = Math.min(...range), max = Math.max(...range);
        if (max-min > right-left) return null;
        offset[axis] = min<left ? left-min : max>right ? right-max : 0;
    }
    return entities.map(body => ({ ...body, center_mm:add(body.center_mm,offset) }));
}

function materialize(parent, state, flights, input, meta) {
    const closed = closeRoute(state,input,parent.scheme.kit,flights.at(-1));
    if (!closed) return null;
    const prediction = candidateStock(closed);
    if (prediction.actualLayers !== 4 || prediction.routeLayers !== 4) return null;
    const key = nativeKey(closed.plan), id = 'four-drop-'+key.slice(0,24);
    return { key, meta, prediction, candidateId:id, static:{
        geometryFamily:'rendered-pose3d',plan:closed.plan,flights,order:closed.order,
        scheme:{...closed.scheme,scheme_id:id,name:'四层轨道 · '+prediction.totalEntities+'块',
            description:'使用套装库存搭建，包含三次预定下降。完整通过后以仿真计时。'}
    }};
}

function* liftParent(parent, input, feeds, supports, [topGap,midGap,baseGap]) {
    const { plan, flights } = parent;
    const [middle, lower] = flights;
    const start = get(plan,plan.visits[0].id), upperPort = worldPort(start,plan.visits[0].input);
    if (!near(start.center_mm[2],120) || upperPort.normal[2] !== 0) return;
    const drop = (old) => {
        const from = get(plan,old.from), to = get(plan,old.to);
        const normal = worldPort(from,plan.visits.find(v => v.id === old.from).output).normal;
        return {normal,span:dot(sub(to.center_mm,from.center_mm),normal)};
    };
    const a = drop(middle), b = drop(lower);
    if (a.normal[2] || b.normal[2]) return;
    const landing = plan.visits.findIndex(v => v.id === lower.to);
    if (landing < 0) return;
    const preferredKind = topGap===1 ? 'quarter-arc' : 'straight';
    const matching = feeds.filter(mode => same(mode.onormal,scale(upperPort.normal,-1)))
        .sort((a,b)=>Number(b.kind===preferredKind)-Number(a.kind===preferredKind));
    const stock = input.nativeInventory;
    {
        const shift2 = scale(a.normal,midGap*48-a.span);
        const shift1 = add(shift2,scale(b.normal,baseGap*48-b.span));
        const topCenter = add(start.center_mm,add(scale(upperPort.normal,48*topGap),[0,0,48]));
        for (const mode of matching) {
            const top = block('gnn-four-start',mode,topCenter);
            for (let end=plan.visits.length-1; end>landing; end--) {
                const retained = plan.visits.slice(0,end);
                const moved = retained.map(v => {
                    const body = get(plan,v.id);
                    return {...body,center_mm:add(body.center_mm,body.center_mm[2]===120?[0,0,0]:body.center_mm[2]===72?shift2:shift1)};
                });
                const support = supportPlan([top,...moved],supports,stock);
                if (!support) continue;
                const final = moved.at(-1), normal = worldPort(final,retained.at(-1).output).normal;
                const fitted = fit(support,add(final.center_mm,scale(normal,48)),input);
                if (!fitted) continue;
                const state = {entities:fitted,visits:[visit(top.id,mode),...retained],inventory:stock};
                const links = [{from:top.id,to:start.id},middle,lower];
                const family = [topGap,midGap,baseGap,mode.kind,...links.map(link => get(state,link.to).model)].join(':');
                const prior = Number(topGap===1&&mode.kind==='quarter-arc')*2 + Number(midGap===1) +
                    Number(topGap===2&&mode.kind==='straight');
                const item = materialize(parent,state,links,input,{family,prior,mode:mode.kind,topGap,midGap,baseGap});
                if (item) yield item;
            }
        }
    }
}

function selectDiverse(rows, key, max) {
    const groups = new Map();
    for (const row of rows) {
        const group = key(row);
        if (!groups.has(group)) groups.set(group,[]);
        groups.get(group).push(row);
    }
    const lists = [...groups.values()], selected = [];
    for (let i=0; selected.length<max && lists.some(list => list[i]); i++) {
        for (const rows of lists) {
            if (rows[i]) selected.push(rows[i]);
            if (selected.length===max) break;
        }
    }
    return selected;
}

async function scoreActions(items, stock, rank, signal) {
    const requests = new Map();
    for (const item of items) {
        const fallIds = new Set(item.static.flights.map(flight => flight.to));
        const schedule = curriculum(staticRoute({plan:item.static.plan},stock));
        const steps = schedule.steps.filter(step =>
            fallIds.has(item.static.plan.visits[step.index].id) || step.index === item.static.plan.visits.length-2);
        item.actionKeys = steps.map(step => {
            if (!requests.has(step.inputKey)) requests.set(step.inputKey,{kind:'action',input:{state:step.state,action:step.action}});
            return step.inputKey;
        });
    }
    signal.throwIfAborted();
    const scores = await rank([...requests.values()]);
    signal.throwIfAborted();
    const byKey = new Map([...requests.keys()].map((key,i)=>[key,scores[i].score]));
    for (const item of items) {
        item.value = item.actionKeys.reduce((sum,key)=>sum+byKey.get(key),0)/item.actionKeys.length;
    }
    return requests.size;
}

function probe(item,signal) {
    signal.throwIfAborted();
    const worker = new Worker(new URL('../measure-platform-natural-drop.mjs',import.meta.url),{workerData:item.static});
    let timer, abort;
    return new Promise((ok,fail)=>{
        timer = setTimeout(()=>fail(Error('四层轨道仿真超时')),30000);
        abort = ()=>fail(signal.reason);
        signal.addEventListener('abort',abort,{once:true});
        worker.once('message',ok);
        worker.once('error',fail);
        worker.once('exit',code=>fail(Error('四层轨道仿真退出 '+code)));
        if (signal.aborted) abort();
    }).finally(async ()=>{
        clearTimeout(timer);
        signal.removeEventListener('abort',abort);
        await worker.terminate();
    });
}

function tailRepairs(item,input,receivers) {
    const {plan,flights,scheme} = item.static;
    const final = flights.at(-1), catcher = get(plan,final.to);
    const cut = plan.visits.findIndex(v => v.id===catcher.id), old = plan.visits[cut];
    const port = worldPort(catcher,old.input);
    const removed = new Set(plan.visits.slice(cut).map(v => v.id));
    const before = plan.entities.filter(body => !removed.has(body.id));
    const original = new Map(before.map(body => [cell(body.center_mm), body]));
    const repairs = [];
    for (const mode of receivers) {
        if (mode.model===catcher.model || !same(mode.inormal,port.normal)) continue;
        const replacement = block(catcher.id,mode,catcher.center_mm);
        if (!same(worldPort(replacement,mode.input).position_mm,port.position_mm)) continue;
        const entities = [...before,replacement];
        const placed = new Map(original).set(cell(replacement.center_mm),replacement);
        if (entities.some(body => {
            if (body.center_mm[2]===24) return false;
            const support = placed.get(cell(add(body.center_mm,[0,0,-48])));
            return !support || !bearing(support,'top').passed;
        })) continue;
        const start = {entities,visits:[...plan.visits.slice(0,cut),visit(replacement.id,mode)],inventory:input.nativeInventory};
        if (!fitsStock([...entities,{model:'MK'}],input.nativeInventory)) continue;
        const others = alignedModes(start,receivers).filter(p=>p.entity.center_mm[2]===24&&inBoard(p.entity.center_mm,input))
            .filter(p=>!start.visits.some(v=>v.id===p.entity.id)).slice(0,5);
        const extended = others.map(p=>({ ...start, entities:p.alreadyPlaced?entities:[...entities,p.entity],visits:[...start.visits,p.visit] }));
        for (const state of [start,...extended,...groundSuccessors(start,input).slice(0,2)]) {
            const row = materialize({scheme},state,flights,input,{...item.meta,family:mode.model+':'+item.meta.family});
            if (row) repairs.push(row);
        }
    }
    return repairs;
}


function directStarts(input, feeds, modes, supports, kit, cap) {
    const stock = input.nativeInventory;
    // These are channel-level priorities. Every combination is rebuilt against the live inventory.
    const prefer = (list, order) => [...list].sort((a,b)=>{
        const rank = model => order.includes(model)?order.indexOf(model):order.length;
        return rank(a.model)-rank(b.model);
    });
    const direction = [-1,0,0];
    const oncoming = [1,0,0];
    const straight = modes.filter(mode=>mode.kind==='straight'&&same(mode.inormal,oncoming)&&same(mode.onormal,direction));
    const shape = feeds.filter(mode=>same(mode.onormal,direction));
    const start = prefer(shape,['6','8','5','7','2','9','10','3'])
        .sort((a,b)=>Number(b.kind==='quarter-arc')-Number(a.kind==='quarter-arc'));
    const selectModels = rows => selectDiverse(rows, mode=>mode.model, Math.min(rows.length,8));
    const first = selectModels(prefer(straight,['3','4','2','10','9','12','11']));
    const second = selectModels(prefer(straight,['10','12','9','3','2','4','11']));
    const third = selectModels(prefer(straight,['2','4','9','10','3','11','12']));
    const starters = selectDiverse(start,mode=>mode.kind+':'+mode.model,12);
    const distinct = new Set();
    const result = [];
    // Cover several early receivers before allocating a second variant to a family.
    const indices = [];
    for (let i=0;i<first.length;i++) for(let j=0;j<second.length;j++) for(let k=0;k<third.length;k++) {
        indices.push([i,j,k]);
    }
    indices.sort((a,b)=>a.reduce((s,x)=>s+x,0)-b.reduce((s,x)=>s+x,0));
    const middleY = -24-48*Math.floor(input.rows/2);
    const right = 24+48*(input.cols-1);
    for (const [i,j,k] of indices) for (const launch of starters) {
        if (result.length>=cap) return result;
        const path = [launch,first[i],second[j],third[k]];
        const firstGap = launch.kind==='straight'?2:1;
        const x = Math.min(right,24+48*Math.ceil(input.cols*.6));
        const points = [[x,middleY,168],[x-firstGap*48,middleY,120],
            [x-(firstGap+1)*48,middleY,72],[x-(firstGap+2)*48,middleY,24]];
        const active = path.map((mode,index)=>block('stage-'+index,mode,points[index]));
        const supported = supportPlan(active,supports,stock);
        if (!supported) continue;
        const fitted = fit(supported,add(points.at(-1),scale(direction,48)),input);
        if (!fitted) continue;
        const flight = active.slice(1).map((body,index)=>({from:active[index].id,to:body.id}));
        const family = [launch.kind,...path.map(mode=>mode.model)].join(':');
        const route = materialize({scheme:{kit}},{entities:fitted,visits:path.map((mode,index)=>visit(active[index].id,mode)),inventory:stock},
            flight,input,{family,prior:-(i+j+k),direct:true});
        if (!route||distinct.has(route.key)) continue;
        distinct.add(route.key);
        result.push(route);
    }
    return result;
}

function expandGround(sources,input,parts,cap) {
    const stock = input.nativeInventory;
    const extensions = new Map();
    const byLength = new Map();
    for (const item of sources) {
        const {plan,flights,scheme} = item.static;
        const initial = plan.visits.slice(0,-1);
        let current = [{visits:initial,entities:initial.map(v=>get(plan,v.id)),inventory:stock}];
        for (let depth=1;depth<=4&&current.length;depth++) {
            const next = [];
            for (const state of current) {
                const children = groundSuccessors(state,input);
                const chosen = selectDiverse(children,s=>s.visits.at(-1).kind+':'+get(s,s.visits.at(-1).id).model,12);
                for (const child of chosen) {
                    const support = supportPlan(child.entities,parts,stock);
                    if (!support) continue;
                    const result = materialize({scheme},{...child,entities:support},flights,input,
                        {...item.meta,extension:depth});
                    if (!result||extensions.has(result.key)) continue;
                    extensions.set(result.key,result);
                    if (!byLength.has(depth)) byLength.set(depth,[]);
                    byLength.get(depth).push(result);
                    next.push(child);
                }
            }
            current = selectDiverse(next,s=>s.visits.slice(initial.length).map(v=>v.kind).join(':'),10);
        }
    }
    return selectDiverse([...byLength.values()].reverse().flat(),r=>r.meta.extension+':'+r.meta.family,cap);
}

export async function searchFourDrops(entries,input,rank,signal,{cap,probeLimit,kit}) {
    const staged = entries.filter(e=>e.prediction.actualLayers===3&&e.static.flights?.length===2).map(e=>e.static);
    const twos = entries.filter(e=>e.prediction.actualLayers===2&&e.static.flight).slice(0,3);
    const stock = input.nativeInventory, parts = supportVariants(stock);
    const modes = topGrooveModes().filter(mode=>stock[mode.model]&&bearing(mode,'bottom').passed&&continuousFloor(mode));
    const feeds = modes.filter(mode=>input.startModel==='auto'||mode.model+'.glb'===input.startModel);
    const seen = new Set();
    function unique(row){if (seen.has(row.key)) return false;seen.add(row.key);return true;}
    const direct = directStarts(input,feeds,modes,parts,kit,Math.min(cap,72)).filter(unique);
    const compare = (a,b)=>b.value-a.value||b.prediction.totalEntities-a.prediction.totalEntities||a.key.localeCompare(b.key);
    let scored = await scoreActions(direct,stock,rank,signal), parents = 0, hypotheses = direct.length, extras = 0;
    const successful = [], observed = [];
    async function check(rows) {
        let index = 0;
        await Promise.all(Array.from({length:Math.min(rows.length,3)},async()=>{
            for (;;) {
                const i=index++;
                if (i>=rows.length) return;
                const row=rows[i];
                let observation;
                try { observation=await probe(row,signal); }
                catch (error) { signal.throwIfAborted();observation={error:error.message}; }
                observed.push({row,observation});
                if (observation.passed) successful.push({row,time_s:observation.time_s});
            }
        }));
    }
    const near = direct[0];
    const firstWave = selectDiverse(direct.filter(row=>row!==near).sort((a,b)=>b.meta.prior-a.meta.prior||compare(a,b)),
        row=>row.meta.family,Math.min(8,Math.floor(probeLimit/2)-1));
    await check(near?[near,...firstWave]:firstWave);
    if (successful.length) {
        const selected = successful.sort((a,b)=>b.time_s-a.time_s).slice(0,3).map(result=>result.row);
        const extended = expandGround(selected,input,parts,Math.min(68,cap)).filter(unique);
        extras = extended.length;
        scored += await scoreActions(extended,stock,rank,signal);
        await check(selectDiverse(extended.sort(compare),row=>row.meta.extension+':'+row.meta.family,probeLimit-observed.length));
    } else {
        const fallback = pickSeparatedDrops(separatedDropProposals(twos,{...input,startModel:'auto'},signal),8);
        const parentsFound = [...staged,...fallback];
        parents = parentsFound.length;
        const arrangements = [[1,1,1],[2,1,2],[1,1,2],[2,1,1],[2,2,2],[1,2,1],[1,2,2],[2,2,1]];
        const streams = arrangements.flatMap(gaps=>parentsFound.map(parent=>liftParent(parent,input,feeds,parts,gaps)));
        const candidates = [];
        for (let active=true;active&&candidates.length<cap;) {
            signal.throwIfAborted();
            active=false;
            for (const stream of streams) {
                const step = stream.next();
                if (step.done) continue;
                active=true;
                if (unique(step.value)) candidates.push(step.value);
                if (candidates.length===cap) break;
            }
        }
        hypotheses += candidates.length;
        scored += await scoreActions(candidates,stock,rank,signal);
        const rest = probeLimit-observed.length;
        await check(selectDiverse(candidates.sort((a,b)=>b.meta.prior-a.meta.prior||compare(a,b)),
            row=>row.meta.family,Math.ceil(rest/2)));
        const repairs = observed.filter(r=>!r.observation.passed&&r.observation.observedDrops?.filter(Boolean).length===3)
            .slice(0,4).flatMap(({row})=>tailRepairs(row,input,modes)).filter(unique);
        const repairPortfolio = selectDiverse(repairs,row=>row.meta.family,Math.min(24,cap));
        extras = repairPortfolio.length;
        scored += await scoreActions(repairPortfolio,stock,rank,signal);
        const tried = new Set(observed.map(r=>r.row.key));
        const limit = probeLimit-observed.length;
        const next = selectDiverse(repairPortfolio.sort(compare),row=>row.meta.family,Math.ceil(limit/2));
        next.push(...selectDiverse(candidates.filter(row=>!tried.has(row.key)).sort(compare),row=>row.meta.family,limit-next.length));
        await check(next);
    }
    successful.sort((a,b)=>b.time_s-a.time_s||a.row.key.localeCompare(b.row.key));
    // Keep the measured fastest four-layer option and prefer other gap/receiver families.
    const retained = selectDiverse(successful,item=>item.row.meta.family,FOUR_LIMIT);
    if (!retained.length) retained.push(...observed.filter(x=>!x.observation.error)
        .sort((a,b)=>compare(a.row,b.row)).slice(0,3));
    return {
        entries:retained.map(item=>item.row),
        diagnostics:{parents,hypotheses,additionalHypotheses:extras,scoredActions:scored,probed:observed.length,passed:successful.length,
            bestTime_s:successful[0]?.time_s??null,
            outcomes:observed.map(({row,observation})=>({candidateId:row.candidateId,
                passed:observation.passed??null,drops:observation.observedDrops?.filter(Boolean).length??null,
                time_s:observation.passed?observation.time_s:null,error:observation.error}))},
    };
}

