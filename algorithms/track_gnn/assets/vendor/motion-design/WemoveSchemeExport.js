// Convert a selected GNN candidate to the platform's physical-layout contract.
// This module deliberately does not alter the source candidate or its results.
const need = (ok, message) => { if (!ok) throw new Error('平台方案导出：' + message); };
const finite = x => typeof x === 'number' && Number.isFinite(x);
const clean = x => Math.abs(x) < 1e-12 ? 0 : Math.round(x * 1e9) / 1e9;
const direction = [[1,0,0],[0,-1,0],[-1,0,0],[0,1,0]];
const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
const rotateZ = (v,angle) => [Math.cos(angle)*v[0]-Math.sin(angle)*v[1],Math.sin(angle)*v[0]+Math.cos(angle)*v[1],v[2]];
const modelId = name => name === '1.glb' ? 'base/base' : /^([2-9]|10|11|MK)\.glb$/.test(name) ? 'edited/'+name.slice(0,-4) : null;

function endpointFor(visit, entity, model, label, radius) {
    need(Number.isInteger(visit.inputDir) && visit.inputDir >= 0 && visit.inputDir < 4, label+'方向未知');
    const target = direction[visit.inputDir].map(v=>-v);
    const candidates = model.ports.filter(p=>dot(rotateZ(p.normal,entity.rotation),target)>0.999 &&
        finite(p.clearance_m) && p.clearance_m>=radius+.0005);
    need(candidates.length > 0, label+'在平台中没有对应方向的端口');
    // The registered start is a top-track channel. Catalog openings are
    // geometric boundary points, while old input.y is a ball-centre guide;
    // matching by nearest height would incorrectly choose a middle opening.
    if (label === '起点') need(/:top:/.test(visit.modeId), '当前只支持已登记的上层轨道起点');
    candidates.sort((a,b)=>b.position_m[2]-a.position_m[2] || a.id.localeCompare(b.id));
    if(candidates.length>1) need(Math.abs(candidates[0].position_m[2]-candidates[1].position_m[2])>0.001,
        label+'端口高度存在歧义，无法可靠映射');
    return {instance_id: entity.instanceId, port_id: candidates[0].id};
}

export function exportWemoveScheme(candidate, round, catalog) {
    need(candidate && round && candidate.searchId === round.searchId &&
        /^interactive-[0-9a-f]{24}$/.test(candidate.candidateId), '候选和搜索结果不一致');
    need(catalog?.schema_version === 'wemove-export-catalog@1' && Array.isArray(catalog.models), '积木目录无效');
    need(Array.isArray(candidate.entities) && candidate.entities.length>0 && candidate.entities.length<=100,
        '平台仿真只支持1至100块实体');
    need(Array.isArray(candidate.visits) && candidate.visits.length>=2, '缺少有序通道');
    const physics=round.physics, cellSize=physics?.cellSize;
    need(finite(cellSize) && Math.abs(cellSize-48)<1e-8, '积木尺寸不是48毫米');
    need([physics.radiusCells,physics.initialSpeedCells,physics.friction,physics.restitution].every(finite), '球参数缺失');
    const cell=cellSize/1000, radius=clean(physics.radiusCells*cell),speed=clean(physics.initialSpeedCells*cell);
    need(radius>=.002 && radius<=.009 && speed>=0 && speed<=1 && physics.friction>=0 && physics.friction<=1 &&
        physics.restitution>=0 && physics.restitution<=1, '换算后的球参数超出平台范围');
    const catalogMap=new Map(catalog.models.map(m=>[m.id,m]));
    const definitions={}, instances=[], ids=new Set(), byId=new Map();
    for(const e of candidate.entities) {
        need(typeof e.instanceId==='string' && e.instanceId && !ids.has(e.instanceId), '积木实体ID重复或缺失');
        need([e.col,e.row,e.layer].every(Number.isInteger) && finite(e.rotation), '积木位置或旋转无效');
        need(Math.abs(e.rotation/(Math.PI/2)-Math.round(e.rotation/(Math.PI/2)))<1e-6, '平台只接受正交旋转');
        const id=modelId(e.modelName), model=catalogMap.get(id);
        need(model && model.sha256 === round.assetHashes?.[e.modelName], '积木中心型号或GLB哈希不匹配：'+e.modelName);
        need(model.dimensions_m?.length===3 && model.dimensions_m.every(v=>Math.abs(v-cell)<1e-7), '积木尺寸不匹配：'+e.modelName);
        need(model.source_center_mm?.length===3 && model.source_center_mm.every(v=>Math.abs(v)<1e-7), '模型中心不匹配：'+e.modelName);
        ids.add(e.instanceId); byId.set(e.instanceId,{entity:e,model});
        definitions[id]={kind:'catalog',model_id:id,model_sha256:model.sha256};
        // Original: X horizontal, Y up, Z horizontal. Platform: (X,-Z,Y).
        // Both GLB bodies are centred; platform catalog applies the same basis change.
        const instance={id:e.instanceId,definition_ref:id,
            position_m:[clean((e.col+.5)*cell),clean(-(e.row+.5)*cell),clean((e.layer+.5)*cell)],
            quaternion_xyzw:[0,0,clean(Math.sin(e.rotation/2)),clean(Math.cos(e.rotation/2))]};
        instances.push(instance);
    }
    for(const [i,v] of candidate.visits.entries()) need(v.index===i && byId.has(v.instanceId) &&
        byId.get(v.instanceId).entity.modelName===v.modelName, '通道访问与实体不一致');
    const first=candidate.visits[0],last=candidate.visits.at(-1);
    need(last.terminal===true && last.modelName==='MK.glb', '缺少MK终点');
    const start=endpointFor(first,byId.get(first.instanceId).entity,byId.get(first.instanceId).model,'起点',radius);
    const finish=endpointFor(last,byId.get(last.instanceId).entity,byId.get(last.instanceId).model,'终点',radius);
    const build_order=[...candidate.entities].sort((a,b)=>a.layer-b.layer ||
        Number(b.modelName==='1.glb')-Number(a.modelName==='1.glb') || candidate.entities.indexOf(a)-candidate.entities.indexOf(b)).map(e=>e.instanceId);
    const ports=[];
    for(const instance of instances) {
        const {entity,model}=byId.get(instance.id);
        for(const p of model.ports) {
            const rel=rotateZ(p.position_m,entity.rotation), normal=rotateZ(p.normal,entity.rotation);
            ports.push({instance_id:instance.id,port_id:p.id,position:rel.map((v,i)=>v+instance.position_m[i]),normal,clearance:p.clearance_m});
        }
    }
    const connections=[];
    for(let i=0;i<ports.length;i++) for(let j=0;j<i;j++) {
        const a=ports[i],b=ports[j];
        if(a.instance_id===b.instance_id || !finite(a.clearance) || !finite(b.clearance) || Math.min(a.clearance,b.clearance)<radius+.0005) continue;
        const distance=Math.hypot(...a.position.map((x,k)=>x-b.position[k]));
        if(distance<=.0025 && dot(a.normal,b.normal)<-.995) connections.push({source:{instance_id:a.instance_id,port_id:a.port_id},
            target:{instance_id:b.instance_id,port_id:b.port_id},distance_m:clean(distance)});
    }
    return {schema_version:'wemove-track-scheme@1',scheme_id:'',name:'GNN轨道 '+candidate.candidateId,
        category:'custom',description:'由GNN候选转换的搭建方案；平台终点为MK入口观察标记。',revision:1,
        world_frame:'world',unit:'m',definitions,instances,build_order,start,finish,
        ball:{radius_m:radius,initial_speed_mps:speed,friction:physics.friction,restitution:physics.restitution},connections};
}
