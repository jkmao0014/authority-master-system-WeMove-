from __future__ import annotations
import math
from pydantic import ValidationError
from wemove_codes import RULE,decode,block_ref,CodeError,sha256,canonical
from .contracts import PoseSE3

def validate_structure(s:dict)->dict:
    if s.get('schema_version')!='wemove-structure@1' or s.get('unit')!='m' or s.get('world_frame')!='world':raise CodeError('INVALID_SCHEMA','结构协议、坐标或单位错误')
    defs=s.get('definitions',{});instances=s.get('instances',[])
    if not isinstance(defs,dict) or len(defs)>100 or len(instances)>1000:raise CodeError('RESOURCE_LIMIT','资源数量超限')
    if not any(r.get('code')==RULE['code'] and r.get('sha256')==RULE['sha256'] for r in s.get('rule_dependencies',[])):raise CodeError('RULE_PACK_CONFLICT','缺少正确规则依赖')
    for d in defs.values():
        r=block_ref(decode(d['geometry_code']))
        if any(r[k]!=d.get(k) for k in r):raise CodeError('DEFINITION_HASH_MISMATCH','定义内容与摘要不一致')
    ids=set()
    for i in instances:
        if i['assembly_instance_id'] in ids:raise CodeError('DUPLICATE_INSTANCE','实例 ID 重复')
        ids.add(i['assembly_instance_id'])
        if i['definition_ref'] not in defs:raise CodeError('DANGLING_REFERENCE','引用不存在的定义')
        try: PoseSE3(frame_id='world',child_frame_id=i['assembly_instance_id'],position_m=i['position_m'],quaternion_xyzw=i['quaternion_xyzw'])
        except (ValidationError, KeyError, TypeError) as exc: raise CodeError('INVALID_POSE','实例位姿需要有限坐标与单位四元数') from exc
        if any(abs(x)>10 for x in i['position_m']):raise CodeError('INVALID_POSE','位姿超出导入范围')
    order=s.get('build_order',[])
    if len(order)!=len(ids) or len(set(order))!=len(ids) or set(order)!=ids:raise CodeError('INVALID_ORDER','顺序不完整或存在重复')
    for c in s.get('connections',[]):
        for side in ['source','target']:
            iid=c.get(side+'_instance_id')
            if iid not in ids:raise CodeError('DANGLING_REFERENCE','连接实例不存在')
            if c.get('relation')=='track':
                i=next(x for x in instances if x['assembly_instance_id']==iid);spec=decode(defs[i['definition_ref']]['geometry_code'])
                ports=[f"pair-{f['profile_id']}-{f['value']}:{p}" for f in spec['features'] for p in [f['value']>>8,f['value']&255]]
                if c.get(side+'_port_id') not in ports:raise CodeError('UNKNOWN_PORT','连接端口不存在')
    def check(x):
        if isinstance(x,dict):
            if set(x)&{'vertices','positions','indices','pixels','base64','glb'}:raise CodeError('EMBEDDED_RESOURCE','轻量文件不能内嵌网格')
            for v in x.values():check(v)
        elif isinstance(x,list):
            for v in x:check(v)
    check(s);return s

def plan_for(s:dict,seed:int=42)->dict:
    validate_structure(s);lookup={i['assembly_instance_id']:i for i in s['instances']};steps=[]
    for index,iid in enumerate(s['build_order']):
        i=lookup[iid];steps.append({'step_id':f'step_{index+1:02d}','step_index':index,'assembly_instance_id':iid,'block':s['definitions'][i['definition_ref']],'target_pose':{'frame_id':'world','child_frame_id':'planned_'+iid,'position_m':i['position_m'],'quaternion_xyzw':i['quaternion_xyzw']},'dependencies':[] if index==0 else [steps[-1]['step_id']],'connections':[c for c in s['connections'] if c['target_instance_id']==iid],'tolerance_profile_id':'demo-tolerance@1','verification_rule':{'type':'mock_pose_and_connection'}})
    return {'schema_version':'build-plan@1','plan_version':1,'world_frame':'world','steps':steps,'planner':{'algorithm_version_id':'mock-planner@1.0','seed':seed},'status':'draft','execution_mode':'mock','structure_hash':sha256(canonical(s))}

def validate_assembly(s:dict)->dict:
    validate_structure(s);violations=[];boxes=[]
    for i in s['instances']:
        spec=decode(s['definitions'][i['definition_ref']]['geometry_code']);dx,dy,dz=RULE['dimensions'][spec['body_kind']];h=[dx/2,dz/2,dy/2];p=i['position_m']
        if i['quaternion_xyzw'] not in ([0,0,0,1],[0.0,0.0,0.0,1.0]):return {'checks':{'schema':'passed','broadphase_collision':'not_run','support':'not_run','marble_dynamics':'not_run','robot_reachability':'not_run'},'violations':['本验证器仅支持未旋转结构；旋转结构需外部碰撞适配器'],'valid':False,'scope':'axis-aligned demo AABB'}
        if p[2]-h[2]<-.0005:violations.append(i['assembly_instance_id']+' 穿过地面')
        boxes.append((i['assembly_instance_id'],p,h))
    for n,(ida,pa,ha) in enumerate(boxes):
        for idb,pb,hb in boxes[n+1:]:
            if all(abs(pa[k]-pb[k])<ha[k]+hb[k]-.0005 for k in range(3)):violations.append(f'{ida} / {idb} 包围盒重叠，需窄相碰撞校验')
    return {'valid':not violations,'checks':{'schema':'passed','broadphase_collision':'failed' if violations else 'passed','support':'not_run','narrowphase_collision':'not_run','marble_dynamics':'not_run','robot_reachability':'not_run'},'violations':violations,'scope':'axis-aligned demo AABB; not a physics simulation'}
